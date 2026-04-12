import os
import math
import tempfile
import subprocess
import httpx
import asyncio
import urllib.parse
from fastapi import FastAPI, Query, BackgroundTasks
from fastapi.responses import JSONResponse
from PIL import Image, ImageDraw, ImageFont

from config import settings

app = FastAPI()

# ─── Video constants ──────────────────────────────────────────────────────────
WIDTH        = 720
HEIGHT       = 1280
FPS          = 30
BG_COLOR     = (0, 0, 0)
TEXT_COLOR   = (255, 255, 255)
RED_COLOR    = (220, 50, 50)
FONT_SIZE    = 72

# ─── /full endpoint constants ─────────────────────────────────────────────────
FULL_OVERLAY_BG        = (0, 0, 0, 175)
FULL_OVERLAY_PADDING_X = 48
FULL_OVERLAY_PADDING_Y = 28
FULL_OVERLAY_RADIUS    = 24

# ─── Reddit constants ─────────────────────────────────────────────────────────
REDDIT_JSON_URL         = "https://www.reddit.com/r/{subreddit}/.json"
REDDIT_POST_SLICE_START = 2
REDDIT_POST_SLICE_END   = 20
DEFAULT_SUBREDDIT       = "dankvideos"
DEFAULT_CLIP_SECONDS    = 5.0
REDDIT_HEADERS          = {"User-Agent": "Mozilla/5.0 (compatible; PhotoEssayBot/1.0)"}

# ─── Upstash Redis key ────────────────────────────────────────────────────────
REDIS_SEEN_VIDEOS_KEY = "photo_essay:seen_video_urls"

# ─── Supported gTTS language codes ───────────────────────────────────────────
SUPPORTED_AUDIO_LANGS = {
    "en": "English", "hi": "Hindi", "es": "Spanish", "fr": "French",
    "de": "German", "ar": "Arabic", "zh": "Chinese", "ja": "Japanese",
    "ko": "Korean", "pt": "Portuguese", "ru": "Russian", "it": "Italian",
    "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "mr": "Marathi",
    "gu": "Gujarati", "ur": "Urdu",
}
DEFAULT_AUDIO_LANG = "en"


# ─── Upstash Redis helpers ────────────────────────────────────────────────────

def _upstash_headers() -> dict:
    return {
        "Authorization": f"Bearer {settings.UPSTASH_REDIS_REST_TOKEN}",
        "Content-Type": "application/json",
    }

async def video_url_is_seen(client: httpx.AsyncClient, url: str) -> bool:
    try:
        encoded_url = urllib.parse.quote(url, safe="")
        r = await client.post(
            f"{settings.UPSTASH_REDIS_REST_URL}/sismember/{REDIS_SEEN_VIDEOS_KEY}/{encoded_url}",
            headers=_upstash_headers(), timeout=5,
        )
        return r.json().get("result") == 1
    except Exception as e:
        print(f"[Redis] sismember error (non-fatal): {e}")
        return False

async def mark_video_urls_seen(client: httpx.AsyncClient, urls: list[str]) -> None:
    if not urls:
        return
    try:
        encoded = "/".join(urllib.parse.quote(u, safe="") for u in urls)
        r = await client.post(
            f"{settings.UPSTASH_REDIS_REST_URL}/sadd/{REDIS_SEEN_VIDEOS_KEY}/{encoded}",
            headers=_upstash_headers(), timeout=5,
        )
        print(f"[Redis] sadd result: {r.json()}")
    except Exception as e:
        print(f"[Redis] sadd error (non-fatal): {e}")


# ─── Phrase grouper ───────────────────────────────────────────────────────────

def group_into_phrases(words: list[str], max_words: int = 3) -> list[str]:
    phrases, i = [], 0
    while i < len(words):
        first = words[i]
        chunk = max_words if len(first) <= 3 else min(2, max_words)
        phrases.append(" ".join(words[i: i + chunk]))
        i += chunk
    return phrases


# ─── Font helpers ─────────────────────────────────────────────────────────────

def get_pivot_index(word: str) -> int:
    first_token = word.split()[0] if " " in word else word
    clean = ''.join(c for c in first_token if c.isalpha())
    if not clean:
        return 0
    n = len(clean)
    if n == 1:   return 0
    elif n <= 5: return 1
    elif n <= 9: return 2
    else:        return 3


def find_font(size: int, lang: str = "en") -> ImageFont.FreeTypeFont:
    indic_langs = {"hi", "mr", "ne", "sa", "mai", "kok"}
    other_indic = {"bn", "gu", "ta", "te", "ur", "pa", "si", "km", "lo", "my"}
    if lang in indic_langs:
        candidates = [
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
            "/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    elif lang in other_indic:
        candidates = [
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
        ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def find_fitting_font(
    text: str, lang: str, panel_w: int,
    max_size: int = FONT_SIZE, min_size: int = 24, padding: int = 40,
) -> ImageFont.FreeTypeFont:
    available_w = panel_w - padding * 2
    size = max_size
    while size >= min_size:
        font = find_font(size, lang)
        dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        bbox = dummy.textbbox((0, 0), text, font=font)
        if bbox[2] - bbox[0] <= available_w:
            return font
        size -= 4
    return find_font(min_size, lang)


def _tw(draw, text, font) -> int:
    if not text:
        return 0
    b = draw.textbbox((0, 0), text, font=font)
    return b[2] - b[0]


def _th(draw, font) -> int:
    b = draw.textbbox((0, 0), "Ag", font=font)
    return b[3] - b[1]


# ─── Render one RGBA overlay frame ────────────────────────────────────────────

def render_overlay_frame(word: str, font, lang: str = "en") -> Image.Image:
    """
    Return one RGBA PIL Image — fully transparent except for the dark pill
    and coloured pivot text.  This is piped raw into ffmpeg; alpha is preserved
    in the pipe because we never write it to a file (libx264 drops alpha).
    """
    is_phrase = " " in word
    if is_phrase:
        font = find_fitting_font(
            word, lang, WIDTH,
            max_size=font.size if hasattr(font, "size") else FONT_SIZE,
            padding=FULL_OVERLAY_PADDING_X * 2,
        )

    dummy  = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bbox   = dummy.textbbox((0, 0), word, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    pill_w = text_w + FULL_OVERLAY_PADDING_X * 2
    pill_h = text_h + FULL_OVERLAY_PADDING_Y * 2
    pill_x = (WIDTH  - pill_w) // 2
    pill_y = (HEIGHT - pill_h) // 2

    frame = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))  # fully transparent
    draw  = ImageDraw.Draw(frame)
    draw.rounded_rectangle(
        [pill_x, pill_y, pill_x + pill_w, pill_y + pill_h],
        radius=FULL_OVERLAY_RADIUS,
        fill=FULL_OVERLAY_BG,
    )

    if is_phrase:
        tokens = word.split()
        first  = tokens[0]
        rest   = " ".join(tokens[1:])
        pivot_idx, alpha_count, pivot_char_idx = get_pivot_index(first), 0, 0
        for i, ch in enumerate(first):
            if ch.isalpha():
                if alpha_count == pivot_idx:
                    pivot_char_idx = i
                    break
                alpha_count += 1
        before     = first[:pivot_char_idx]
        pivot_char = first[pivot_char_idx] if pivot_char_idx < len(first) else ""
        after_word = first[pivot_char_idx + 1:] if pivot_char_idx + 1 < len(first) else ""
        after_full = after_word + (" " + rest if rest else "")
        w_b = _tw(draw, before, font)
        w_p = _tw(draw, pivot_char, font) if pivot_char else 0
        w_a = _tw(draw, after_full, font)
        h   = _th(draw, font)
        x   = (WIDTH  - w_b - w_p - w_a) // 2
        y   = (HEIGHT - h) // 2
        if before:      draw.text((x, y), before,     font=font, fill=TEXT_COLOR); x += w_b
        if pivot_char:  draw.text((x, y), pivot_char, font=font, fill=RED_COLOR);  x += w_p
        if after_full:  draw.text((x, y), after_full, font=font, fill=TEXT_COLOR)
    else:
        pivot_idx, alpha_count, pivot_char_idx = get_pivot_index(word), 0, 0
        for i, ch in enumerate(word):
            if ch.isalpha():
                if alpha_count == pivot_idx:
                    pivot_char_idx = i
                    break
                alpha_count += 1
        before     = word[:pivot_char_idx]
        pivot_char = word[pivot_char_idx] if pivot_char_idx < len(word) else ""
        after      = word[pivot_char_idx + 1:] if pivot_char_idx + 1 < len(word) else ""
        w_b = _tw(draw, before, font)
        w_p = _tw(draw, pivot_char, font) if pivot_char else 0
        w_a = _tw(draw, after, font)
        h   = _th(draw, font)
        x   = (WIDTH  - w_b - w_p - w_a) // 2
        y   = (HEIGHT - h) // 2
        if before:      draw.text((x, y), before,     font=font, fill=TEXT_COLOR); x += w_b
        if pivot_char:  draw.text((x, y), pivot_char, font=font, fill=RED_COLOR);  x += w_p
        if after:       draw.text((x, y), after,      font=font, fill=TEXT_COLOR)

    return frame


# ─── Single-pass composite: pipe RGBA overlay directly into ffmpeg ────────────
#
# ROOT CAUSE OF DARK BACKGROUND BUG:
#   libx264 does NOT support yuva420p — it silently drops alpha and writes an
#   opaque black video.  Saving overlay.mp4 and compositing it in a second pass
#   therefore overlays solid black, hiding the background completely.
#
# FIX:
#   Never write the overlay to a file.  Instead pipe RGBA bytes as input 1
#   into a SINGLE ffmpeg command that also reads the background video as input 0.
#   ffmpeg's overlay filter receives live RGBA data with full alpha intact,
#   composites on the fly, and encodes the final video — no intermediate file,
#   no alpha loss, and one fewer encode/decode cycle.

def composite_video_single_pass(
    bg_path: str,
    words: list[str],
    wpm: int,
    output_path: str,
    lang: str = "en",
) -> bool:
    """
    Render word-flash overlays and composite them onto bg_path in one ffmpeg
    invocation.  RGBA frames are streamed through stdin (pipe:3) so alpha is
    never serialised to disk and never lost.

    ffmpeg inputs:
      -i bg_path          → [0:v]  background video
      -i pipe:3           → [1:v]  live RGBA overlay stream via stdin
    filter: [0:v][1:v]overlay=0:0:format=auto  →  composites correctly
    """
    font            = find_font(FONT_SIZE, lang)
    frames_per_word = max(1, round(FPS * 60.0 / wpm))

    cmd = [
        "ffmpeg", "-y",
        # ── Input 0: background video ──────────────────────────────────────
        "-i", bg_path,
        # ── Input 1: RGBA overlay frames piped via stdin ───────────────────
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-pix_fmt", "rgba",
        "-r", str(FPS),
        "-i", "pipe:0",
        # ── Composite: bg under transparent overlay ────────────────────────
        "-filter_complex", "[0:v][1:v]overlay=0:0:format=auto",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-an",
        output_path,
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for word in words:
            raw = render_overlay_frame(word, font, lang).tobytes()
            for _ in range(frames_per_word):
                proc.stdin.write(raw)
        proc.stdin.close()
        proc.wait()
    except BrokenPipeError:
        proc.wait()

    if proc.returncode != 0:
        print(f"[ffmpeg] composite error:\n{proc.stderr.read().decode()[-600:]}")
        return False

    print(f"[ffmpeg] composite OK → {output_path}")
    return True


# ─── Plain fallback (no background video) ────────────────────────────────────

def create_video_plain(
    words: list[str], wpm: int, output_path: str, lang: str = "en"
) -> bool:
    """Stream plain black-background word-flash frames via ffmpeg pipe."""
    font            = find_font(FONT_SIZE, lang)
    frames_per_word = max(1, round(FPS * 60.0 / wpm))
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24",
        "-r", str(FPS), "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
        output_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        for word in words:
            img  = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
            draw = ImageDraw.Draw(img)
            bb   = draw.textbbox((0, 0), word, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            draw.text(((WIDTH - tw) // 2, (HEIGHT - th) // 2), word, font=font, fill=TEXT_COLOR)
            raw = img.tobytes()
            for _ in range(frames_per_word):
                proc.stdin.write(raw)
        proc.stdin.close()
        proc.wait()
    except BrokenPipeError:
        proc.wait()
    return proc.returncode == 0


# ─── Reddit video fetching ────────────────────────────────────────────────────

async def fetch_reddit_video_urls(subreddit: str) -> list[str]:
    url = REDDIT_JSON_URL.format(subreddit=subreddit)
    try:
        async with httpx.AsyncClient(timeout=15, headers=REDDIT_HEADERS) as client:
            resp = await client.get(url)
        if resp.status_code != 200:
            print(f"[Reddit] HTTP {resp.status_code} for r/{subreddit}")
            return []
        children = resp.json().get("data", {}).get("children", [])
        sliced   = children[REDDIT_POST_SLICE_START: REDDIT_POST_SLICE_END + 1]
        sliced.sort(key=lambda c: c.get("data", {}).get("ups", 0), reverse=True)
        urls = []
        for child in sliced:
            post = child.get("data", {})
            vid  = (post.get("media") or {}).get("reddit_video") or {}
            furl = vid.get("fallback_url")
            if furl:
                # Keep the full URL including ?source=fallback — stripping it
                # can cause some CDN nodes to return audio-only streams.
                urls.append(furl)
                print(f"[Reddit] ups={post.get('ups',0):>6}  {post.get('title','')[:50]}")
        print(f"[Reddit] {len(urls)} video URL(s) from r/{subreddit}")
        return urls
    except Exception as e:
        print(f"[Reddit] Error: {e}")
        return []


async def fetch_fresh_reddit_video_urls(subreddit: str) -> list[str]:
    all_urls = await fetch_reddit_video_urls(subreddit)
    if not all_urls:
        return []
    # Deduplicate using the clean URL (no query params) as the Redis key
    fresh = []
    async with httpx.AsyncClient(timeout=10) as client:
        for url in all_urls:
            cache_key = url.split("?")[0]
            if not await video_url_is_seen(client, cache_key):
                fresh.append(url)
            else:
                print(f"[Redis] skip seen: {cache_key}")
    print(f"[Reddit/Redis] {len(fresh)} fresh URL(s)")
    return fresh


# ─── ffmpeg helpers ───────────────────────────────────────────────────────────

def get_video_duration(path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


async def download_reddit_video(url: str, dest_path: str) -> bool:
    """Stream-download a Reddit mp4 straight to disk."""
    try:
        async with httpx.AsyncClient(
            timeout=60, headers=REDDIT_HEADERS, follow_redirects=True
        ) as client:
            async with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    print(f"[download] HTTP {resp.status_code} for {url}")
                    return False
                with open(dest_path, "wb") as f:
                    async for chunk in resp.aiter_bytes(65536):
                        f.write(chunk)
        return True
    except Exception as e:
        print(f"[download] Failed {url}: {e}")
        return False


def extract_last_n_seconds(
    input_path: str, output_path: str, clip_seconds: float
) -> bool:
    """
    Extract the last N seconds, force-scale/crop to WIDTHxHEIGHT,
    re-encode to h264 yuv420p (normalises any codec Reddit might use),
    strip audio.
    """
    duration = get_video_duration(input_path)
    if duration <= 0:
        print(f"[ffmpeg] Could not read duration: {input_path}")
        return False
    start = max(0.0, duration - clip_seconds)
    vf = (
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},"
        f"format=yuv420p"          # normalise pixel format explicitly
    )
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", input_path,
        "-t", str(clip_seconds),
        "-vf", vf,
        "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        output_path,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[ffmpeg] extract error:\n{r.stderr[-400:]}")
        return False

    # Quick sanity check — make sure output has a video stream
    probe_cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v",
        "-show_entries", "stream=codec_name,pix_fmt",
        "-of", "default=noprint_wrappers=1",
        output_path,
    ]
    probe = subprocess.run(probe_cmd, capture_output=True, text=True)
    if "codec_name" not in probe.stdout:
        print(f"[ffmpeg] extracted clip has no video stream! {probe.stdout}")
        return False

    print(f"[ffmpeg] clip OK ({duration:.1f}s → last {clip_seconds}s): {probe.stdout.strip()}")
    return True


def concat_and_trim_clips(
    clip_paths: list[str], target_duration: float, output_path: str
) -> bool:
    if not clip_paths:
        return False
    list_path   = output_path + "_list.txt"
    concat_path = output_path + "_concat.mp4"
    with open(list_path, "w") as f:
        for p in clip_paths:
            f.write(f"file '{p}'\n")
    r1 = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
         "-i", list_path, "-c", "copy", concat_path],
        capture_output=True, text=True,
    )
    try: os.remove(list_path)
    except Exception: pass
    if r1.returncode != 0:
        print(f"[ffmpeg] concat error:\n{r1.stderr[-400:]}")
        return False
    r2 = subprocess.run(
        ["ffmpeg", "-y", "-i", concat_path,
         "-t", str(target_duration), "-c", "copy", output_path],
        capture_output=True, text=True,
    )
    try: os.remove(concat_path)
    except Exception: pass
    if r2.returncode != 0:
        print(f"[ffmpeg] trim error:\n{r2.stderr[-400:]}")
        return False
    return True


# ─── Background clip preparation ─────────────────────────────────────────────

async def prepare_background_clips(
    video_urls: list[str],
    clip_seconds: float,
    total_needed_seconds: float,
    tmp_dir: str,
) -> list[str]:
    clip_paths: list[str] = []
    accumulated = 0.0
    loop = asyncio.get_event_loop()

    for idx, url in enumerate(video_urls):
        if accumulated >= total_needed_seconds:
            break
        raw_path  = os.path.join(tmp_dir, f"raw_{idx}.mp4")
        clip_path = os.path.join(tmp_dir, f"clip_{idx}.mp4")

        ok = await download_reddit_video(url, raw_path)
        if not ok:
            continue

        success = await loop.run_in_executor(
            None, extract_last_n_seconds, raw_path, clip_path, clip_seconds
        )
        try: os.remove(raw_path)
        except Exception: pass

        if success and os.path.exists(clip_path):
            clip_paths.append(clip_path)
            accumulated += clip_seconds
            print(f"[clips] {len(clip_paths)} clip(s), {accumulated:.1f}s / {total_needed_seconds:.1f}s needed")

    print(f"[clips] Done: {len(clip_paths)} clip(s), ~{accumulated:.1f}s")
    return clip_paths


# ─── Audio generation ─────────────────────────────────────────────────────────

def generate_tts_audio(text: str, output_mp3: str, lang: str = "en") -> bool:
    try:
        from gtts import gTTS, lang as gtts_lang
        available = gtts_lang.tts_langs()
        if lang not in available:
            lang = "en"
        gTTS(text=text, lang=lang, slow=False).save(output_mp3)
        return True
    except Exception as e:
        print(f"[gTTS] error: {e}")
        return False


def merge_audio_video(video_path: str, audio_path: str, output_path: str) -> bool:
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path, "-i", audio_path,
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-map", "0:v:0", "-map", "1:a:0",
        output_path,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[ffmpeg] merge error:\n{r.stderr[-400:]}")
        return False
    return True


def apply_audio_if_requested(
    silent_video: str, words_text: str, audio: bool, audio_lang: str = "en"
) -> str:
    if not audio:
        return silent_video
    mp3_path   = silent_video.replace(".mp4", "_audio.mp3")
    final_path = silent_video.replace(".mp4", "_final.mp4")
    ok = generate_tts_audio(words_text, mp3_path, lang=audio_lang)
    if not ok:
        return silent_video
    ok = merge_audio_video(silent_video, mp3_path, final_path)
    for p in [mp3_path, silent_video]:
        try: os.remove(p)
        except Exception: pass
    return final_path if ok else silent_video


# ─── Telegram sender ──────────────────────────────────────────────────────────

async def send_video_to_telegram(video_path: str):
    url = f"https://api.telegram.org/bot{settings.TELEGRAM_TOKEN}/sendVideo"
    async with httpx.AsyncClient(timeout=180) as client:
        with open(video_path, "rb") as f:
            resp = await client.post(
                url,
                data={"chat_id": settings.TELEGRAM_CHAT_ID},
                files={"video": ("essay.mp4", f, "video/mp4")},
            )
    return resp.status_code, resp.text


# ─── Fallback processor ───────────────────────────────────────────────────────

async def process_essay_fallback(
    words_text: str, rate: int, audio: bool,
    phrase_mode: bool, audio_lang: str, display_lang: str,
):
    raw_words     = words_text.split()
    display_units = group_into_phrases(raw_words) if phrase_mode else raw_words
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        silent_path = tmp.name
    final_path = silent_path
    try:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None, create_video_plain, display_units, rate, silent_path, display_lang
        )
        if audio:
            final_path = await loop.run_in_executor(
                None, apply_audio_if_requested, silent_path, words_text, True, audio_lang
            )
        if not os.path.exists(final_path):
            return
        status, body = await send_video_to_telegram(final_path)
        print(f"[fallback] Telegram {status}: {body}")
    finally:
        for p in {silent_path, final_path}:
            try: os.remove(p)
            except Exception: pass


# ─── Main background task ─────────────────────────────────────────────────────

async def process_full(
    words_text:   str,
    rate:         int,
    audio:        bool,
    phrase_mode:  bool  = False,
    audio_lang:   str   = "en",
    display_lang: str   = "en",
    subreddit:    str   = DEFAULT_SUBREDDIT,
    clip_seconds: float = DEFAULT_CLIP_SECONDS,
):
    raw_words     = words_text.split()
    if not raw_words:
        return
    display_units   = group_into_phrases(raw_words) if phrase_mode else raw_words
    frames_per_word = max(1, round(FPS * 60.0 / rate))
    total_seconds   = len(display_units) * frames_per_word / FPS

    print(
        f"[/full] {len(raw_words)} words @ {rate} wpm → {total_seconds:.1f}s "
        f"| r/{subreddit} | clip_seconds={clip_seconds} "
        f"| phrase={phrase_mode} | lang={display_lang}/{audio_lang}"
    )

    # ── 1. Fetch fresh Reddit video URLs ──────────────────────────────────────
    fresh_urls = await fetch_fresh_reddit_video_urls(subreddit)
    if not fresh_urls:
        print("[/full] No fresh videos → plain fallback")
        await process_essay_fallback(words_text, rate, audio, phrase_mode, audio_lang, display_lang)
        return

    # ── 2. Mark as seen (using clean URL without query params as key) ─────────
    try:
        async with httpx.AsyncClient(timeout=10) as rc:
            await mark_video_urls_seen(rc, [u.split("?")[0] for u in fresh_urls])
    except Exception as e:
        print(f"[Redis] mark-seen failed (non-fatal): {e}")

    with tempfile.TemporaryDirectory() as tmp_dir:

        # ── 3. Download + clip sequentially ───────────────────────────────────
        clip_paths = await prepare_background_clips(
            fresh_urls, clip_seconds, total_seconds, tmp_dir
        )
        if not clip_paths:
            print("[/full] No clips → plain fallback")
            await process_essay_fallback(words_text, rate, audio, phrase_mode, audio_lang, display_lang)
            return

        # ── 4. Concat + trim background to exact text duration ────────────────
        bg_path = os.path.join(tmp_dir, "background.mp4")
        if not concat_and_trim_clips(clip_paths, total_seconds, bg_path):
            print("[/full] BG assembly failed → plain fallback")
            await process_essay_fallback(words_text, rate, audio, phrase_mode, audio_lang, display_lang)
            return

        # ── 5. Single-pass: pipe RGBA overlay into ffmpeg alongside bg video ──
        #    (No intermediate overlay file — alpha is preserved in the pipe)
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            silent_path = tmp.name
        final_path = silent_path

        try:
            loop = asyncio.get_event_loop()
            ok = await loop.run_in_executor(
                None,
                composite_video_single_pass,
                bg_path, display_units, rate, silent_path, display_lang,
            )
            if not ok:
                print("[/full] Composite failed → plain fallback")
                await process_essay_fallback(words_text, rate, audio, phrase_mode, audio_lang, display_lang)
                return

            # ── 6. Add TTS audio if requested ─────────────────────────────────
            if audio:
                final_path = await loop.run_in_executor(
                    None, apply_audio_if_requested,
                    silent_path, words_text, True, audio_lang,
                )

            if not os.path.exists(final_path):
                print("[/full] Final video missing")
                return

            status, body = await send_video_to_telegram(final_path)
            print(f"[/full] Telegram {status}: {body}")
        finally:
            for p in {silent_path, final_path}:
                try: os.remove(p)
                except Exception: pass
        # tmp_dir auto-cleaned: clips + bg deleted


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/full")
async def full_endpoint(
    background_tasks: BackgroundTasks,
    words:        str   = Query(...,                  description="Essay text (URL-encoded, supports Unicode)"),
    rate:         int   = Query(300,                  description="Words per minute (50–1000)"),
    audio:        str   = Query("f",                  description="Voiceover? t=yes, f=no"),
    phrase:       str   = Query("f",                  description="Phrase mode (2–3 words)? t=yes, f=no"),
    audiochoice:  str   = Query("en",                 description="gTTS language code, e.g. en, hi, es"),
    displaylang:  str   = Query("",                   description="Font language, e.g. en, hi (defaults to audiochoice)"),
    subreddit:    str   = Query(DEFAULT_SUBREDDIT,    description="Subreddit for background videos, e.g. dankvideos"),
    clipseconds:  float = Query(DEFAULT_CLIP_SECONDS, description="Seconds to take from end of each Reddit video (1–60)"),
):
    if not 50 <= rate <= 1000:
        return JSONResponse(status_code=400, content={"error": "rate must be 50–1000"})
    if not 1 <= clipseconds <= 60:
        return JSONResponse(status_code=400, content={"error": "clipseconds must be 1–60"})

    word_list = words.split()
    if not word_list:
        return JSONResponse(status_code=400, content={"error": "No words provided"})

    want_audio   = audio.strip().lower()       == "t"
    phrase_mode  = phrase.strip().lower()      == "t"
    audio_lang   = audiochoice.strip().lower() or DEFAULT_AUDIO_LANG
    display_lang = displaylang.strip().lower() or audio_lang

    if audio_lang not in SUPPORTED_AUDIO_LANGS:
        return JSONResponse(
            status_code=400,
            content={"error": f"audiochoice '{audio_lang}' not supported.", "supported": SUPPORTED_AUDIO_LANGS},
        )

    display_units   = group_into_phrases(word_list) if phrase_mode else word_list
    frames_per_word = max(1, round(FPS * 60.0 / rate))
    total_seconds   = len(display_units) * frames_per_word / FPS

    background_tasks.add_task(
        process_full,
        words, rate, want_audio, phrase_mode, audio_lang, display_lang,
        subreddit, clipseconds,
    )
    return {
        "status":            "processing",
        "word_count":        len(word_list),
        "rate_wpm":          rate,
        "audio":             want_audio,
        "audio_lang":        audio_lang,
        "display_lang":      display_lang,
        "phrase_mode":       phrase_mode,
        "subreddit":         f"r/{subreddit}",
        "clip_seconds":      clipseconds,
        "estimated_seconds": round(total_seconds, 1),
        "message":           "Video being generated — check Telegram shortly.",
    }


@app.get("/languages")
async def list_languages():
    return {"supported_languages": SUPPORTED_AUDIO_LANGS}


@app.get("/health")
async def health():
    return {"status": "ok"}