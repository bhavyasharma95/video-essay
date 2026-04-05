import os
import math
import tempfile
import subprocess
import httpx
import asyncio
import io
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

IMG_PANEL_H  = int(HEIGHT * 2 / 3)
WORD_PANEL_H = HEIGHT - IMG_PANEL_H
CLIP_DURATION = 15.0          # seconds to trim from the END of each Reddit video

KB_ZOOM_START = 1.0
KB_ZOOM_END   = 1.08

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

# ─── Reddit constants ─────────────────────────────────────────────────────────
REDDIT_CHILD_RANGE   = range(3, 22)   # indices 3–21 inclusive
DEFAULT_SUBREDDIT    = "dankvideos"
REDDIT_HEADERS       = {
    "User-Agent": "photo-essay-bot/1.0 (by /u/photo_essay_bot)"
}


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
            headers=_upstash_headers(),
            timeout=5,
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
            headers=_upstash_headers(),
            timeout=5,
        )
        print(f"[Redis] sadd video URLs result: {r.json()}")
    except Exception as e:
        print(f"[Redis] sadd error (non-fatal): {e}")


# ─── Phrase grouper ───────────────────────────────────────────────────────────

def group_into_phrases(words: list[str], max_words: int = 3) -> list[str]:
    phrases = []
    i = 0
    while i < len(words):
        first = words[i]
        chunk = max_words if len(first) <= 3 else min(2, max_words)
        phrases.append(" ".join(words[i : i + chunk]))
        i += chunk
    return phrases


# ─── Helpers ──────────────────────────────────────────────────────────────────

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
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
    elif lang in other_indic:
        candidates = [
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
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
    text: str,
    lang: str,
    panel_w: int,
    max_size: int = FONT_SIZE,
    min_size: int = 24,
    padding: int = 40,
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


# ─── Word-panel renderer ──────────────────────────────────────────────────────

def render_word_panel(word: str, font, panel_w: int, panel_h: int, lang: str = "en") -> Image.Image:
    img  = Image.new("RGB", (panel_w, panel_h), BG_COLOR)
    draw = ImageDraw.Draw(img)

    is_phrase = " " in word
    if is_phrase:
        font = find_fitting_font(word, lang, panel_w, max_size=font.size if hasattr(font, "size") else FONT_SIZE)

    if is_phrase:
        tokens = word.split()
        first  = tokens[0]
        rest   = " ".join(tokens[1:])

        pivot_idx      = get_pivot_index(first)
        alpha_count    = 0
        pivot_char_idx = 0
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

        x = (panel_w - w_b - w_p - w_a) // 2
        y = (panel_h - h) // 2

        if before:
            draw.text((x, y), before, font=font, fill=TEXT_COLOR);  x += w_b
        if pivot_char:
            draw.text((x, y), pivot_char, font=font, fill=RED_COLOR); x += w_p
        if after_full:
            draw.text((x, y), after_full, font=font, fill=TEXT_COLOR)

    else:
        pivot_idx      = get_pivot_index(word)
        alpha_count    = 0
        pivot_char_idx = 0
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

        x = (panel_w - w_b - w_p - w_a) // 2
        y = (panel_h - h) // 2

        if before:
            draw.text((x, y), before, font=font, fill=TEXT_COLOR);  x += w_b
        if pivot_char:
            draw.text((x, y), pivot_char, font=font, fill=RED_COLOR); x += w_p
        if after:
            draw.text((x, y), after, font=font, fill=TEXT_COLOR)

    cx, tw2 = panel_w // 2, 3
    tick = (180, 30, 30)
    draw.rectangle([cx - tw2//2, 6,            cx + tw2//2, 20],           fill=tick)
    draw.rectangle([cx - tw2//2, panel_h - 20, cx + tw2//2, panel_h - 6], fill=tick)

    return img


# ─── Reddit video helpers ─────────────────────────────────────────────────────

async def fetch_reddit_video_urls(subreddit: str) -> list[str]:
    """
    Fetch video fallback_urls from r/<subreddit>/.json.
    Looks at children at indices 3–21 for reddit_video entries.
    """
    api_url = f"https://www.reddit.com/r/{subreddit}/.json?limit=25"
    try:
        async with httpx.AsyncClient(timeout=15, headers=REDDIT_HEADERS) as client:
            resp = await client.get(api_url)
        if resp.status_code != 200:
            print(f"[Reddit] HTTP {resp.status_code} fetching r/{subreddit}")
            return []

        data = resp.json()
        children = data.get("data", {}).get("children", [])
        urls: list[str] = []

        for i in REDDIT_CHILD_RANGE:
            if i >= len(children):
                break
            child = children[i]
            try:
                video_url = (
                    child["data"]["media"]["reddit_video"]["fallback_url"]
                )
                # Strip query params that can cause issues
                video_url = video_url.split("?")[0]
                urls.append(video_url)
            except (KeyError, TypeError):
                # This child doesn't have a reddit video — skip silently
                pass

        print(f"[Reddit] Found {len(urls)} video URL(s) in r/{subreddit}")
        return urls

    except Exception as e:
        print(f"[Reddit] Error fetching r/{subreddit}: {e}")
        return []


async def fetch_fresh_video_urls(subreddit: str, videos_needed: int) -> list[str]:
    """Return unseen video URLs from the subreddit, up to videos_needed + a small buffer."""
    all_urls = await fetch_reddit_video_urls(subreddit)
    if not all_urls:
        return []

    fresh_urls: list[str] = []
    async with httpx.AsyncClient(timeout=10) as client:
        for url in all_urls:
            if not await video_url_is_seen(client, url):
                fresh_urls.append(url)
            else:
                print(f"[Redis] skip (seen video): {url}")

    print(f"[Reddit] {len(fresh_urls)} fresh video URL(s) found")
    return fresh_urls[:videos_needed + 5]


def download_and_trim_video(url: str, output_path: str, duration: float = CLIP_DURATION) -> bool:
    """
    Download a Reddit video and trim the last `duration` seconds using ffmpeg.
    Returns True on success.
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        raw_path = tmp.name

    try:
        # Step 1: download with ffmpeg (handles redirects + HLS-like URLs better than httpx)
        dl_cmd = [
            "ffmpeg", "-y",
            "-headers", f"User-Agent: {REDDIT_HEADERS['User-Agent']}\r\n",
            "-i", url,
            "-c", "copy",
            raw_path,
        ]
        result = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or not os.path.exists(raw_path):
            print(f"[ffmpeg] download failed for {url}:\n{result.stderr[-500:]}")
            return False

        # Step 2: probe duration
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            raw_path,
        ]
        probe = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=15)
        if probe.returncode != 0:
            print(f"[ffprobe] probe failed: {probe.stderr}")
            return False

        total_dur = float(probe.stdout.strip())
        trim_start = max(0.0, total_dur - duration)

        # Step 3: trim last N seconds, scale + crop to portrait (WIDTH × IMG_PANEL_H)
        # We scale so the video fills IMG_PANEL_H height, then centre-crop to WIDTH width.
        vf = (
            f"trim=start={trim_start:.3f},"
            f"setpts=PTS-STARTPTS,"
            f"scale=-2:{IMG_PANEL_H},"
            f"crop={WIDTH}:{IMG_PANEL_H}"
        )
        trim_cmd = [
            "ffmpeg", "-y",
            "-i", raw_path,
            "-vf", vf,
            "-an",                    # no audio in clip — we add TTS later
            "-r", str(FPS),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            output_path,
        ]
        result = subprocess.run(trim_cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            print(f"[ffmpeg] trim failed for {url}:\n{result.stderr[-500:]}")
            return False

        return True

    except subprocess.TimeoutExpired:
        print(f"[ffmpeg] timeout processing {url}")
        return False
    except Exception as e:
        print(f"[ffmpeg] unexpected error for {url}: {e}")
        return False
    finally:
        try:
            os.remove(raw_path)
        except Exception:
            pass


async def prepare_video_clips(urls: list[str]) -> list[str]:
    """
    Download & trim each URL in parallel (semaphore=3).
    Returns list of paths to trimmed .mp4 clip files (caller must delete them).
    """
    sem = asyncio.Semaphore(3)
    clip_paths: list[str] = []
    path_lock = asyncio.Lock()

    async def process_one(url: str):
        async with sem:
            with tempfile.NamedTemporaryFile(suffix="_clip.mp4", delete=False) as tmp:
                clip_path = tmp.name
            loop = asyncio.get_event_loop()
            ok = await loop.run_in_executor(
                None, download_and_trim_video, url, clip_path
            )
            if ok and os.path.exists(clip_path) and os.path.getsize(clip_path) > 1024:
                async with path_lock:
                    clip_paths.append(clip_path)
                return url   # return URL so we can mark it seen
            else:
                try:
                    os.remove(clip_path)
                except Exception:
                    pass
                return None

    tasks = [process_one(u) for u in urls]
    results = await asyncio.gather(*tasks)
    successful_urls = [r for r in results if r is not None]

    # Mark successfully processed URLs as seen
    try:
        async with httpx.AsyncClient(timeout=10) as redis_client:
            await mark_video_urls_seen(redis_client, successful_urls)
        print(f"[Redis] Marked {len(successful_urls)} video URL(s) as seen")
    except Exception as e:
        print(f"[Redis] mark-seen failed (non-fatal): {e}")

    print(f"[clips] {len(clip_paths)} clip(s) ready out of {len(urls)} attempted")
    return clip_paths


# ─── Video builder (video-clips edition) ─────────────────────────────────────

def _cv2_writer(path: str):
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, FPS, (WIDTH, HEIGHT))


def _pil_to_bgr(img: Image.Image):
    import cv2, numpy as np
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def create_photo_essay_video(
    words: list[str],
    wpm: int,
    clip_paths: list[str],
    output_path: str,
    lang: str = "en",
):
    """
    Build the essay video.
    Top panel = rolling frames from trimmed Reddit video clips (looped).
    Bottom panel = word/phrase with pivot highlight.
    """
    import cv2

    font            = find_font(FONT_SIZE, lang)
    frames_per_word = max(1, round(FPS * 60.0 / wpm))

    # ── Pre-open all clips ────────────────────────────────────────────────────
    caps: list[cv2.VideoCapture] = []
    for p in clip_paths:
        cap = cv2.VideoCapture(p)
        if cap.isOpened():
            caps.append(cap)
        else:
            print(f"[cv2] Could not open clip: {p}")

    if not caps:
        print("[video] No usable clips — aborting")
        return

    # We'll serve frames from caps round-robin, restarting each cap when exhausted.
    cap_idx    = 0
    writer     = _cv2_writer(output_path)

    for word in words:
        word_panel = render_word_panel(word, font, WIDTH, WORD_PANEL_H, lang)
        word_panel_bgr = _pil_to_bgr(word_panel)

        for _ in range(frames_per_word):
            # Try to read next frame from current cap
            frame_read = False
            attempts   = 0
            while attempts < len(caps):
                ret, frame = caps[cap_idx].read()
                if ret:
                    frame_read = True
                    break
                # Cap exhausted — restart it and move to next
                caps[cap_idx].set(cv2.CAP_PROP_POS_FRAMES, 0)
                cap_idx = (cap_idx + 1) % len(caps)
                attempts += 1

            if not frame_read:
                # All caps returned nothing — create a black frame
                import numpy as np
                frame = np.zeros((IMG_PANEL_H, WIDTH, 3), dtype="uint8")

            # Resize/crop frame to exact panel dimensions
            fh, fw = frame.shape[:2]
            if fw != WIDTH or fh != IMG_PANEL_H:
                import numpy as np
                scale  = max(WIDTH / fw, IMG_PANEL_H / fh)
                nw, nh = int(fw * scale), int(fh * scale)
                frame  = cv2.resize(frame, (nw, nh))
                # Centre-crop
                x0 = (nw - WIDTH)  // 2
                y0 = (nh - IMG_PANEL_H) // 2
                frame = frame[y0:y0 + IMG_PANEL_H, x0:x0 + WIDTH]

            # Stack top (video clip) + bottom (word panel)
            import numpy as np
            composite = np.vstack([frame, word_panel_bgr])
            writer.write(composite)

    writer.release()
    for cap in caps:
        cap.release()


# ─── Audio generation ─────────────────────────────────────────────────────────

def generate_tts_audio(text: str, output_mp3: str, lang: str = "en") -> bool:
    try:
        from gtts import gTTS, lang as gtts_lang
        available = gtts_lang.tts_langs()
        if lang not in available:
            print(f"[TTS] Language '{lang}' not supported by gTTS — falling back to 'en'")
            lang = "en"
        tts = gTTS(text=text, lang=lang, slow=False)
        tts.save(output_mp3)
        return True
    except Exception as e:
        print(f"gTTS error: {e}")
        return False


def merge_audio_video(video_path: str, audio_path: str, output_path: str) -> bool:
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", audio_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "128k",
        "-shortest",
        "-map", "0:v:0",
        "-map", "1:a:0",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg merge error:\n{result.stderr}")
        return False
    return True


# ─── Audio post-processing helper ─────────────────────────────────────────────

def apply_audio_if_requested(
    silent_video: str,
    words_text: str,
    audio: bool,
    audio_lang: str = "en",
) -> str:
    if not audio:
        return silent_video

    mp3_path   = silent_video.replace(".mp4", "_audio.mp3")
    final_path = silent_video.replace(".mp4", "_final.mp4")

    ok = generate_tts_audio(words_text, mp3_path, lang=audio_lang)
    if not ok:
        print("[audio] TTS failed — sending silent video")
        return silent_video

    ok = merge_audio_video(silent_video, mp3_path, final_path)

    for p in [mp3_path, silent_video]:
        try:
            os.remove(p)
        except Exception:
            pass

    if ok:
        return final_path
    else:
        print("[audio] ffmpeg merge failed")
        return final_path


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


# ─── Background task processor ───────────────────────────────────────────────

async def process_photo_essay(
    words_text: str,
    rate: int,
    audio: bool,
    phrase_mode: bool = False,
    audio_lang: str = "en",
    display_lang: str = "en",
    subreddit: str = DEFAULT_SUBREDDIT,
):
    raw_words = words_text.split()
    if not raw_words:
        return

    display_units = group_into_phrases(raw_words) if phrase_mode else raw_words

    total_seconds  = len(raw_words) / rate * 60
    # Each clip is CLIP_DURATION seconds; calculate how many distinct clips we'd like
    clips_needed   = max(1, math.ceil(total_seconds / CLIP_DURATION))

    print(
        f"[/photo-essay] {len(raw_words)} words @ {rate} wpm → {total_seconds:.1f}s "
        f"→ need ~{clips_needed} clip(s) | subreddit=r/{subreddit} | "
        f"phrase_mode={phrase_mode} | audio_lang={audio_lang} | display_lang={display_lang}"
    )

    # ── Fetch fresh Reddit video URLs ─────────────────────────────────────────
    video_urls = await fetch_fresh_video_urls(subreddit, clips_needed)

    if not video_urls:
        print(f"[/photo-essay] No fresh videos from r/{subreddit} — aborting")
        return

    # ── Download & trim clips in parallel ────────────────────────────────────
    clip_paths = await prepare_video_clips(video_urls)

    if not clip_paths:
        print("[/photo-essay] All clip downloads failed — aborting")
        return

    # Loop clips if we got fewer than needed (shouldn't need many; just defensive)
    while len(clip_paths) < clips_needed:
        clip_paths = (clip_paths * 2)[:clips_needed]

    # ── Build video ───────────────────────────────────────────────────────────
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        silent_path = tmp.name

    final_path = silent_path
    try:
        loop = asyncio.get_event_loop()

        await loop.run_in_executor(
            None, create_photo_essay_video,
            display_units, rate, clip_paths, silent_path, display_lang
        )

        if audio:
            final_path = await loop.run_in_executor(
                None, apply_audio_if_requested,
                silent_path, words_text, True, audio_lang
            )

        if not os.path.exists(final_path):
            print("[/photo-essay] Final video missing — aborting send")
            return

        status, body = await send_video_to_telegram(final_path)
        print(f"[/photo-essay] Telegram {status}: {body}")
    finally:
        # Clean up all clip temp files
        for p in clip_paths:
            try:
                os.remove(p)
            except Exception:
                pass
        for p in {silent_path, final_path}:
            try:
                os.remove(p)
            except Exception:
                pass


# ─── Route ────────────────────────────────────────────────────────────────────

@app.get("/photo-essay")
async def photo_essay_endpoint(
    background_tasks: BackgroundTasks,
    words:       str = Query(...,              description="Essay text (URL-encoded, supports Unicode/Hindi)"),
    rate:        int = Query(300,              description="Words per minute (50–1000)"),
    audio:       str = Query("f",             description="Add voiceover? t=yes, f=no"),
    phrase:      str = Query("f",             description="Phrase mode (2–3 words at a time)? t=yes, f=no"),
    audiochoice: str = Query("en",            description="gTTS language code for voiceover, e.g. en, hi, es, fr"),
    displaylang: str = Query("",             description="Font language for rendering text, e.g. en, hi (defaults to audiochoice)"),
    subreddit:   str = Query(DEFAULT_SUBREDDIT, description="Reddit subreddit to pull videos from (e.g. dankvideos, funny, memes)"),
):
    if not 50 <= rate <= 1000:
        return JSONResponse(status_code=400, content={"error": "rate must be 50–1000"})
    word_list = words.split()
    if not word_list:
        return JSONResponse(status_code=400, content={"error": "No words provided"})

    # Basic subreddit name sanitisation
    subreddit = subreddit.strip().lstrip("/").split("/")[0]
    if not subreddit:
        subreddit = DEFAULT_SUBREDDIT

    want_audio   = audio.strip().lower()  == "t"
    phrase_mode  = phrase.strip().lower() == "t"
    audio_lang   = audiochoice.strip().lower() or DEFAULT_AUDIO_LANG
    display_lang = displaylang.strip().lower() or audio_lang

    if audio_lang not in SUPPORTED_AUDIO_LANGS:
        return JSONResponse(
            status_code=400,
            content={
                "error": f"audiochoice '{audio_lang}' not in supported list.",
                "supported": SUPPORTED_AUDIO_LANGS,
            },
        )

    total_seconds = len(word_list) / rate * 60
    clips_needed  = max(1, math.ceil(total_seconds / CLIP_DURATION))

    background_tasks.add_task(
        process_photo_essay,
        words, rate, want_audio, phrase_mode, audio_lang, display_lang, subreddit,
    )
    return {
        "status":            "processing",
        "endpoint":          "/photo-essay",
        "word_count":        len(word_list),
        "rate_wpm":          rate,
        "audio":             want_audio,
        "audio_lang":        audio_lang,
        "display_lang":      display_lang,
        "phrase_mode":       phrase_mode,
        "subreddit":         f"r/{subreddit}",
        "clip_duration_sec": CLIP_DURATION,
        "estimated_seconds": round(total_seconds, 1),
        "clips_needed":      clips_needed,
        "message":           "Photo-essay video being generated — check Telegram shortly.",
    }


@app.get("/health")
async def health():
    return {"status": "ok"}