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

IMG_DURATION = 2.0

KB_ZOOM_START = 1.0
KB_ZOOM_END   = 1.08

# ─── /full endpoint constants ─────────────────────────────────────────────────
FULL_OVERLAY_BG        = (0, 0, 0, 175)
FULL_OVERLAY_PADDING_X = 48
FULL_OVERLAY_PADDING_Y = 28
FULL_OVERLAY_RADIUS    = 24

# ─── Reddit constants ─────────────────────────────────────────────────────────
REDDIT_JSON_URL          = "https://www.reddit.com/r/{subreddit}/.json"
REDDIT_POST_SLICE_START  = 2   # index 2 (3rd post, 0-based)
REDDIT_POST_SLICE_END    = 20  # inclusive upper bound index
DEFAULT_SUBREDDIT        = "dankvideos"
DEFAULT_CLIP_SECONDS     = 5   # seconds to take from the END of each reddit video
REDDIT_HEADERS           = {
    "User-Agent": "Mozilla/5.0 (compatible; PhotoEssayBot/1.0)"
}

# ─── Upstash Redis key ────────────────────────────────────────────────────────
REDIS_SEEN_VIDEOS_KEY = "photo_essay:seen_video_urls"

# ─── Supported gTTS language codes ────────────────────────────────────────────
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


# ─── /full overlay renderer ───────────────────────────────────────────────────

def _draw_rounded_rect_rgba(overlay: Image.Image, box: tuple, radius: int, fill: tuple) -> None:
    draw = ImageDraw.Draw(overlay)
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill)


def render_full_frame(word: str, font, bg_image: Image.Image, lang: str = "en") -> Image.Image:
    frame = bg_image.copy().convert("RGBA")

    is_phrase = " " in word
    if is_phrase:
        font = find_fitting_font(
            word, lang, WIDTH,
            max_size=font.size if hasattr(font, "size") else FONT_SIZE,
            padding=FULL_OVERLAY_PADDING_X * 2,
        )

    dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bbox  = dummy.textbbox((0, 0), word, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    pill_w = text_w + FULL_OVERLAY_PADDING_X * 2
    pill_h = text_h + FULL_OVERLAY_PADDING_Y * 2
    pill_x = (WIDTH  - pill_w) // 2
    pill_y = (HEIGHT - pill_h) // 2

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    _draw_rounded_rect_rgba(
        overlay,
        (pill_x, pill_y, pill_x + pill_w, pill_y + pill_h),
        FULL_OVERLAY_RADIUS,
        FULL_OVERLAY_BG,
    )
    frame = Image.alpha_composite(frame, overlay).convert("RGB")

    draw = ImageDraw.Draw(frame)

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

        x = (WIDTH  - w_b - w_p - w_a) // 2
        y = (HEIGHT - h) // 2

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

        x = (WIDTH  - w_b - w_p - w_a) // 2
        y = (HEIGHT - h) // 2

        if before:      draw.text((x, y), before,     font=font, fill=TEXT_COLOR); x += w_b
        if pivot_char:  draw.text((x, y), pivot_char, font=font, fill=RED_COLOR);  x += w_p
        if after:       draw.text((x, y), after,      font=font, fill=TEXT_COLOR)

    return frame


# ─── Reddit video fetching ────────────────────────────────────────────────────

async def fetch_reddit_video_urls(subreddit: str) -> list[str]:
    """
    Fetch posts from r/{subreddit}/.json, slice posts at indices 2–20 (0-based),
    sort them descending by upvotes, and return their fallback_url values
    for posts that have a reddit_video in media.
    """
    url = REDDIT_JSON_URL.format(subreddit=subreddit)
    try:
        async with httpx.AsyncClient(timeout=15, headers=REDDIT_HEADERS) as client:
            resp = await client.get(url)
        if resp.status_code != 200:
            print(f"[Reddit] HTTP {resp.status_code} for r/{subreddit}")
            return []

        data = resp.json()
        children = data.get("data", {}).get("children", [])

        # Slice posts at indices 2 to 20 (inclusive), i.e. 3rd to 21st post
        sliced = children[REDDIT_POST_SLICE_START : REDDIT_POST_SLICE_END + 1]

        # Sort descending by upvotes
        sliced.sort(key=lambda c: c.get("data", {}).get("ups", 0), reverse=True)

        urls = []
        for child in sliced:
            post_data = child.get("data", {})
            media = post_data.get("media") or {}
            reddit_video = media.get("reddit_video") or {}
            fallback_url = reddit_video.get("fallback_url")
            if fallback_url:
                # Strip query params added by Reddit for cleaner URL
                clean_url = fallback_url.split("?")[0]
                urls.append(clean_url)
                print(
                    f"[Reddit] ups={post_data.get('ups', 0):>6}  "
                    f"title={post_data.get('title', '')[:50]}  "
                    f"url={clean_url}"
                )

        print(f"[Reddit] Found {len(urls)} video URL(s) in r/{subreddit}")
        return urls

    except Exception as e:
        print(f"[Reddit] Error fetching r/{subreddit}: {e}")
        return []


async def fetch_fresh_reddit_video_urls(
    subreddit: str, videos_needed: int
) -> list[str]:
    """Filter out already-seen URLs using Redis."""
    all_urls = await fetch_reddit_video_urls(subreddit)
    if not all_urls:
        return []

    fresh: list[str] = []
    async with httpx.AsyncClient(timeout=10) as client:
        for url in all_urls:
            if not await video_url_is_seen(client, url):
                fresh.append(url)
            else:
                print(f"[Redis] skip (seen video): {url}")

    print(f"[Reddit/Redis] {len(fresh)} fresh video URL(s) available")
    return fresh  # caller decides how many to use


# ─── Video clip extraction (last N seconds) ───────────────────────────────────

def get_video_duration(path: str) -> float:
    """Use ffprobe to get the duration of a video file in seconds."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def extract_last_n_seconds(input_path: str, output_path: str, clip_seconds: float) -> bool:
    """
    Extract the last `clip_seconds` seconds of input_path into output_path,
    scaled and cropped to WIDTH x HEIGHT (720x1280), with no audio.
    """
    duration = get_video_duration(input_path)
    if duration <= 0:
        print(f"[ffmpeg] Could not determine duration for {input_path}")
        return False

    start = max(0.0, duration - clip_seconds)

    # Scale to fill 720x1280 (crop to exact dimensions), strip audio
    vf = (
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT}"
    )

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", input_path,
        "-t", str(clip_seconds),
        "-vf", vf,
        "-an",                        # no audio — we overlay our own TTS
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ffmpeg] extract_last_n_seconds error:\n{result.stderr}")
        return False
    return True


async def download_reddit_video(url: str, dest_path: str) -> bool:
    """Download a Reddit mp4 fallback_url to disk."""
    try:
        async with httpx.AsyncClient(
            timeout=60, headers=REDDIT_HEADERS, follow_redirects=True
        ) as client:
            async with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    print(f"[download] HTTP {resp.status_code} for {url}")
                    return False
                with open(dest_path, "wb") as f:
                    async for chunk in resp.aiter_bytes(chunk_size=65536):
                        f.write(chunk)
        return True
    except Exception as e:
        print(f"[download] Failed {url}: {e}")
        return False


async def prepare_background_clips(
    video_urls: list[str],
    clip_seconds: float,
    total_needed_seconds: float,
    tmp_dir: str,
) -> list[str]:
    """
    Download each Reddit video, extract its last `clip_seconds`,
    return list of clip file paths.  We stop once we have enough total duration
    (>= total_needed_seconds) or run out of URLs.
    """
    clip_paths: list[str] = []
    accumulated = 0.0

    sem = asyncio.Semaphore(3)

    async def process_one(idx: int, url: str) -> str | None:
        async with sem:
            raw_path  = os.path.join(tmp_dir, f"raw_{idx}.mp4")
            clip_path = os.path.join(tmp_dir, f"clip_{idx}.mp4")

            ok = await download_reddit_video(url, raw_path)
            if not ok:
                return None

            loop = asyncio.get_event_loop()
            success = await loop.run_in_executor(
                None, extract_last_n_seconds, raw_path, clip_path, clip_seconds
            )
            try:
                os.remove(raw_path)
            except Exception:
                pass

            if success and os.path.exists(clip_path):
                return clip_path
            return None

    tasks = [process_one(i, u) for i, u in enumerate(video_urls)]
    results = await asyncio.gather(*tasks)

    for path in results:
        if path is not None:
            clip_paths.append(path)
            accumulated += clip_seconds
            if accumulated >= total_needed_seconds:
                break

    print(f"[clips] Prepared {len(clip_paths)} clip(s), ~{accumulated:.1f}s total")
    return clip_paths


# ─── Concatenate + trim background video ──────────────────────────────────────

def concat_and_trim_clips(
    clip_paths: list[str], target_duration: float, output_path: str
) -> bool:
    """
    Concatenate all clip_paths into one video then trim to target_duration seconds.
    Uses ffmpeg concat demuxer.
    """
    if not clip_paths:
        return False

    # Write concat list file
    list_path = output_path + "_list.txt"
    with open(list_path, "w") as f:
        for p in clip_paths:
            f.write(f"file '{p}'\n")

    concat_path = output_path + "_concat.mp4"
    cmd_concat = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", list_path,
        "-c", "copy",
        concat_path,
    ]
    r = subprocess.run(cmd_concat, capture_output=True, text=True)
    try:
        os.remove(list_path)
    except Exception:
        pass

    if r.returncode != 0:
        print(f"[ffmpeg] concat error:\n{r.stderr}")
        return False

    # Trim to exact target duration
    cmd_trim = [
        "ffmpeg", "-y",
        "-i", concat_path,
        "-t", str(target_duration),
        "-c", "copy",
        output_path,
    ]
    r2 = subprocess.run(cmd_trim, capture_output=True, text=True)
    try:
        os.remove(concat_path)
    except Exception:
        pass

    if r2.returncode != 0:
        print(f"[ffmpeg] trim error:\n{r2.stderr}")
        return False

    return True


# ─── Frame extractor from background video ────────────────────────────────────

def extract_frames_from_video(video_path: str, total_frames: int) -> list[Image.Image]:
    """
    Extract exactly `total_frames` frames evenly spaced from video_path.
    Returns PIL Images in RGB.
    """
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[cv2] Cannot open {video_path}")
        return []

    total_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_vid_frames <= 0:
        cap.release()
        return []

    indices = [
        int(i * total_vid_frames / total_frames)
        for i in range(total_frames)
    ]

    frames: list[Image.Image] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            import numpy as np
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
        else:
            # Re-use last frame if read fails
            if frames:
                frames.append(frames[-1])

    cap.release()
    print(f"[frames] Extracted {len(frames)} frames from {video_path}")
    return frames


# ─── Video builder (video-background version) ─────────────────────────────────

def create_full_video_with_bg_video(
    words: list[str],
    wpm: int,
    bg_video_path: str,
    output_path: str,
    lang: str = "en",
):
    """
    Render the word-flash video using frames extracted from bg_video_path
    as the background instead of still images. The background video is
    already trimmed to match the text video duration.
    """
    import cv2, numpy as np

    font            = find_font(FONT_SIZE, lang)
    frames_per_word = max(1, round(FPS * 60.0 / wpm))
    total_frames    = len(words) * frames_per_word

    # Extract one background frame per output frame
    bg_frames = extract_frames_from_video(bg_video_path, total_frames)

    # Fallback: solid black if extraction failed
    if not bg_frames:
        print("[video] No bg frames — using black background")
        bg_frames = [Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)] * total_frames

    # Pad if we got fewer frames than needed (shouldn't normally happen)
    while len(bg_frames) < total_frames:
        bg_frames.append(bg_frames[-1])

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, FPS, (WIDTH, HEIGHT))

    frame_cursor = 0
    for word in words:
        for f in range(frames_per_word):
            bg_pil    = bg_frames[frame_cursor].resize((WIDTH, HEIGHT), Image.LANCZOS)
            composite = render_full_frame(word, font, bg_pil, lang)
            bgr       = cv2.cvtColor(np.array(composite), cv2.COLOR_RGB2BGR)
            writer.write(bgr)
            frame_cursor += 1

    writer.release()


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
        "-i", video_path, "-i", audio_path,
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-map", "0:v:0", "-map", "1:a:0",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg merge error:\n{result.stderr}")
        return False
    return True


# ─── Audio post-processing helper ─────────────────────────────────────────────

def apply_audio_if_requested(
    silent_video: str, words_text: str, audio: bool, audio_lang: str = "en",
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


# ─── Plain essay fallback (no background video) ───────────────────────────────

def _cv2_writer(path: str):
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, FPS, (WIDTH, HEIGHT))


def _pil_to_bgr(img: Image.Image):
    import cv2, numpy as np
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def create_video_plain(words: list[str], wpm: int, output_path: str, lang: str = "en"):
    """Minimal plain black-background word-flash video used as fallback."""
    font            = find_font(FONT_SIZE, lang)
    frames_per_word = max(1, round(FPS * 60.0 / wpm))
    writer          = _cv2_writer(output_path)

    for word in words:
        img  = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
        draw = ImageDraw.Draw(img)
        dummy_bbox = draw.textbbox((0, 0), word, font=font)
        tw = dummy_bbox[2] - dummy_bbox[0]
        th = dummy_bbox[3] - dummy_bbox[1]
        draw.text(((WIDTH - tw) // 2, (HEIGHT - th) // 2), word, font=font, fill=TEXT_COLOR)
        bgr = _pil_to_bgr(img)
        for _ in range(frames_per_word):
            writer.write(bgr)

    writer.release()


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
        await loop.run_in_executor(None, create_video_plain, display_units, rate, silent_path, display_lang)

        if audio:
            final_path = await loop.run_in_executor(
                None, apply_audio_if_requested, silent_path, words_text, True, audio_lang
            )

        if not os.path.exists(final_path):
            print("[fallback] Final video missing — aborting send")
            return

        status, body = await send_video_to_telegram(final_path)
        print(f"[fallback] Telegram {status}: {body}")
    finally:
        for p in {silent_path, final_path}:
            try: os.remove(p)
            except Exception: pass


# ─── Background task processor ────────────────────────────────────────────────

async def process_full(
    words_text: str,
    rate: int,
    audio: bool,
    phrase_mode: bool = False,
    audio_lang: str = "en",
    display_lang: str = "en",
    subreddit: str = DEFAULT_SUBREDDIT,
    clip_seconds: float = DEFAULT_CLIP_SECONDS,
):
    raw_words = words_text.split()
    if not raw_words:
        return

    display_units = group_into_phrases(raw_words) if phrase_mode else raw_words

    frames_per_word  = max(1, round(FPS * 60.0 / rate))
    total_frames     = len(display_units) * frames_per_word
    total_seconds    = total_frames / FPS

    print(
        f"[/full] {len(raw_words)} words @ {rate} wpm → {total_seconds:.1f}s "
        f"| phrase_mode={phrase_mode} | audio_lang={audio_lang} "
        f"| display_lang={display_lang} | subreddit=r/{subreddit} "
        f"| clip_seconds={clip_seconds}"
    )

    # ── 1. Fetch fresh Reddit video URLs ─────────────────────────────────────
    videos_needed = max(1, math.ceil(total_seconds / clip_seconds))
    fresh_urls    = await fetch_fresh_reddit_video_urls(subreddit, videos_needed)

    if not fresh_urls:
        print("[/full] No fresh Reddit videos — falling back to plain essay")
        await process_essay_fallback(words_text, rate, audio, phrase_mode, audio_lang, display_lang)
        return

    # ── 2. Mark URLs as seen in Redis ────────────────────────────────────────
    try:
        async with httpx.AsyncClient(timeout=10) as redis_client:
            await mark_video_urls_seen(redis_client, fresh_urls)
        print(f"[Redis] Marked {len(fresh_urls)} video URL(s) as seen")
    except Exception as e:
        print(f"[Redis] mark-seen failed (non-fatal): {e}")

    # ── 3. Download & extract last N seconds from each video ─────────────────
    with tempfile.TemporaryDirectory() as tmp_dir:
        clip_paths = await prepare_background_clips(
            fresh_urls, clip_seconds, total_seconds, tmp_dir
        )

        if not clip_paths:
            print("[/full] Clip extraction failed — falling back to plain essay")
            await process_essay_fallback(words_text, rate, audio, phrase_mode, audio_lang, display_lang)
            return

        # ── 4. Concatenate clips and trim to exact text video duration ────────
        bg_video_path = os.path.join(tmp_dir, "background.mp4")
        ok = concat_and_trim_clips(clip_paths, total_seconds, bg_video_path)
        if not ok or not os.path.exists(bg_video_path):
            print("[/full] Background video assembly failed — falling back to plain essay")
            await process_essay_fallback(words_text, rate, audio, phrase_mode, audio_lang, display_lang)
            return

        # ── 5. Render word-flash video over the background video ─────────────
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            silent_path = tmp.name

        final_path = silent_path
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                create_full_video_with_bg_video,
                display_units, rate, bg_video_path, silent_path, display_lang,
            )

            if audio:
                final_path = await loop.run_in_executor(
                    None, apply_audio_if_requested, silent_path, words_text, True, audio_lang
                )

            if not os.path.exists(final_path):
                print("[/full] Final video missing — aborting send")
                return

            status, body = await send_video_to_telegram(final_path)
            print(f"[/full] Telegram {status}: {body}")
        finally:
            for p in {silent_path, final_path}:
                try: os.remove(p)
                except Exception: pass
        # tmp_dir and all clip files are cleaned up automatically here


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/full")
async def full_endpoint(
    background_tasks: BackgroundTasks,
    words:        str   = Query(...,                      description="Essay text (URL-encoded, supports Unicode/Hindi)"),
    rate:         int   = Query(300,                      description="Words per minute (50–1000)"),
    audio:        str   = Query("f",                      description="Add voiceover? t=yes, f=no"),
    phrase:       str   = Query("f",                      description="Phrase mode (2–3 words at a time)? t=yes, f=no"),
    audiochoice:  str   = Query("en",                     description="gTTS language code for voiceover, e.g. en, hi, es, fr"),
    displaylang:  str   = Query("",                       description="Font language for rendering text, e.g. en, hi (defaults to audiochoice)"),
    subreddit:    str   = Query(DEFAULT_SUBREDDIT,        description="Reddit subreddit to pull background videos from, e.g. dankvideos"),
    clipseconds:  float = Query(DEFAULT_CLIP_SECONDS,     description="Seconds to take from the END of each Reddit video (1–60)"),
):
    """
    Full-screen Reddit video essay. Background frames are sourced from the
    top-upvoted posts (ranked 3–21) on the given subreddit. The last
    `clipseconds` seconds of each video are extracted and looped/trimmed
    to exactly match the word-flash text duration.
    Falls back to plain black-background essay if no videos are available.
    """
    if not 50 <= rate <= 1000:
        return JSONResponse(status_code=400, content={"error": "rate must be 50–1000"})
    if not 1 <= clipseconds <= 60:
        return JSONResponse(status_code=400, content={"error": "clipseconds must be 1–60"})

    word_list = words.split()
    if not word_list:
        return JSONResponse(status_code=400, content={"error": "No words provided"})

    want_audio   = audio.strip().lower()   == "t"
    phrase_mode  = phrase.strip().lower()  == "t"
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

    display_units    = group_into_phrases(word_list) if phrase_mode else word_list
    frames_per_word  = max(1, round(FPS * 60.0 / rate))
    total_seconds    = len(display_units) * frames_per_word / FPS
    videos_needed    = max(1, math.ceil(total_seconds / clipseconds))

    background_tasks.add_task(
        process_full,
        words, rate, want_audio, phrase_mode, audio_lang, display_lang,
        subreddit, clipseconds,
    )
    return {
        "status":            "processing",
        "endpoint":          "/full",
        "word_count":        len(word_list),
        "rate_wpm":          rate,
        "audio":             want_audio,
        "audio_lang":        audio_lang,
        "display_lang":      display_lang,
        "phrase_mode":       phrase_mode,
        "subreddit":         f"r/{subreddit}",
        "clip_seconds":      clipseconds,
        "estimated_seconds": round(total_seconds, 1),
        "videos_needed":     videos_needed,
        "message":           "Reddit video essay being generated — check Telegram shortly.",
    }


@app.get("/languages")
async def list_languages():
    """List all supported audiochoice language codes."""
    return {"supported_languages": SUPPORTED_AUDIO_LANGS}


@app.get("/health")
async def health():
    return {"status": "ok"}