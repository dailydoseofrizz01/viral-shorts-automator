import base64
import json
import os
import random
import shutil
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from PIL import Image, ImageDraw, ImageFont

# ================= CONFIGURATION =================
CHANNEL_NAME = os.getenv("CHANNEL_NAME", "Daily Dose of Rizz")
CHANNEL_HANDLE = os.getenv("CHANNEL_HANDLE", "@Dailydoseof_Rizz")
CHANNEL_SHORTS_URL = os.getenv(
    "CHANNEL_SHORTS_URL",
    "https://www.youtube.com/@Dailydoseof_Rizz/shorts",
)

BATCH_SIZE = int(os.getenv("COMPILATION_BATCH_SIZE", "90"))
PRIVACY_STATUS = os.getenv("COMPILATION_PRIVACY", "public")  # public | unlisted | private

# Transparency & Prompt Controls (0.0 = invisible, 1.0 = solid)
CTA_EVERY_N_CLIPS = int(os.getenv("CTA_EVERY_N_CLIPS", "5"))  # Show Like/Sub prompt every N clips
CTA_OPACITY = float(os.getenv("CTA_OPACITY", "0.42"))         # Translucent Subscribe + Like banner
TRANSITION_LOGO_OPACITY = float(os.getenv("TRANSITION_LOGO_OPACITY", "0.40"))
TRANSITION_AUDIO_VOLUME = float(os.getenv("TRANSITION_AUDIO_VOLUME", "0.30"))

WORK_DIR = Path("work_compile")
SEGMENTS_DIR = WORK_DIR / "segments"
ASSETS_DIR = Path("assets")
TRANSITION_VIDEO = ASSETS_DIR / "Transition" / "video_1.mp4"
CHANNEL_LOGO = ASSETS_DIR / "Logo.png"
FALLBACK_WATERMARK = ASSETS_DIR / "watermark.png"
FONTS_DIR = ASSETS_DIR / "fonts"
POSTED_HISTORY_FILE = Path("posted_history.json")
COMPILED_HISTORY_FILE = Path("compiled_history.json")
COOKIES_FILE = WORK_DIR / "cookies.txt"


# ================= UTILITIES =================
def run_cmd(cmd, check=True):
    print(f"[CMD] {' '.join(map(str, cmd))}", flush=True)
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if check and res.returncode != 0:
        print(f"[STDERR]\n{res.stderr[-2000:]}", flush=True)
        raise subprocess.CalledProcessError(res.returncode, cmd, res.stdout, res.stderr)
    return res


def get_duration(video_path: Path) -> float:
    res = run_cmd([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ])
    return float(res.stdout.strip())


def has_audio_stream(video_path: Path) -> bool:
    res = run_cmd([
        "ffprobe", "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=codec_type",
        "-of", "csv=p=0",
        str(video_path),
    ], check=False)
    return bool(res.stdout.strip())


def fmt_chapter_time(seconds: float) -> str:
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def load_compiled_history() -> dict:
    if COMPILED_HISTORY_FILE.exists():
        data = json.loads(COMPILED_HISTORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("compiled_video_ids", [])
            data.setdefault("compilations", [])
            return data
    return {"compiled_video_ids": [], "compilations": []}


def save_compiled_history(data: dict):
    COMPILED_HISTORY_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def setup_cookies_arg() -> list:
    raw = os.getenv("YTDLP_COOKIES", "").strip()
    if not raw:
        return []
    try:
        if "# Netscape" not in raw and "\t" not in raw:
            decoded = base64.b64decode(raw).decode("utf-8", errors="ignore")
            COOKIES_FILE.write_text(decoded, encoding="utf-8")
        else:
            COOKIES_FILE.write_text(raw, encoding="utf-8")
        return ["--cookies", str(COOKIES_FILE)]
    except Exception as e:
        print(f"[WARN] Could not parse YTDLP_COOKIES: {e}", flush=True)
        return []


def is_warp_live() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 1080), timeout=2):
            return True
    except OSError:
        return False


# ================= STEP 1: FETCH LATEST UNCOMPILED SHORTS =================
def fetch_channel_shorts(cookies_arg: list) -> list:
    """
    Fetches ALL public Shorts from CHANNEL_SHORTS_URL in chronological order
    (oldest -> newest) so compilations strictly batch 1-90, 91-180, 181-270, etc.
    """
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--dump-single-json",
        "--no-warnings",
    ]
    if is_warp_live():
        cmd += ["--proxy", "socks5h://127.0.0.1:1080"]
    if cookies_arg:
        cmd += cookies_arg
    cmd.append(CHANNEL_SHORTS_URL)

    res = run_cmd(cmd, check=False)
    items = []
    if res.returncode == 0 and res.stdout.strip():
        try:
            data = json.loads(res.stdout)
            for entry in data.get("entries") or []:
                vid = entry.get("id")
                if not vid:
                    continue
                items.append({
                    "id": vid,
                    "title": (entry.get("title") or "Public Rizz Moment").strip(),
                    "url": f"https://www.youtube.com/watch?v={vid}",
                })
        except json.JSONDecodeError:
            pass

    if items:
        items.reverse()  # Oldest -> Newest (Shorts 1-90, then 91-180, then 181-270)
        print(f"[Discovery] Found {len(items)} Shorts on {CHANNEL_SHORTS_URL}", flush=True)
        return items

    # Fallback: read yt_id entries logged by main.py in posted_history.json (oldest -> newest)
    if POSTED_HISTORY_FILE.exists():
        hist = json.loads(POSTED_HISTORY_FILE.read_text(encoding="utf-8"))
        rows = []
        for clip_list in hist.get("clips", {}).values():
            for rec in clip_list:
                yt_id = rec.get("yt_id")
                if yt_id:
                    rows.append((rec.get("posted_utc", ""), yt_id))
        rows.sort(key=lambda x: x[0])
        fallback_items = [
            {"id": vid, "title": f"Rizz Clip {i + 1}", "url": f"https://www.youtube.com/watch?v={vid}"}
            for i, (_, vid) in enumerate(rows)
        ]
        print(f"[Discovery] Fallback loaded {len(fallback_items)} Shorts from posted_history.json", flush=True)
        return fallback_items

    return []
    
# ================= STEP 2: GENERATE TRANSLUCENT OVERLAYS (PILLOW) =================
def load_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = []
    if FONTS_DIR.exists():
        candidates += sorted(FONTS_DIR.glob("*.ttf")) + sorted(FONTS_DIR.glob("*.otf"))
    candidates += [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    for fp in candidates:
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), size)
            except Exception:
                continue
    return ImageFont.load_default()


def load_channel_logo(max_size: int) -> Image.Image | None:
    logo_path = CHANNEL_LOGO if CHANNEL_LOGO.exists() else (
        FALLBACK_WATERMARK if FALLBACK_WATERMARK.exists() else None
    )
    if not logo_path:
        return None
    img = Image.open(logo_path).convert("RGBA")
    side = min(img.size)
    left = (img.width - side) // 2
    top = (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((max_size, max_size), Image.Resampling.LANCZOS)

    # Mask into a clean circle (removes square black corners & bottom-right sparkle)
    mask = Image.new("L", (max_size, max_size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, max_size - 1, max_size - 1), fill=255)
    out = Image.new("RGBA", (max_size, max_size), (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)
    return out

def apply_opacity(img: Image.Image, opacity: float) -> Image.Image:
    """Scales the alpha channel of an RGBA image to make it more transparent."""
    opacity = max(0.05, min(1.0, opacity))
    r, g, b, a = img.split()
    a = a.point(lambda px: int(px * opacity))
    return Image.merge("RGBA", (r, g, b, a))


def build_transition_brand_overlay(out_path: Path):
    """
    Translucent channel logo + channel name shown right in between clips
    over the TV static transition.
    """
    canvas = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    pill_w, pill_h = 980, 210
    x0 = (1920 - pill_w) // 2
    y0 = (1080 - pill_h) // 2
    draw.rounded_rectangle(
        [x0, y0, x0 + pill_w, y0 + pill_h],
        radius=36,
        fill=(10, 10, 14, 175),
        outline=(255, 255, 255, 130),
        width=3,
    )

    logo = load_channel_logo(145)
    text_x = x0 + 55
    if logo:
        ly = y0 + (pill_h - logo.height) // 2
        canvas.alpha_composite(logo, (x0 + 42, ly))
        text_x = x0 + 42 + logo.width + 34

    title_font = load_font(56)
    sub_font = load_font(32)
    draw.text((text_x, y0 + 48), CHANNEL_NAME.upper(), font=title_font, fill=(255, 255, 255, 255))
    draw.text((text_x, y0 + 122), f"{CHANNEL_HANDLE}  •  LIKE & SUBSCRIBE", font=sub_font, fill=(255, 220, 70, 255))

    apply_opacity(canvas, TRANSITION_LOGO_OPACITY).save(out_path, "PNG")


def build_cta_overlay(out_path: Path):
    """
    Translucent 'LIKE & SUBSCRIBE' prompt with channel logo and name
    fading in smoothly over the lower-middle frame after transitions.
    """
    canvas = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    card_w, card_h = 1040, 170
    x0 = (1920 - card_w) // 2
    y0 = 840
    draw.rounded_rectangle(
        [x0, y0, x0 + card_w, y0 + card_h],
        radius=32,
        fill=(12, 12, 16, 195),
        outline=(255, 255, 255, 135),
        width=3,
    )

    logo = load_channel_logo(118)
    text_x = x0 + 44
    if logo:
        ly = y0 + (card_h - logo.height) // 2
        canvas.alpha_composite(logo, (x0 + 34, ly))
        text_x = x0 + 34 + logo.width + 28

    title_font = load_font(44)
    sub_font = load_font(30)
    btn_font = load_font(30)

    draw.text((text_x, y0 + 36), CHANNEL_NAME.upper(), font=title_font, fill=(255, 255, 255, 255))
    draw.text((text_x, y0 + 96), "LIKE THIS VIDEO & SUBSCRIBE!", font=sub_font, fill=(255, 224, 90, 255))

    # Translucent red Subscribe pill on the right side of the card
    btn_w, btn_h = 240, 68
    bx0 = x0 + card_w - btn_w - 34
    by0 = y0 + (card_h - btn_h) // 2
    draw.rounded_rectangle([bx0, by0, bx0 + btn_w, by0 + btn_h], radius=34, fill=(235, 32, 39, 240))
    bbox = draw.textbbox((0, 0), "SUBSCRIBE", font=btn_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((bx0 + (btn_w - tw) // 2, by0 + (btn_h - th) // 2 - 4), "SUBSCRIBE", font=btn_font, fill=(255, 255, 255, 255))

    apply_opacity(canvas, CTA_OPACITY).save(out_path, "PNG")


# ================= STEP 3: DOWNLOAD & NORMALIZE TO 1920x1080 TS =================
def download_short(video_url: str, cookies_arg: list, out_path: Path) -> bool:
    fmt = (
        "bestvideo[width<=1080][ext=mp4]+bestaudio[ext=m4a]/"
        "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
    )
    base_opts = [
        "--js-runtimes", "deno",
        "--remote-components", "ejs:github",
        "--socket-timeout", "15",
        "--retries", "2",
        "--fragment-retries", "2",
        "--no-warnings",
    ]
    warp = is_warp_live()
    warp_arg = ["--proxy", "socks5h://127.0.0.1:1080"] if warp else []

    strategies = []
    if warp and cookies_arg:
        strategies.append(("WARP+cookies", [*warp_arg, *cookies_arg]))
        strategies.append(("WARP+cookies+tv", [*warp_arg, *cookies_arg, "--extractor-args", "youtube:player_client=tv,web"]))
    if cookies_arg:
        strategies.append(("direct+cookies", [*cookies_arg, "--force-ipv4"]))
    if warp:
        strategies.append(("WARP+android_vr", [*warp_arg, "--extractor-args", "youtube:player_client=android_vr"]))

    for label, extra_args in strategies:
        if out_path.exists():
            out_path.unlink()
        cmd = [
            "yt-dlp", *base_opts, *extra_args,
            "-f", fmt,
            "--merge-output-format", "mp4",
            "-o", str(out_path),
            video_url,
        ]
        print(f"[CMD:{label}] {' '.join(cmd)}", flush=True)
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        except subprocess.TimeoutExpired:
            print(f"[yt-dlp TIMEOUT:{label}] Exceeded 90s — moving to next strategy.", flush=True)
            continue

        if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 50_000:
            if "--cookies" in extra_args:
                (WORK_DIR / "cookies_ok.flag").write_text("ok", encoding="utf-8")
            return True

        err_lines = [ln.strip() for ln in (res.stderr or "").splitlines() if ln.strip()]
        if err_lines:
            print(f"[yt-dlp ERR:{label}] {' | '.join(err_lines[-2:])}", flush=True)

    return False

def build_transition_segment(brand_overlay: Path, out_ts: Path) -> float:
    if not TRANSITION_VIDEO.exists():
        raise FileNotFoundError(
            f"Missing transition video at {TRANSITION_VIDEO}. Upload video_1.mp4 there first."
        )

    cmd = ["ffmpeg", "-y", "-i", str(TRANSITION_VIDEO), "-i", str(brand_overlay)]
    if not has_audio_stream(TRANSITION_VIDEO):
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
        a_filter = "[2:a]atrim=0:1.0,asetpts=PTS-STARTPTS[aout]"
    else:
        a_filter = f"[0:a]volume={TRANSITION_AUDIO_VOLUME:.2f},aresample=async=1:first_pts=0[aout]"

    vf = (
        "[0:v]scale=1920:1080:force_original_aspect_ratio=increase,"
        "crop=1920:1080,fps=30,setsar=1[tr];"
        "[tr][1:v]overlay=0:0[vout]"
    )
    cmd += [
        "-filter_complex", f"{vf};{a_filter}",
        "-map", "[vout]", "-map", "[aout]",
        "-shortest",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-maxrate", "2800k", "-bufsize", "5600k",
        "-r", "30", "-g", "60", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
        "-f", "mpegts",
        str(out_ts),
    ]
    run_cmd(cmd)
    return get_duration(out_ts)


def encode_short_segment(raw_mp4: Path, out_ts: Path, cta_overlay: Path | None) -> float:
    """
    Places the 9:16 Short centered inside a 1920x1080 blurred-background canvas.
    Optionally fades in the translucent Subscribe + Like + Logo/Name prompt.
    """
    dur = get_duration(raw_mp4)
    cmd = ["ffmpeg", "-y", "-i", str(raw_mp4)]
    next_idx = 1

    base_vf = (
        "[0:v]split=2[bg][fg];"
        "[bg]scale=1920:1080:force_original_aspect_ratio=increase,"
        "crop=1920:1080,boxblur=24:4,eq=brightness=-0.14[bg_blur];"
        "[fg]scale=-2:1080:force_original_aspect_ratio=decrease[fg_sc];"
        "[bg_blur][fg_sc]overlay=(W-w)/2:(H-h)/2[base]"
    )

    if cta_overlay and cta_overlay.exists() and dur >= 4.0:
        cta_dur = min(4.6, dur - 0.4)
        fade_out_st = max(0.8, cta_dur - 0.5)
        cmd += ["-loop", "1", "-t", f"{cta_dur:.2f}", "-i", str(cta_overlay)]
        cta_idx = next_idx
        next_idx += 1
        v_filter = (
            f"{base_vf};"
            f"[{cta_idx}:v]format=rgba,"
            f"fade=t=in:st=0.25:d=0.40:alpha=1,"
            f"fade=t=out:st={fade_out_st:.2f}:d=0.45:alpha=1[cta];"
            f"[base][cta]overlay=0:0:eof_action=pass,fps=30,setsar=1[vout]"
        )
    else:
        v_filter = f"{base_vf};[base]fps=30,setsar=1[vout]"

    if has_audio_stream(raw_mp4):
        a_filter = "[0:a]aresample=async=1:first_pts=0[aout]"
    else:
        cmd += ["-f", "lavfi", "-t", f"{dur:.2f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
        a_idx = next_idx
        a_filter = f"[{a_idx}:a]acopy[aout]"

    cmd += [
        "-filter_complex", f"{v_filter};{a_filter}",
        "-map", "[vout]", "-map", "[aout]",
        "-t", f"{dur:.2f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
        "-maxrate", "2500k", "-bufsize", "5000k",
        "-r", "30", "-g", "60", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
        "-f", "mpegts",
        str(out_ts),
    ]
    run_cmd(cmd)
    return get_duration(out_ts)


# ================= STEP 4: YOUTUBE LONG-FORM UPLOAD =================
def upload_compilation_to_youtube(video_path: Path, title: str, description: str) -> str:
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"].strip(),
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YOUTUBE_CLIENT_ID"].strip(),
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"].strip(),
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    youtube = build("youtube", "v3", credentials=creds)

    raw_tags = [
        "rizz compilation",
        "public rizz",
        "w rizz",
        "street interview",
        "pickup lines",
        "public pickup lines",
        "smooth rizz",
        "omegle rizz",
        "ometv rizz",
        "funny flirting",
        "public flirting",
        "best pickup lines",
        "unspoken rizz",
        "rizz moments",
        "viral rizz",
        "w rizz or l rizz",
        "rizz god",
        "girl reactions",
        "dating street interviews",
        "try not to laugh rizz",
        "street rizz",
        "flirting compilation",
        "funny street interviews",
        "rizz lines",
        "daily dose of rizz",
    ]

    # Enforce YouTube's 500-char combined tag limit so the API never rejects the upload
    safe_tags, total_len = [], 0
    for tag in raw_tags:
        cost = len(tag) + (3 if " " in tag else 1)
        if total_len + cost <= 460:
            safe_tags.append(tag)
            total_len += cost

    body = {
        "snippet": {
            "title": title[:98],
            "description": description[:4950],
            "tags": safe_tags,
            "categoryId": "23",  # Comedy
        },
        "status": {
            "privacyStatus": PRIVACY_STATUS,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=8 * 1024 * 1024,
        resumable=True,
    )
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    last_pct = -1
    while response is None:
        status, response = request.next_chunk()
        if status:
            pct = int(status.progress() * 100)
            if pct >= last_pct + 5:
                print(f"[YouTube] Upload progress: {pct}%", flush=True)
                last_pct = pct

    print(f"[YouTube] Uploaded compilation Video ID: {response['id']}", flush=True)
    return response["id"]

# ================= MAIN =================
def main():
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    SEGMENTS_DIR.mkdir(parents=True)

    cookies_arg = setup_cookies_arg()
    history = load_compiled_history()
    already_compiled = set(history["compiled_video_ids"])

    all_shorts = fetch_channel_shorts(cookies_arg)
    new_shorts = [s for s in all_shorts if s["id"] not in already_compiled]

    print(
        f"[Status] New uncompiled Shorts available: {len(new_shorts)} / {BATCH_SIZE} required.",
        flush=True,
    )
    if len(new_shorts) < BATCH_SIZE:
        print(f"[Skip] Waiting for {BATCH_SIZE - len(new_shorts)} more new Shorts. Exiting cleanly.", flush=True)
        return

    target_batch = new_shorts[:BATCH_SIZE]
    episode_num = len(history["compilations"]) + 1

    # Generate translucent Pillow overlays
    trans_overlay = WORK_DIR / "transition_brand.png"
    cta_overlay = WORK_DIR / "cta_banner.png"
    build_transition_brand_overlay(trans_overlay)
    build_cta_overlay(cta_overlay)

    # Normalize TV static transition once
    transition_ts = SEGMENTS_DIR / "transition.ts"
    transition_dur = build_transition_segment(trans_overlay, transition_ts)

    concat_lines = []
    chapters = []
    compiled_ids = []
    elapsed = 0.0

    consecutive_failures = 0

    for idx, item in enumerate(target_batch):
        raw_mp4 = WORK_DIR / f"raw_{idx:03d}.mp4"
        seg_ts = SEGMENTS_DIR / f"seg_{idx:03d}.ts"

        if idx > 0:
            time.sleep(random.uniform(1.5, 3.0))

        print(f"\n[Clip {idx + 1}/{len(target_batch)}] Downloading {item['id']} — {item['title']}", flush=True)
        if not download_short(item["url"], cookies_arg, raw_mp4):
            print(f"[WARN] Skipping unavailable Short {item['id']}", flush=True)
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError("5 consecutive Shorts failed to download — check [yt-dlp ERR] above.")
            continue
        consecutive_failures = 0
    
        show_cta = (idx == 0) or ((idx + 1) % CTA_EVERY_N_CLIPS == 0) or (idx == len(target_batch) - 1)
        try:
            seg_dur = encode_short_segment(raw_mp4, seg_ts, cta_overlay if show_cta else None)
        except Exception as e:
            print(f"[WARN] Encoding failed for {item['id']} ({e}); skipping.", flush=True)
            if raw_mp4.exists():
                raw_mp4.unlink()
            continue
        finally:
            if raw_mp4.exists():
                raw_mp4.unlink()

        if concat_lines:
            concat_lines.append(f"file '{transition_ts.resolve()}'")
            elapsed += transition_dur

        clean_title = item["title"].split("#")[0].strip()[:34] or f"Rizz Moment {len(compiled_ids) + 1}"
        chapters.append(f"{fmt_chapter_time(elapsed)} {clean_title}")
        concat_lines.append(f"file '{seg_ts.resolve()}'")
        elapsed += seg_dur
        compiled_ids.append(item["id"])

    if len(compiled_ids) < max(1, int(BATCH_SIZE * 0.7)):
        raise RuntimeError(
            f"Only {len(compiled_ids)}/{BATCH_SIZE} Shorts downloaded cleanly. Aborting upload."
        )

    concat_list = WORK_DIR / "concat.txt"
    concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    final_mp4 = WORK_DIR / f"compilation_ep{episode_num}.mp4"
    print(f"\n[Concat] Stitching {len(compiled_ids)} Shorts (~{elapsed / 60:.1f} mins)...", flush=True)
    run_cmd([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", "-bsf:a", "aac_adtstoasc",
        "-movflags", "+faststart",
        str(final_mp4),
    ])

    size_mb = final_mp4.stat().st_size / (1024 * 1024)
    print(f"[Build] Compilation ready: {final_mp4} ({size_mb:.1f} MB)", flush=True)

    video_title = f"Ultimate Public Rizz Compilation Vol. {episode_num} ({len(compiled_ids)} Viral Moments) 🔥😳"

    intro = (
        f"🔥 {len(compiled_ids)} of the smoothest, funniest, and wildest public rizz, street interview, "
        f"and Omegle pickup line moments back-to-back!\n\n"
        f"👍 Like this video & 🔔 Subscribe to {CHANNEL_NAME} ({CHANNEL_HANDLE}) for daily rizz!\n\n"
    )
    footer = (
        "\n\n⚖️ Copyright Disclaimer:\n"
        "Under Section 107 of the Copyright Act 1976, allowance is made for \"fair use\" for purposes "
        "such as criticism, comment, entertainment, and parody. This compilation is edited for "
        "entertainment purposes only and we do not claim ownership of the original clips.\n"
        "🙌 All rights belong to the respective creator. Reach out at dailydoseofrizz01@gmail.com "
        "for any concerns.\n\n"
        "#rizz #publicrizz #wrizz #streetinterview #pickuplines #rizzcompilation #omegle #viral"
    )

    # Fit as many clickable chapters as possible without pushing the disclaimer/hashtags past 5,000 chars
    chapters_header = "⏱️ Chapters:\n"
    budget = 4950 - len(intro) - len(chapters_header) - len(footer)
    fitted_chapters = []
    used = 0
    for ch in chapters:
        if used + len(ch) + 1 > budget:
            break
        fitted_chapters.append(ch)
        used += len(ch) + 1

    description = f"{intro}{chapters_header}" + "\n".join(fitted_chapters) + footer

    yt_id = upload_compilation_to_youtube(final_mp4, video_title, description)

    history["compiled_video_ids"].extend(compiled_ids)
    history["compilations"].append({
        "episode": episode_num,
        "yt_id": yt_id,
        "clip_count": len(compiled_ids),
        "duration_min": round(elapsed / 60, 1),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    save_compiled_history(history)
    print(f"[Done] Compilation Vol. {episode_num} uploaded: https://www.youtube.com/watch?v={yt_id}", flush=True)


if __name__ == "__main__":
    main()
