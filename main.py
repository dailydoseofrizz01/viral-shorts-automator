import base64
import hashlib
import json
import os
import random
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from youtube_transcript_api import YouTubeTranscriptApi

# ================= CONFIGURATION =================
GEMINI_MODELS = [
    os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
]
IG_API_VERSION = os.getenv("IG_API_VERSION", "v27.0")
SCHEDULE_OFFSET_MINUTES = int(os.getenv("SCHEDULE_OFFSET_MINUTES", "10"))
MAX_SHORT_SECONDS = 58.0  # Keep strictly under 60s for Shorts & Reels

# Strict Viral Content Filters
MIN_SOURCE_DURATION_SEC = 18        # Skip tiny bumpers/memes
MAX_SOURCE_DURATION_SEC = 720       # Cap at 12 minutes (no 1-hr podcasts/streams)
MIN_VIEW_COUNT = 50_000             # Preferred viral threshold (auto-relaxes if pool runs dry)
PLAYLIST_SCAN_LIMIT = 120           # Deep scan per channel so pool never starves
MAX_CANDIDATE_ATTEMPTS = 8          # Max videos to download & evaluate per run
PASS_RIZZ_SCORE = 6                 # Publish immediately if Gemini scores >= 6/10
MIN_BACKUP_SCORE = 4                # Keep best 4-5/10 clip as backup instead of crashing

# Viral Caption Styling (1080x1920 vertical canvas)
CAPTION_FONT_NAME = "Montserrat ExtraBold"
CAPTION_FONT_SIZE = 92
CAPTION_WORDS_PER_CHUNK = 3
CAPTION_MARGIN_V = 440  # Safe height above YouTube Shorts & Instagram Reels bottom UI

WORK_DIR = Path("work_tmp")
ASSETS_DIR = Path("assets")
MEMES_DIR = ASSETS_DIR / "memes"
AUDIO_DIR = ASSETS_DIR / "audio"
FONTS_DIR = ASSETS_DIR / "fonts"
WATERMARK_IMG = ASSETS_DIR / "watermark.png"
EDITOR_SCRIPT = Path("editor_tool/scripts/edit.sh")
HISTORY_FILE = Path("posted_history.json")
SOURCES_FILE = Path("sources.txt")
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


def sec_to_hhmmss(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def fmt_ass_time(seconds: float) -> str:
    total_cs = max(0, int(round(float(seconds) * 100)))
    h, rem = divmod(total_cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def load_history() -> dict:
    if HISTORY_FILE.exists():
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("clips", {})
            data.setdefault("rejected", [])
            data.setdefault("recent_memes", [])
            data.setdefault("recent_audio", [])
            return data
    return {"clips": {}, "rejected": [], "recent_memes": [], "recent_audio": []}


def save_history(history: dict):
    history["recent_memes"] = history.get("recent_memes", [])[-6:]
    history["recent_audio"] = history.get("recent_audio", [])[-6:]
    history["rejected"] = list(dict.fromkeys(history.get("rejected", [])))[-800:]
    HISTORY_FILE.write_text(json.dumps(history, indent=2), encoding="utf-8")


def setup_cookies_arg() -> list:
    """Writes optional Netscape cookies secret (plain or base64) for yt-dlp."""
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


def gemini_generate_json(client: genai.Client, contents, temperature: float = 0.7) -> dict:
    """Retries on 503/429 spikes and fails over cleanly across Gemini Flash models."""
    last_err = None
    for model_name in dict.fromkeys(GEMINI_MODELS):
        for attempt in range(1, 4):
            try:
                res = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=temperature,
                    ),
                )
                print(f"[Gemini] Success using {model_name}", flush=True)
                return json.loads(res.text)
            except Exception as e:
                last_err = e
                msg = str(e)
                retryable = any(k in msg for k in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "overloaded"))
                print(f"[WARN] {model_name} attempt {attempt}/3 failed: {msg[:180]}", flush=True)
                if retryable:
                    time.sleep(attempt * 5)
                else:
                    break
    raise RuntimeError(f"All Gemini fallback models failed. Last error: {last_err}")


# ================= STEP 1: DISCOVER, PRE-SCREEN & DOWNLOAD SOURCES =================
def get_candidate_sources(history: dict, limit: int = 20) -> list:
    """
    Samples 3 random channels per run (up to 60 videos each) with short delays
    to avoid tripping YouTube's datacenter rate-limits before downloading starts.
    """
    lines = [
        l.strip() for l in SOURCES_FILE.read_text(encoding="utf-8").splitlines()
        if l.strip() and not l.strip().startswith("#")
    ]
    random.shuffle(lines)
    chosen_lines = lines[:3]

    clips_log = history["clips"]
    rejected_uids = set(history.get("rejected", []))
    seen_uids = set()

    primary_buckets = []
    fallback_buckets = []

    for i, entry in enumerate(chosen_lines):
        if i > 0:
            time.sleep(random.uniform(2.0, 4.0))
        res = run_cmd([
            "yt-dlp",
            "--flat-playlist",
            "--playlist-end", "60",
            "--dump-single-json",
            "--no-warnings",
            entry,
        ], check=False)
        if res.returncode != 0 or not res.stdout.strip():
            print(f"[WARN] Skipping unreachable source: {entry}", flush=True)
            continue

        try:
            data = json.loads(res.stdout)
        except json.JSONDecodeError:
            continue

        raw_items = [c for c in (data.get("entries") or [data]) if c]
        entry_handle = ""
        if "/@" in entry:
            entry_handle = "@" + entry.split("/@", 1)[1].split("/", 1)[0].split("?", 1)[0]
        default_creator = (data.get("channel") or data.get("uploader") or "").strip()
        default_handle = (data.get("uploader_id") or entry_handle).strip()

        chan_primary = []
        chan_fallback = []

        for item in raw_items:
            url = item.get("webpage_url") or item.get("url") or entry
            extractor = (item.get("extractor_key") or item.get("ie_key") or "web").lower()
            raw_id = item.get("id") or hashlib.md5(url.encode()).hexdigest()[:12]

            if not url.startswith("http") and "youtube" in extractor:
                url = f"https://www.youtube.com/watch?v={raw_id}"

            uid = f"{extractor}_{raw_id}"
            if uid in seen_uids or uid in rejected_uids:
                continue

            duration = item.get("duration")
            if duration is not None:
                if duration > MAX_SOURCE_DURATION_SEC or duration < MIN_SOURCE_DURATION_SEC:
                    continue

            prev_clips = clips_log.get(uid, [])
            max_uses = 3 if (duration or 0) >= 180 else 1
            if len(prev_clips) >= max_uses:
                continue

            creator_name = (item.get("channel") or item.get("uploader") or default_creator).strip()
            creator_handle = (item.get("uploader_id") or default_handle).strip()
            if creator_handle and not creator_handle.startswith("@"):
                creator_handle = f"@{creator_handle}"
            if not creator_name:
                creator_name = creator_handle.lstrip("@") or "Original Creator"

            seen_uids.add(uid)
            views = item.get("view_count")
            cand = {
                "uid": uid,
                "raw_id": raw_id,
                "is_youtube": "youtube" in extractor or "youtu.be" in url or "youtube.com" in url,
                "url": url,
                "title": item.get("title") or "Public Rizz Moment",
                "creator_name": creator_name,
                "creator_handle": creator_handle,
                "duration": duration or 0,
                "views": views or 0,
                "used_ranges": prev_clips,
            }

            if views is None or views >= MIN_VIEW_COUNT:
                chan_primary.append(cand)
            else:
                chan_fallback.append(cand)

        if chan_primary:
            chan_primary.sort(key=lambda x: x["views"], reverse=True)
            head = chan_primary[:20]
            random.shuffle(head)
            primary_buckets.append(head + chan_primary[20:])

        if chan_fallback:
            chan_fallback.sort(key=lambda x: x["views"], reverse=True)
            fallback_buckets.append(chan_fallback)

    selected = []
    for buckets in (primary_buckets, fallback_buckets):
        if len(selected) >= limit:
            break
        idx = 0
        while buckets and len(selected) < limit:
            bucket = buckets[idx % len(buckets)]
            if bucket:
                selected.append(bucket.pop(0))
                idx += 1
            else:
                buckets.pop(idx % len(buckets))
        if buckets is primary_buckets and len(selected) >= 8:
            break

    if not selected:
        raise RuntimeError("No eligible unposted videos found in sampled sources.txt channels.")
    print(f"[Discovery] Collected {len(selected)} unposted candidates from {len(chosen_lines)} channel(s).", flush=True)
    return selected

def rank_candidates_by_title(client: genai.Client, candidates: list) -> list:
    """
    Pre-screens candidate titles in ONE fast Gemini call BEFORE downloading anything,
    pushing genuine street-interview/pickup-line/rizz titles to the front.
    """
    if len(candidates) <= 1:
        return candidates

    summary = [
        {
            "idx": i,
            "title": c["title"][:120],
            "views": c["views"],
            "duration_sec": c["duration"],
        }
        for i, c in enumerate(candidates)
    ]

    prompt = f"""
You select videos for a viral "Daily Dose of Rizz" Shorts/Reels channel (public rizz, street interviews, pickup lines, funny flirting, dating reactions).

Review this list of candidate video titles and rank the BEST ones first.
Avoid obvious non-rizz titles (random Omegle screaming/ranking compilations, podcasts, gaming, vlogs, pranks without flirting, tutorials).

Candidates:
{json.dumps(summary)}

Return ONLY valid JSON:
{{
  "good_indices": [3, 0, 7],
  "skip_indices": [1, 4]
}}
Include only valid `idx` integers from the list above, ordered best-to-worst in `good_indices`.
"""
    try:
        res = gemini_generate_json(client, prompt, temperature=0.2)
        valid_ids = set(range(len(candidates)))
        good = [i for i in res.get("good_indices", []) if isinstance(i, int) and i in valid_ids]
        skip = set(i for i in res.get("skip_indices", []) if isinstance(i, int) and i in valid_ids)
        remaining = [i for i in range(len(candidates)) if i not in good and i not in skip]
        ordered_indices = list(dict.fromkeys(good + remaining + [i for i in skip if i not in good]))
        print(
            f"[Title Screen] Prioritized {len(good)} strong titles, deprioritized {len(skip)} weak titles.",
            flush=True,
        )
        return [candidates[i] for i in ordered_indices]
    except Exception as e:
        print(f"[WARN] Title pre-screen skipped ({e}); using round-robin order.", flush=True)
        return candidates


def download_single_source(source: dict, cookies_arg: list, out_path: Path) -> str:
    """
    Returns 'ok', 'bot_blocked', or 'failed'.
    Lets yt-dlp choose its default client with cookies (avoiding forced-client 403s),
    includes a no-PO-token fallback to bypass bgutil+cookie 403 bugs, and routes
    through Cloudflare WARP when active.
    """
    import socket

    fmt = "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"

    warp_live = False
    try:
        with socket.create_connection(("127.0.0.1", 1080), timeout=2):
            warp_live = True
    except OSError:
        warp_live = False

    print(
        f"[Network] Cloudflare WARP proxy: {'ACTIVE (socks5h://127.0.0.1:1080)' if warp_live else 'NOT DETECTED (direct IP)'}",
        flush=True,
    )

    warp_arg = ["--proxy", "socks5h://127.0.0.1:1080"] if warp_live else []
    strategies = []

    if warp_live and cookies_arg:
        strategies.append((
            "warp+cookies_default",
            [*warp_arg, *cookies_arg, "--sleep-requests", "2"],
        ))
        strategies.append((
            "warp+cookies_nopot",
            [*warp_arg, *cookies_arg, "--sleep-requests", "2",
             "--extractor-args", "youtube:fetch_pot=never"],
        ))
    if warp_live:
        strategies.append((
            "warp+pot_guest",
            [*warp_arg, "--sleep-requests", "2"],
        ))
    if cookies_arg:
        strategies.append((
            "direct+cookies_default",
            [*cookies_arg, "--force-ipv4", "--sleep-requests", "2"],
        ))
        strategies.append((
            "direct+cookies_nopot",
            [*cookies_arg, "--force-ipv4", "--sleep-requests", "2",
             "--extractor-args", "youtube:fetch_pot=never"],
        ))
    strategies.append((
        "direct+pot_guest",
        ["--force-ipv4", "--sleep-requests", "2"],
    ))

    print(
        f"[Pipeline] Trying source: {source['title']} "
        f"({source['views']:,} views) | {source['url']}",
        flush=True,
    )
    block_markers = (
        "confirm you’re not a bot",
        "confirm you're not a bot",
        "This content isn’t available",
        "This content isn't available",
    )
    bot_hits = 0
    for label, extra_args in strategies:
        if out_path.exists():
            out_path.unlink()
        res = run_cmd([
            "yt-dlp", *extra_args,
            "-f", fmt,
            "--merge-output-format", "mp4",
            "-o", str(out_path),
            source["url"],
        ], check=False)
        if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 100_000:
            print(f"[Pipeline] Downloaded cleanly via {label}", flush=True)
            if "cookies" in label:
                (WORK_DIR / "cookies_ok.flag").write_text("ok", encoding="utf-8")
            return "ok"
        stderr_tail = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else str(res.returncode)
        print(f"[WARN] {label} failed for {source['raw_id']}: {stderr_tail}", flush=True)
        if any(m in res.stderr for m in block_markers):
            bot_hits += 1

    return "bot_blocked" if bot_hits == len(strategies) else "failed"

def fetch_transcript_text(source: dict, video_path: Path) -> str:
    """Fetches timestamped transcript via YouTubeTranscriptApi, falling back to Whisper base."""
    if source["is_youtube"]:
        try:
            ytt_api = YouTubeTranscriptApi()
            fetched = ytt_api.fetch(source["raw_id"], languages=["en", "en-US", "en-GB", "hi"])
            lines = [f"[{s.start:.1f}s] {s.text}" for s in fetched]
            if lines:
                return "\n".join(lines)
        except Exception:
            print("[INFO] YouTube transcript API skipped on cloud IP; transcribing locally with Whisper base...", flush=True)

    whisper_out = WORK_DIR / "whisper_src"
    if whisper_out.exists():
        shutil.rmtree(whisper_out)
    whisper_out.mkdir(parents=True)

    run_cmd([
        "whisper", str(video_path),
        "--model", "base",
        "--language", "en",
        "--output_format", "json",
        "--output_dir", str(whisper_out),
    ])
    json_files = list(whisper_out.glob("*.json"))
    if not json_files:
        return ""
    data = json.loads(json_files[0].read_text(encoding="utf-8"))
    return "\n".join(
        f"[{seg['start']:.1f}s] {seg['text'].strip()}"
        for seg in data.get("segments", [])
    )


# ================= STEP 2: GEMINI VIRAL DIRECTOR + SMART SCORING =================
def analyze_viral_moment(
    client: genai.Client,
    video_title: str,
    transcript: str,
    video_duration: float,
    used_ranges: list,
    recent_memes: list,
    recent_audio: list,
) -> dict:
    """
    Scores how well the clip fits public rizz / street interview / flirting content (1-10).
    Returns timestamps, meme cutaway, audio drop, hook, and metadata for anything >= 4/10.
    """
    available_memes = sorted(p.name for p in MEMES_DIR.glob("*.mp4")) if MEMES_DIR.exists() else []
    available_audio = sorted(
        p.name for p in AUDIO_DIR.iterdir()
        if p.suffix.lower() in (".mp3", ".wav", ".m4a")
    ) if AUDIO_DIR.exists() else []

    # Enforce true rotation: hide recently used assets from Gemini until the others get a turn
    meme_cooldown = max(1, min(len(available_memes) - 1, 3))
    audio_cooldown = max(1, min(len(available_audio) - 1, 3))
    eligible_memes = [m for m in available_memes if m not in recent_memes[-meme_cooldown:]] or available_memes
    eligible_audio = [a for a in available_audio if a not in recent_audio[-audio_cooldown:]] or available_audio

    prompt = f"""
You are a viral YouTube Shorts & Instagram Reels director for the channel "Daily Dose of Rizz".
Our niche: public rizz, street interviews, smooth or funny pickup lines, public flirting, awkward dating rejections, or viral guy/girl reactions.

Video Title: {video_title}
Total Duration: {video_duration:.1f}s
Previously clipped ranges to AVOID: {json.dumps(used_ranges)}

Available local meme cutaways: {json.dumps(eligible_memes)}
Recently used memes (AVOID repeating these if others fit): {json.dumps(recent_memes[-3:])}

Available local audio/music drops: {json.dumps(eligible_audio)}
Recently used audio (AVOID repeating unless "love_me" is clearly the best fit for a smooth rizz moment): {json.dumps(recent_audio[-2:])}

STEP 1 — SCORE RELEVANCE (`rizz_score` from 1 to 10):
Note that transcripts come from outdoor/public audio and may have minor speech-to-text errors—judge the real interaction intent, not perfect grammar.
- 8–10: Clear pickup line, smooth public flirting, funny street-interview dating moment, or viral rejection.
- 6–7: Solid casual flirting, funny guy/girl banter, or entertaining dating/social interaction.
- 4–5: Borderline social comedy or playful banter with mild flirting/reaction value.
- 1–3: Completely off-topic (gaming, music video, tutorial, news, random podcast monologue, pure yelling/nonsense with zero flirting or dating context).

Set `"is_valid_rizz": true` if `rizz_score >= 6`, else `false`.
If `rizz_score >= 4`, STILL fill in the best clip timestamps, hook, meme, audio, title, and caption so it can serve as a backup if needed.

Return ONLY valid JSON matching this exact schema:
{{
  "rizz_score": 8,
  "is_valid_rizz": true,
  "reject_reason": "",
  "start_sec": 10.0,
  "end_sec": 35.0,
  "punchline_offset_sec": 15.0,
  "vibe": "smooth_rizz",
  "meme_file": "shrek_smirk_smooth_rizz.mp4",
  "audio_file": "love_me_smooth_rizz.mp3",
  "hook_text": "BRO HAD UNSPOKEN RIZZ 💀",
  "hook_color": "yellow",
  "title": "Bro Really Used This Line in Public 😳 #rizz #shorts",
  "caption": "W Rizz or L Rizz? Drop your rating below 👇🔥\\n\\n#rizz #publicrizz #publicinterview #streetinterview #rizzmemes #wrizz #shorts #reels",
  "tags": ["rizz", "publicrizz", "publicinterview", "streetinterview", "rizzmemes", "wrizz", "pickuplines", "shorts", "viral"]
}}

Rules:
- Pick the SINGLE funniest or smoothest 15–42 second segment (if video <= 42s, tighten around the best part).
- `punchline_offset_sec` = seconds AFTER `start_sec` where the smooth rizz line or punchline hits (triggers meme cutaway + audio drop + zoom-in).
- `vibe` must be one of: "smooth_rizz", "awkward_fail", "shocking_twist".
- Pick `meme_file` ONLY from Available local meme cutaways (or "" if empty).
- Pick `audio_file` ONLY from Available local audio/music drops (or "" if empty), matching the clip's vibe best.
- `hook_text` must be 3–6 words, ALL CAPS, catchy, no quotes.
- `hook_color` must be one of: "yellow", "white", "cyan".
- `title` must be under 90 characters and include #rizz #shorts.

TRANSCRIPT:
{transcript[:18000]}
"""

    plan = gemini_generate_json(client, prompt, temperature=0.5)
    score = int(plan.get("rizz_score", 0) or 0)
    plan["rizz_score"] = score
    plan["is_valid_rizz"] = bool(plan.get("is_valid_rizz", False) or score >= PASS_RIZZ_SCORE)

    if score < MIN_BACKUP_SCORE:
        return {
            "rizz_score": score,
            "is_valid_rizz": False,
            "reject_reason": plan.get("reject_reason") or f"Low rizz relevance score ({score}/10)",
        }

    # Clamp timestamps safely + 1.5s trailing buffer so punchlines finish cleanly
    start = max(0.0, float(plan.get("start_sec", 0.0)))
    end = min(video_duration, float(plan.get("end_sec", min(video_duration, start + 32.0))) + 1.5)
    if end - start < 7.0:
        start = 0.0
        end = min(video_duration, 35.0)
    if end - start > 48.0:
        end = start + 48.0

    clip_len = end - start
    punch = float(plan.get("punchline_offset_sec", clip_len * 0.6))
    punch = max(2.5, min(clip_len - 2.5, punch))

    if eligible_memes and plan.get("meme_file") not in eligible_memes:
        plan["meme_file"] = random.choice(eligible_memes)
    if eligible_audio and plan.get("audio_file") not in eligible_audio:
        plan["audio_file"] = random.choice(eligible_audio)

    plan["start_sec"] = round(start, 2)
    plan["end_sec"] = round(end, 2)
    plan["punchline_offset_sec"] = round(punch, 2)
    return plan

# ================= STEP 3: AI WATERMARK DETECTION & BLURRING =================
def detect_and_blur_watermarks(client: genai.Client, vertical_clip: Path) -> Path:
    """
    Samples 2 frames from the 1080x1920 clip, asks Gemini Vision for third-party watermarks,
    channel logos, or @handles, and cleanly blurs them with FFmpeg boxblur overlays.
    """
    dur = get_duration(vertical_clip)
    sample_times = [max(0.5, dur * 0.25), max(1.0, dur * 0.75)]
    parts = []

    for idx, ts in enumerate(sample_times):
        frame_path = WORK_DIR / f"wm_sample_{idx}.jpg"
        run_cmd([
            "ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(vertical_clip),
            "-frames:v", "1", "-q:v", "3", str(frame_path),
        ], check=False)
        if frame_path.exists():
            parts.append(types.Part.from_bytes(
                data=frame_path.read_bytes(),
                mime_type="image/jpeg",
            ))

    if not parts:
        return vertical_clip

    vision_prompt = """
Inspect these frames from a 1080x1920 vertical video.
Identify ONLY third-party watermarks, creator @usernames, TikTok/Instagram/YouTube channel logos, or corner channel badges overlaid on the video.
Do NOT flag people's faces, real-world signs in the background, or regular spoken captions in the middle of the screen.

Return ONLY valid JSON:
{
  "watermarks": [
    {"label": "tiktok_logo", "box_2d": [ymin, xmin, ymax, xmax]}
  ]
}
Where ymin, xmin, ymax, xmax are integers on a 0 to 1000 normalized scale.
Return {"watermarks": []} if no watermarks or creator handles are visible.
"""

    boxes_px = []
    try:
        wm_data = gemini_generate_json(client, [*parts, vision_prompt], temperature=0.1)
        for item in wm_data.get("watermarks", [])[:5]:
            b = item.get("box_2d", [])
            if len(b) != 4:
                continue
            ymin, xmin, ymax, xmax = [int(v) for v in b]
            pad = 12
            x1 = max(0, int(xmin * 1080 / 1000) - pad)
            y1 = max(0, int(ymin * 1920 / 1000) - pad)
            x2 = min(1080, int(xmax * 1080 / 1000) + pad)
            y2 = min(1920, int(ymax * 1920 / 1000) + pad)

            w = ((x2 - x1) // 2) * 2
            h = ((y2 - y1) // 2) * 2
            if w >= 24 and h >= 24 and (w * h) < (1080 * 1920 * 0.18):
                boxes_px.append((x1, y1, w, h))
    except Exception as e:
        print(f"[WARN] Watermark vision check skipped ({e}).", flush=True)
        return vertical_clip

    if not boxes_px:
        print("[Watermark] No third-party watermarks detected.", flush=True)
        return vertical_clip

    print(f"[Watermark] Blurring {len(boxes_px)} detected watermark region(s): {boxes_px}", flush=True)
    cleaned_clip = WORK_DIR / "step1b_cleaned.mp4"

    n = len(boxes_px)
    split_labels = "".join(f"[c{i}]" for i in range(n))
    filters = [f"[0:v]split={n + 1}[base]{split_labels}"]
    prev = "[base]"

    for i, (x, y, w, h) in enumerate(boxes_px):
        lr = max(2, min(18, min(w, h) // 4))
        cr = max(1, min(9, min(w, h) // 8))
        filters.append(f"[c{i}]crop={w}:{h}:{x}:{y},boxblur={lr}:2:{cr}:2[b{i}]")
        out_lbl = f"[v{i}]" if i < n - 1 else "[vout]"
        filters.append(f"{prev}[b{i}]overlay={x}:{y}{out_lbl}")
        prev = out_lbl

    run_cmd([
        "ffmpeg", "-y", "-i", str(vertical_clip),
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        str(cleaned_clip),
    ])
    return cleaned_clip

# ================= STEP 4: WORD-BY-WORD VIRAL CAPTIONS & PRECISION TIMING =================
def extract_word_timeline(video_path: Path) -> list:
    """Runs Whisper base once with word timestamps and returns word dicts with start/end times."""
    cap_dir = WORK_DIR / "word_caps"
    if cap_dir.exists():
        shutil.rmtree(cap_dir)
    cap_dir.mkdir(parents=True)

    run_cmd([
        "whisper", str(video_path),
        "--model", "base",
        "--language", "en",
        "--word_timestamps", "True",
        "--output_format", "json",
        "--output_dir", str(cap_dir),
    ])

    json_files = list(cap_dir.glob("*.json"))
    if not json_files:
        return []

    data = json.loads(json_files[0].read_text(encoding="utf-8"))
    words = []
    for seg in data.get("segments", []):
        for w in seg.get("words", []):
            raw_txt = w.get("word", "").strip()
            if raw_txt:
                words.append({
                    "raw": raw_txt,
                    "text": raw_txt.upper().replace("{", "").replace("}", "").replace("\\", ""),
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                })
    return words


def write_ass_captions(
    words: list,
    ass_path: Path,
    font_name: str = CAPTION_FONT_NAME,
    font_size: int = CAPTION_FONT_SIZE,
    highlight_color: str = "red",
    words_per_chunk: int = CAPTION_WORDS_PER_CHUNK,
    time_offset: float = 0.0,
) -> bool:
    """Writes an active-highlighted ASS file for a slice of words, shifted by -time_offset."""
    shifted = []
    for w in words:
        st = max(0.0, w["start"] - time_offset)
        en = max(st + 0.12, w["end"] - time_offset)
        shifted.append({"text": w["text"], "start": st, "end": en})

    if not shifted:
        return False

    active_hex = "&H002424FF&" if highlight_color == "red" else "&H0000FFFF&"
    white_hex = "&H00FFFFFF&"

    ass_header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Viral,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,1,0,1,9,4,2,60,60,{CAPTION_MARGIN_V},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for i in range(0, len(shifted), words_per_chunk):
        chunk = shifted[i:i + words_per_chunk]
        for active_idx, cur_word in enumerate(chunk):
            st = cur_word["start"]
            en = chunk[active_idx + 1]["start"] if active_idx + 1 < len(chunk) else cur_word["end"]
            if en <= st:
                en = st + 0.15

            rendered = []
            for j, w in enumerate(chunk):
                if j == active_idx:
                    rendered.append(
                        f"{{\\c{active_hex}\\fscx108\\fscy108}}{w['text']}{{\\c{white_hex}\\fscx100\\fscy100}}"
                    )
                else:
                    rendered.append(w["text"])

            events.append(
                f"Dialogue: 0,{fmt_ass_time(st)},{fmt_ass_time(en)},Viral,,0,0,0,,{' '.join(rendered)}"
            )

    ass_path.write_text(ass_header + "\n".join(events) + "\n", encoding="utf-8")
    return True


def build_utterances(words: list) -> list:
    """Groups Whisper words into complete spoken sentences/clauses so edits never cut mid-sentence."""
    utterances = []
    cur = []
    for i, w in enumerate(words):
        cur.append(w)
        ends_sentence = w["raw"][-1:] in ".!?"
        next_gap = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else 99.0
        if ends_sentence or next_gap >= 0.35 or len(cur) >= 14:
            utterances.append({
                "id": len(utterances),
                "start": cur[0]["start"],
                "end": cur[-1]["end"],
                "next_start": words[i + 1]["start"] if i + 1 < len(words) else None,
                "text": " ".join(x["raw"] for x in cur),
            })
            cur = []
    if cur:
        utterances.append({
            "id": len(utterances),
            "start": cur[0]["start"],
            "end": cur[-1]["end"],
            "next_start": None,
            "text": " ".join(x["raw"] for x in cur),
        })
    return utterances


def find_post_jumpcut_punchline(
    client: genai.Client,
    words: list,
    edited_dur: float,
    fallback_sec: float,
    hook_text: str,
) -> float:
    """
    Locks the flash + meme cutaway + audio drop to the exact end of the spoken
    rizz/flirt punchline sentence, guaranteeing it never interrupts mid-sentence
    or triggers during early setup/small talk.
    """
    utterances = build_utterances(words)
    if not utterances:
        return round(max(2.0, min(edited_dur - 0.2, fallback_sec)), 2)

    timeline = "\n".join(
        f"[{u['id']}] ({u['start']:.2f}s - {u['end']:.2f}s): {u['text']}"
        for u in utterances
    )

    prompt = f"""
You are a precision Shorts editor choosing the EXACT moment to trigger the beat drop (white flash + reaction meme cutaway + "Love Me" music drop) in a public rizz / flirting clip.

Hook Banner: {hook_text}
Total Edited Clip Duration: {edited_dur:.2f}s

Complete spoken lines AFTER jump cuts:
{timeline}

STRICT TIMING RULES:
1. Read EVERY line from start to finish before picking.
2. NEVER trigger the edit during greetings, opening setup, or mundane logistics ("here you go", "put that in your phone", "what's your name", "can I ask you something").
3. Find the SPECIFIC moment the smooth pickup line, clever move (like knowing her name), bold flirt, or getting her number / "love you too" reaction LANDS.
4. Pick `after_utterance_id` = the line ID where that rizz punchline (or her immediate impressed reaction like "that was slick" / "okay") FINISHES speaking.
5. Prefer a punchline occurring AFTER at least 20% of the clip so the viewer understands the setup first.

Return ONLY valid JSON:
{{
  "after_utterance_id": 8,
  "spoken_punchline": "the exact rizz line that just finished",
  "reason": "why the beat drop hits best right after this line"
}}
"""
    try:
        res = gemini_generate_json(client, prompt, temperature=0.1)
        uid = int(res.get("after_utterance_id", -1))
        if 0 <= uid < len(utterances):
            utt = utterances[uid]
            utt_end = float(utt["end"])
            next_start = utt["next_start"]

            # Land cleanly in the natural pause right after the line finishes (never cutting next word)
            if next_start is not None and next_start > utt_end:
                pad = min(0.22, (next_start - utt_end) * 0.65)
            else:
                pad = 0.20

            punch_sec = max(2.0, min(edited_dur, utt_end + pad))
            print(
                f"[Timing] Locked edit to {punch_sec:.2f}s "
                f"(after line [{uid}] '{utt['text']}' @ {utt_end:.2f}s | "
                f"reason: {res.get('reason', '')})",
                flush=True,
            )
            return round(punch_sec, 2)
    except Exception as e:
        print(f"[WARN] Post-jumpcut punchline timing skipped ({e}); using fallback.", flush=True)

    return round(max(2.0, min(edited_dur - 0.2, fallback_sec)), 2)


def ass_filter_str(ass_path: Path) -> str:
    if FONTS_DIR.exists():
        return f"ass={ass_path.as_posix()}:fontsdir={FONTS_DIR.as_posix()}"
    return f"ass={ass_path.as_posix()}"

# ================= STEP 5: HYBRID VIRAL EDITING PIPELINE =================
def get_video_dimensions(video_path: Path) -> tuple:
    res = run_cmd([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0:s=x",
        str(video_path),
    ])
    w_str, h_str = res.stdout.strip().splitlines()[0].split("x")
    return int(w_str), int(h_str)


def detect_dual_window_layout(client: genai.Client, trimmed_raw: Path, width: int, height: int):
    """
    Checks ONLY landscape videos for side-by-side two-window video call layouts
    (Omegle, OmeTV, Monkey, dual webcam split-screen). Returns tight pixel crop
    boxes for left & right windows (excluding white browser/chat bars), or None
    for normal street interviews / single-camera clips.
    """
    if width <= height:
        return None

    dur = get_duration(trimmed_raw)
    sample_times = [max(0.3, dur * p) for p in (0.15, 0.50, 0.82)]
    parts = []

    for idx, ts in enumerate(sample_times):
        frame_path = WORK_DIR / f"layout_sample_{idx}.jpg"
        run_cmd([
            "ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(trimmed_raw),
            "-frames:v", "1", "-q:v", "3", str(frame_path),
        ], check=False)
        if frame_path.exists():
            parts.append(types.Part.from_bytes(
                data=frame_path.read_bytes(),
                mime_type="image/jpeg",
            ))

    if not parts:
        return None

    prompt = """
Inspect these frames from a horizontal video.
Determine if this source video uses a SIDE-BY-SIDE TWO-WINDOW video call or split-screen layout (such as Omegle, OmeTV, Monkey, FaceTime, or two separate webcam boxes placed left and right).
Do NOT flag normal single-camera street interviews, podcasts with one camera, or two people standing next to each other in the same room.

If YES (at least one frame clearly shows two side-by-side video windows):
Return tight bounding boxes for ONLY the actual video feed of the LEFT window and the RIGHT window—EXCLUDE any white browser bars, Omegle logos, chat boxes, or black borders at the top/bottom.

Return ONLY valid JSON:
{
  "is_dual_window": true,
  "left_box": [ymin, xmin, ymax, xmax],
  "right_box": [ymin, xmin, ymax, xmax]
}
Coordinates must be integers on a 0 to 1000 normalized scale.
If this is NOT a side-by-side two-window video call, return {"is_dual_window": false}.
"""
    try:
        data = gemini_generate_json(client, [*parts, prompt], temperature=0.1)
        if not data.get("is_dual_window"):
            return None

        lb = data.get("left_box", [])
        rb = data.get("right_box", [])
        if len(lb) != 4 or len(rb) != 4:
            return None

        ly1, lx1, ly2, lx2 = [int(v) for v in lb]
        ry1, rx1, ry2, rx2 = [int(v) for v in rb]

        # Sanity-check left/right window geometry (non-overlapping, meaningful size)
        if (lx2 - lx1) < 250 or (rx2 - rx1) < 250 or (ly2 - ly1) < 350 or (ry2 - ry1) < 350:
            return None
        if lx1 >= rx1 or lx2 > rx1 + 60:
            return None

        def to_px_box(y1, x1, y2, x2):
            px = max(0, (int(x1 * width / 1000) // 2) * 2)
            py = max(0, (int(y1 * height / 1000) // 2) * 2)
            pw = max(64, ((int(x2 * width / 1000) - px) // 2) * 2)
            ph = max(64, ((int(y2 * height / 1000) - py) // 2) * 2)
            pw = min(pw, ((width - px) // 2) * 2)
            ph = min(ph, ((height - py) // 2) * 2)
            return (px, py, pw, ph)

        layout = {
            "left_px": to_px_box(ly1, lx1, ly2, lx2),
            "right_px": to_px_box(ry1, rx1, ry2, rx2),
            "seam_norm_x": (lx2 + rx1) / 2000.0,
            "band_norm_y": (max(ly1, ry1) / 1000.0, min(ly2, ry2) / 1000.0),
        }
        print(
            f"[Layout] Detected side-by-side dual-window source! "
            f"Left={layout['left_px']}, Right={layout['right_px']}",
            flush=True,
        )
        return layout
    except Exception as e:
        print(f"[WARN] Dual-window layout check skipped ({e}).", flush=True)
        return None


def detect_split_segments(trimmed_raw: Path, layout: dict, duration: float) -> list:
    """
    Distinguishes side-by-side split shots ('split') from brief full-screen single-person
    zooms ('single') inside dual-window videos so single faces are never sliced in half.
    """
    import numpy as np

    probe_w, probe_h, probe_fps = 160, 90, 4
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(trimmed_raw),
        "-vf", f"fps={probe_fps},scale={probe_w}:{probe_h},format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    frame_bytes = probe_w * probe_h
    n_frames = len(res.stdout) // frame_bytes
    if n_frames < 4:
        return [("split", 0.0, duration)]

    frames = np.frombuffer(res.stdout[:n_frames * frame_bytes], dtype=np.uint8)
    frames = frames.reshape((n_frames, probe_h, probe_w)).astype(np.float32)

    seam_x = int(round(layout["seam_norm_x"] * probe_w))
    y1 = max(2, int(round(layout["band_norm_y"][0] * probe_h)))
    y2 = min(probe_h - 2, int(round(layout["band_norm_y"][1] * probe_h)))
    if y2 - y1 < 10:
        y1, y2 = 10, probe_h - 10

    x_lo = max(2, seam_x - 4)
    x_hi = min(probe_w - 3, seam_x + 5)

    flags = []
    for f in frames:
        band = f[y1:y2, :]
        col_diffs = np.mean(np.abs(np.diff(band, axis=1)), axis=0)
        seam_val = float(np.max(col_diffs[x_lo:x_hi]))
        bg_med = float(np.median(col_diffs[8:probe_w - 9])) + 1.0
        flags.append(seam_val >= 14.0 and (seam_val / bg_med) >= 2.2)

    # 3-frame majority smoothing to eliminate single-frame flicker
    smoothed = flags[:]
    for i in range(1, len(flags) - 1):
        smoothed[i] = (int(flags[i - 1]) + int(flags[i]) + int(flags[i + 1])) >= 2

    split_ratio = sum(smoothed) / len(smoothed)
    if split_ratio < 0.20:
        return [("single", 0.0, duration)]
    if split_ratio > 0.92:
        return [("split", 0.0, duration)]

    # Build contiguous segments
    segs = []
    cur_mode = "split" if smoothed[0] else "single"
    seg_start = 0.0
    for i in range(1, len(smoothed)):
        mode = "split" if smoothed[i] else "single"
        if mode != cur_mode:
            t = i / probe_fps
            segs.append([cur_mode, seg_start, t])
            cur_mode = mode
            seg_start = t
    segs.append([cur_mode, seg_start, duration])

    # Absorb micro-segments (< 0.5s) into neighbors
    merged = []
    for seg in segs:
        if merged and (seg[2] - seg[1]) < 0.5:
            merged[-1][2] = seg[2]
        elif merged and merged[-1][0] == seg[0]:
            merged[-1][2] = seg[2]
        else:
            merged.append(seg)

    return [(m, round(s, 2), round(e, 2)) for m, s, e in merged if (e - s) >= 0.15]


def build_vertical_base(client: genai.Client, raw_video: Path, start_sec: float, end_sec: float) -> Path:
    """
    Trims raw_video and converts it to 1080x1920 vertical.
    - Normal street interviews & vertical Shorts: standard 3% edge-overscan crop.
    - Dual-window Omegle/OmeTV clips: auto-stacks left webcam on top (1080x960)
      and right webcam on bottom (1080x960), while keeping full-screen zooms intact.
    """
    span = max(1.0, end_sec - start_sec)
    trimmed_raw = WORK_DIR / "step0_trimmed_raw.mp4"
    trim_cmd = [
        "ffmpeg", "-y",
        "-ss", sec_to_hhmmss(start_sec),
        "-i", str(raw_video),
        "-t", f"{span:.2f}",
    ]
    if not has_audio_stream(raw_video):
        trim_cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100", "-shortest"]
    trim_cmd += [
        "-vf", "fps=30,setsar=1",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "44100", "-ac", "2",
        str(trimmed_raw),
    ]
    run_cmd(trim_cmd)

    vertical_clip = WORK_DIR / "step1_vertical.mp4"
    width, height = get_video_dimensions(trimmed_raw)
    layout = detect_dual_window_layout(client, trimmed_raw, width, height)

    if not layout:
        run_cmd([
            "ffmpeg", "-y", "-i", str(trimmed_raw),
            "-vf", "scale=1114:1980:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(vertical_clip),
        ])
        return vertical_clip

    dur = get_duration(trimmed_raw)
    segments = detect_split_segments(trimmed_raw, layout, dur)
    print(f"[Layout] Rendering {len(segments)} adaptive segment(s): {segments}", flush=True)

    lx, ly, lw, lh = layout["left_px"]
    rx, ry, rw, rh = layout["right_px"]
    stack_filter = (
        f"[0:v]split=2[vL][vR];"
        f"[vL]crop={lw}:{lh}:{lx}:{ly},scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960,setsar=1[top];"
        f"[vR]crop={rw}:{rh}:{rx}:{ry},scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960,setsar=1[bot];"
        f"[top][bot]vstack=inputs=2,fps=30,setsar=1[vout]"
    )

    if len(segments) == 1 and segments[0][0] == "split":
        run_cmd([
            "ffmpeg", "-y", "-i", str(trimmed_raw),
            "-filter_complex", stack_filter,
            "-map", "[vout]", "-map", "0:a",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(vertical_clip),
        ])
        return vertical_clip

    seg_files = []
    for idx, (mode, s_t, e_t) in enumerate(segments):
        seg_out = WORK_DIR / f"layout_seg_{idx}.mp4"
        seg_dur = max(0.15, e_t - s_t)
        if mode == "split":
            run_cmd([
                "ffmpeg", "-y", "-ss", f"{s_t:.2f}", "-i", str(trimmed_raw), "-t", f"{seg_dur:.2f}",
                "-filter_complex", stack_filter,
                "-map", "[vout]", "-map", "0:a",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "2",
                str(seg_out),
            ])
        else:
            run_cmd([
                "ffmpeg", "-y", "-ss", f"{s_t:.2f}", "-i", str(trimmed_raw), "-t", f"{seg_dur:.2f}",
                "-vf", "scale=1114:1980:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "2",
                str(seg_out),
            ])
        seg_files.append(seg_out)

    seg_concat = WORK_DIR / "layout_concat.txt"
    seg_concat.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in seg_files) + "\n",
        encoding="utf-8",
    )
    run_cmd([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(seg_concat),
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "44100", "-ac", "2",
        str(vertical_clip),
    ])
    return vertical_clip


def build_edited_short(client: genai.Client, raw_video: Path, plan: dict) -> Path:
    start_sec = plan["start_sec"]
    end_sec = plan["end_sec"]
    raw_span = end_sec - start_sec

    # 5A. Trim + smart 1080x1920 conversion (auto top/bottom stack ONLY for dual-window videos)
    vertical_clip = build_vertical_base(client, raw_video, start_sec, end_sec)

    # 5B. AI watermark detection & blur
    cleaned_clip = detect_and_blur_watermarks(client, vertical_clip)

    # 5C. 6missedcalls/video-editing-skill for jump cuts + 3-second top hook banner
    skill_out = WORK_DIR / "step2_skill_edited.mp4"
    hook_text = (
        plan.get("hook_text", "W RIZZ OR L RIZZ?")
        .replace('"', "")
        .replace("'", "")
        .replace(":", " ")
    )
    hook_color = plan.get("hook_color", "yellow")
    if hook_color not in ("yellow", "white", "cyan"):
        hook_color = "yellow"

    edit_cmd = [
        "bash", str(EDITOR_SCRIPT), str(cleaned_clip),
        "--jumpcut",
        "--jumpcut-threshold", "-28",
        "--jumpcut-duration", "0.45",
        "--overlay-text", hook_text,
        "--overlay-start", "00:00:00",
        "--overlay-end", "00:00:03",
        "--overlay-position", "top",
        "--overlay-fontsize", "56",
        "--overlay-color", hook_color,
        "--output", str(skill_out),
    ]
    res = run_cmd(edit_cmd, check=False)
    if res.returncode != 0 or not skill_out.exists():
        print(f"[WARN] edit.sh exited with {res.returncode}: {res.stderr[-500:]}\nContinuing with cleaned clip.", flush=True)
        shutil.copy(cleaned_clip, skill_out)

    # 5D. Extract exact post-jumpcut word timeline & lock punchline to finished rizz sentence
    word_timeline = extract_word_timeline(skill_out)
    edited_dur = get_duration(skill_out)
    ratio = edited_dur / max(raw_span, 1.0)
    fallback_punch = max(2.0, min(edited_dur - 0.5, plan["punchline_offset_sec"] * ratio))
    punch_sec = find_post_jumpcut_punchline(
        client,
        word_timeline,
        edited_dur,
        fallback_punch,
        plan.get("hook_text", ""),
    )

    highlight = "red" if plan.get("vibe") == "smooth_rizz" else "yellow"

    # 5E. Splice Meme Cutaway + White Flash + 1.15x Zoom, burning captions AFTER zoom
    current_video = skill_out
    meme_name = plan.get("meme_file", "")
    meme_path = MEMES_DIR / meme_name if meme_name else None

    if meme_path and meme_path.exists():
        part1 = WORK_DIR / "part1.mp4"
        meme_norm = WORK_DIR / "meme_norm.mp4"
        part2 = WORK_DIR / "part2_zoom.mp4"
        spliced = WORK_DIR / "step3_spliced.mp4"

        part1_words = [w for w in word_timeline if w["start"] < punch_sec]
        part2_words = [w for w in word_timeline if w["start"] >= punch_sec]

        p1_ass = WORK_DIR / "caps_part1.ass"
        p1_has_caps = write_ass_captions(part1_words, p1_ass, highlight_color=highlight, time_offset=0.0)
        p1_vf_parts = []
        if p1_has_caps:
            p1_vf_parts.append(ass_filter_str(p1_ass))
        p1_vf_parts.append(f"fade=t=out:st={max(0.0, punch_sec - 0.12):.2f}:d=0.12:color=white,fps=30,setsar=1")

        run_cmd([
            "ffmpeg", "-y", "-i", str(current_video),
            "-t", f"{punch_sec:.2f}",
            "-vf", ",".join(p1_vf_parts),
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2",
            str(part1),
        ])

        meme_cmd = ["ffmpeg", "-y", "-i", str(meme_path)]
        if not has_audio_stream(meme_path):
            meme_cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100", "-shortest"]
        meme_cmd += [
            "-t", "1.8",
            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2",
            str(meme_norm),
        ]
        run_cmd(meme_cmd)

        concat_entries = [f"file '{part1.resolve()}'", f"file '{meme_norm.resolve()}'"]

        # Seek BEFORE -i so timestamps start at 0.0s and part2 captions render cleanly after the meme
        if edited_dur - punch_sec >= 0.6:
            p2_ass = WORK_DIR / "caps_part2.ass"
            p2_has_caps = write_ass_captions(
                part2_words, p2_ass, highlight_color=highlight, time_offset=punch_sec
            )
            p2_vf_parts = ["scale=1242:2208,crop=1080:1920"]
            if p2_has_caps:
                p2_vf_parts.append(ass_filter_str(p2_ass))
            p2_vf_parts.append("fade=t=in:st=0:d=0.12:color=white,fps=30,setsar=1")

            run_cmd([
                "ffmpeg", "-y", "-ss", f"{punch_sec:.2f}", "-i", str(current_video),
                "-vf", ",".join(p2_vf_parts),
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "2",
                str(part2),
            ])
            concat_entries.append(f"file '{part2.resolve()}'")

        concat_list = WORK_DIR / "concat.txt"
        concat_list.write_text("\n".join(concat_entries) + "\n", encoding="utf-8")
        run_cmd([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2",
            str(spliced),
        ])
        current_video = spliced
    else:
        full_ass = WORK_DIR / "viral_captions.ass"
        if write_ass_captions(word_timeline, full_ass, highlight_color=highlight, time_offset=0.0):
            captioned_out = WORK_DIR / "step2b_captioned.mp4"
            run_cmd([
                "ffmpeg", "-y", "-i", str(current_video),
                "-vf", ass_filter_str(full_ass),
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                str(captioned_out),
            ])
            current_video = captioned_out

    # 5F. Mix Dynamic Audio Drop + Bottom-Center Watermark (Instagram Reels-safe bitrate & locked A/V length)
    final_output = WORK_DIR / "final_short.mp4"
    final_dur = min(get_duration(current_video), MAX_SHORT_SECONDS)
    delay_ms = int(punch_sec * 1000)

    audio_name = plan.get("audio_file", "")
    audio_path = AUDIO_DIR / audio_name if audio_name else None

    inputs = ["-i", str(current_video)]
    filter_parts = []
    v_label = "[0:v]"
    next_idx = 1

    if WATERMARK_IMG.exists():
        inputs += ["-i", str(WATERMARK_IMG)]
        wm_idx = next_idx
        next_idx += 1
        filter_parts.append(f"[{wm_idx}:v]scale=450:-1,format=rgba,colorchannelmixer=aa=0.95[wm]")
        filter_parts.append(f"{v_label}[wm]overlay=(W-w)/2:H-h-340:eof_action=repeat[vout]")
        v_label = "[vout]"

    if audio_path and audio_path.exists():
        inputs += ["-i", str(audio_path)]
        aud_idx = next_idx
        next_idx += 1
        remaining = max(1.0, final_dur - punch_sec)
        filter_parts.append(
            f"[{aud_idx}:a]atrim=0:{remaining:.2f},afade=t=in:st=0:d=0.20,"
            f"volume=0.42,adelay={delay_ms}|{delay_ms}[drop]"
        )
        filter_parts.append("[0:a]volume=0.95[orig]")
        filter_parts.append("[orig][drop]amix=inputs=2:duration=first:dropout_transition=2,apad[aout]")
    else:
        filter_parts.append("[0:a]apad[aout]")
    a_label = "[aout]"

    # Cap bitrate (~3.5 Mbps max, ~10-18 MB total) + 48kHz AAC + exact A/V sync via apad & -shortest
    run_cmd([
        "ffmpeg", "-y", *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", v_label, "-map", a_label,
        "-t", f"{final_dur:.2f}",
        "-shortest",
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.0",
        "-preset", "medium", "-crf", "24",
        "-maxrate", "2200k", "-bufsize", "4400k",
        "-g", "60", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
        "-movflags", "+faststart",
        str(final_output),
    ])

    return final_output
    
# ================= STEP 6: YOUTUBE SCHEDULED UPLOAD =================
def upload_to_youtube(video_path: Path, plan: dict, publish_at_iso: str) -> str:
    client_id = os.getenv("YOUTUBE_CLIENT_ID", "").strip()
    client_secret = os.getenv("YOUTUBE_CLIENT_SECRET", "").strip()
    refresh_token = os.getenv("YOUTUBE_REFRESH_TOKEN", "").strip()

    missing = [
        name for name, val in (
            ("YOUTUBE_CLIENT_ID", client_id),
            ("YOUTUBE_CLIENT_SECRET", client_secret),
            ("YOUTUBE_REFRESH_TOKEN", refresh_token),
        ) if not val
    ]
    if missing:
        raise ValueError(f"Missing or empty GitHub Secret(s): {', '.join(missing)}")

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    youtube = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": plan["title"][:95],
            "description": plan["caption"],
            "tags": plan.get("tags", ["rizz", "shorts", "publicinterview"])[:20],
            "categoryId": "23",  # Comedy
        },
        "status": {
            "privacyStatus": "private",
            "publishAt": publish_at_iso,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"[YouTube] Upload progress: {int(status.progress() * 100)}%", flush=True)

    print(f"[YouTube] Scheduled Video ID {response['id']} for {publish_at_iso}", flush=True)
    return response["id"]


# ================= STEP 7: INSTAGRAM REELS AUTO-UPLOAD =================
def check_instagram_token_expiry(access_token: str):
    try:
        res = requests.get(
            f"https://graph.facebook.com/{IG_API_VERSION}/debug_token",
            params={"input_token": access_token, "access_token": access_token},
            timeout=15,
        ).json()
        exp = res.get("data", {}).get("expires_at", 0)
        if exp:
            days_left = (exp - time.time()) / 86400
            print(f"[Instagram] Token expires in {days_left:.1f} days.", flush=True)
            if days_left < 7:
                print("[ALERT] Refresh your INSTAGRAM_ACCESS_TOKEN soon (<7 days left)!", flush=True)
    except Exception:
        pass

def _verify_public_mp4_url(url: str) -> bool:
    """Confirms a temp host returns real MP4 bytes (not an HTML error or bot page)."""
    try:
        r = requests.get(
            url,
            headers={"Range": "bytes=0-63", "User-Agent": "Mozilla/5.0"},
            timeout=20,
            allow_redirects=True,
        )
        head = r.content[:64].lower()
        if r.status_code not in (200, 206) or not head:
            return False
        if b"<html" in head or b"<!doc" in head:
            return False
        ct = r.headers.get("Content-Type", "").lower()
        return b"ftyp" in head or "video" in ct or "octet-stream" in ct
    except Exception:
        return False


def _upload_to_cloudinary(video_path: Path):
    """Uploads to Cloudinary if CLOUDINARY_URL secret is set; returns (url, cleanup_fn)."""
    raw_url = os.getenv("CLOUDINARY_URL", "").strip()
    if not raw_url:
        return None, None

    from urllib.parse import urlparse

    parsed = urlparse(raw_url)
    api_key = parsed.username
    api_secret = parsed.password
    cloud_name = parsed.hostname
    if not (api_key and api_secret and cloud_name):
        print("[WARN] CLOUDINARY_URL format invalid; skipping Cloudinary.", flush=True)
        return None, None

    public_id = f"ig_tmp_{int(time.time())}"
    ts = str(int(time.time()))
    sig = hashlib.sha1(f"public_id={public_id}&timestamp={ts}{api_secret}".encode("utf-8")).hexdigest()

    with open(video_path, "rb") as f:
        res = requests.post(
            f"https://api.cloudinary.com/v1_1/{cloud_name}/video/upload",
            data={
                "api_key": api_key,
                "timestamp": ts,
                "public_id": public_id,
                "signature": sig,
            },
            files={"file": (video_path.name, f, "video/mp4")},
            timeout=180,
        )
    data = res.json()
    secure_url = data.get("secure_url")
    if not secure_url:
        raise RuntimeError(f"Cloudinary upload failed: {data}")

    def _cleanup():
        try:
            d_ts = str(int(time.time()))
            d_sig = hashlib.sha1(f"public_id={public_id}&timestamp={d_ts}{api_secret}".encode("utf-8")).hexdigest()
            requests.post(
                f"https://api.cloudinary.com/v1_1/{cloud_name}/video/destroy",
                data={
                    "api_key": api_key,
                    "timestamp": d_ts,
                    "public_id": public_id,
                    "signature": d_sig,
                },
                timeout=20,
            )
            print("[Instagram] Cleaned up temporary Cloudinary video.", flush=True)
        except Exception:
            pass

    print(f"[Instagram] Temporary host ready (cloudinary): {secure_url}", flush=True)
    return secure_url, _cleanup


def _iter_temp_public_urls(video_path: Path):
    """Yields (host_name, url, cleanup_fn) across independent verified hosts."""
    # 1. Cloudinary CDN (permanent zero-timeout solution when CLOUDINARY_URL secret is set)
    if os.getenv("CLOUDINARY_URL", "").strip():
        try:
            url, cleanup = _upload_to_cloudinary(video_path)
            if url:
                yield "cloudinary", url, cleanup
        except Exception as e:
            print(f"[WARN] Cloudinary temp upload failed: {e}", flush=True)

    # 2. Uguu.se (direct static MP4 links, auto-expires in 3h)
    try:
        with open(video_path, "rb") as f:
            res = requests.post(
                "https://uguu.se/upload",
                headers={"User-Agent": "Mozilla/5.0"},
                files={"files[]": (video_path.name, f, "video/mp4")},
                timeout=180,
            )
        data = res.json()
        url = (data.get("files") or [{}])[0].get("url", "").strip()
        if url.startswith("http") and _verify_public_mp4_url(url):
            print(f"[Instagram] Temporary host ready (uguu): {url}", flush=True)
            yield "uguu", url, None
    except Exception as e:
        print(f"[WARN] Uguu temp upload failed: {e}", flush=True)

    # 3. Litterbox (1h expiry)
    try:
        with open(video_path, "rb") as f:
            res = requests.post(
                "https://litterbox.catbox.moe/resources/internals/api.php",
                headers={"User-Agent": "Mozilla/5.0"},
                data={"reqtype": "fileupload", "time": "1h"},
                files={"fileToUpload": (video_path.name, f, "video/mp4")},
                timeout=180,
            )
        url = res.text.strip()
        if res.ok and url.startswith("http") and _verify_public_mp4_url(url):
            print(f"[Instagram] Temporary host ready (litterbox): {url}", flush=True)
            yield "litterbox", url, None
    except Exception as e:
        print(f"[WARN] Litterbox temp upload failed: {e}", flush=True)


def _poll_and_publish_ig_container(container_id: str, ig_user_id: str, access_token: str) -> str:
    status_url = f"https://graph.facebook.com/{IG_API_VERSION}/{container_id}"
    for _ in range(20):
        st = requests.get(
            status_url,
            params={"fields": "status_code,status", "access_token": access_token},
            timeout=15,
        ).json()
        code = st.get("status_code")
        print(f"[Instagram] Processing status: {code}", flush=True)
        if code == "FINISHED":
            break
        if code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram processing failed: {st}")
        time.sleep(10)
    else:
        raise TimeoutError("Instagram Reel processing timed out.")

    pub_res = requests.post(
        f"https://graph.facebook.com/{IG_API_VERSION}/{ig_user_id}/media_publish",
        data={"creation_id": container_id, "access_token": access_token},
        timeout=30,
    ).json()

    if "id" not in pub_res:
        raise RuntimeError(f"Instagram publish failed: {pub_res}")

    print(f"[Instagram] Published Reel ID: {pub_res['id']}", flush=True)
    return pub_res["id"]


def upload_to_instagram_reels(video_path: Path, caption: str) -> str:
    access_token = os.environ["INSTAGRAM_ACCESS_TOKEN"]
    ig_user_id = os.environ["INSTAGRAM_ACCOUNT_ID"]

    check_instagram_token_expiry(access_token)

    video_bytes = video_path.read_bytes()
    file_size = len(video_bytes)
    print(f"[Instagram] Final Reel size: {file_size / (1024 * 1024):.2f} MB", flush=True)
    init_url = f"https://graph.facebook.com/{IG_API_VERSION}/{ig_user_id}/media"

    # Method 1: Direct resumable binary upload (exact Meta rupload headers, no Content-Type override)
    rupload_err = None
    try:
        init_res = requests.post(
            init_url,
            data={
                "media_type": "REELS",
                "upload_type": "resumable",
                "caption": caption,
                "share_to_feed": "true",
                "access_token": access_token,
            },
            timeout=30,
        ).json()
        if "id" not in init_res:
            raise RuntimeError(f"Instagram container init failed: {init_res}")

        container_id = init_res["id"]
        upload_uri = init_res.get("uri") or f"https://rupload.facebook.com/ig-api-upload/{IG_API_VERSION}/{container_id}"

        headers = {
            "Authorization": f"OAuth {access_token}",
            "offset": "0",
            "file_size": str(file_size),
        }
        up_res = requests.post(upload_uri, headers=headers, data=video_bytes, timeout=300).json()
        print(f"[Instagram] Resumable upload result: {up_res}", flush=True)

        if not up_res.get("success"):
            raise RuntimeError(f"Instagram binary upload rejected: {up_res}")

        return _poll_and_publish_ig_container(container_id, ig_user_id, access_token)
    except Exception as e:
        rupload_err = e
        print(f"[WARN] Resumable upload failed ({e}); switching to async video_url fallback...", flush=True)

    # Method 2: Async video_url across independent verified hosts (Cloudinary -> Uguu -> Litterbox)
    last_err = rupload_err
    for host_name, public_url, cleanup_fn in _iter_temp_public_urls(video_path):
        try:
            init_res = requests.post(
                init_url,
                data={
                    "media_type": "REELS",
                    "video_url": public_url,
                    "caption": caption,
                    "share_to_feed": "true",
                    "access_token": access_token,
                },
                timeout=30,
            ).json()
            if "id" not in init_res:
                raise RuntimeError(f"Instagram video_url container init failed ({host_name}): {init_res}")
            print(f"[Instagram] Created async video_url container via {host_name}: {init_res['id']}", flush=True)
            return _poll_and_publish_ig_container(init_res["id"], ig_user_id, access_token)
        except Exception as e:
            last_err = e
            print(f"[WARN] Async video_url via {host_name} failed: {e}", flush=True)
        finally:
            if cleanup_fn:
                cleanup_fn()

    raise RuntimeError(str(last_err))
    
def format_credited_captions(base_caption: str, source: dict) -> tuple:
    """Appends original creator credit, YouTube URL, and contact notice identically for YouTube and Instagram."""
    name = (source.get("creator_name") or "").strip()
    handle = (source.get("creator_handle") or "").strip()
    url = (source.get("url") or "").strip()

    if name and handle and name.lower().replace(" ", "") != handle.lstrip("@").lower():
        credit_label = f"{name} ({handle})"
    else:
        credit_label = handle or name or "Original Creator"

    notice = "🙌 All rights belong to the respective creator. Reach out at dailydoseofrizz01@gmail.com for any concerns"

    credit_block = (
        f"🎥 Credit: {credit_label} on YouTube\n"
        f"🔗 Original video: {url}\n"
        f"{notice}"
    )

    text = (base_caption or "").strip()
    sep = "\n\n#" if "\n\n#" in text else ("\n#" if "\n#" in text else None)
    if sep:
        body, tags = text.split(sep, 1)
        full_caption = f"{body.strip()}\n\n{credit_block}\n\n#{tags.strip()}"
    else:
        full_caption = f"{text}\n\n{credit_block}"

    return full_caption, full_caption
    
# ================= MAIN ORCHESTRATOR =================
def main():
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)

    cookies_arg = setup_cookies_arg()
    history = load_history()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    candidates = get_candidate_sources(history, limit=35)
    candidates = rank_candidates_by_title(client, candidates)

    raw_video = WORK_DIR / "raw_source.mp4"
    backup_video = WORK_DIR / "backup_source.mp4"

    source, plan = None, None
    best_backup = None  # (score, candidate, plan)
    attempts = 0

    bot_block_streak = 0
    for candidate in candidates:
        if attempts >= MAX_CANDIDATE_ATTEMPTS:
            break
        attempts += 1

        dl_status = download_single_source(candidate, cookies_arg, raw_video)
        if dl_status == "bot_blocked":
            bot_block_streak += 1
            if bot_block_streak >= 2:
                raise RuntimeError(
                    "YouTube rejected both WARP and direct cookies. Refresh YTDLP_COOKIES once from an Incognito burner session."
                )
            continue
        if dl_status != "ok":
            continue
        bot_block_streak = 0

        duration = get_duration(raw_video)
        if duration > MAX_SOURCE_DURATION_SEC or duration < MIN_SOURCE_DURATION_SEC:
            print(f"[Filter] Rejected {candidate['uid']} (duration {duration:.1f}s outside 18s–12m).", flush=True)
            history["rejected"].append(candidate["uid"])
            save_history(history)
            continue

        transcript = fetch_transcript_text(candidate, raw_video)
        if len(transcript.strip()) < 25:
            print(f"[Filter] Rejected {candidate['uid']} (transcript too short / no speech).", flush=True)
            history["rejected"].append(candidate["uid"])
            save_history(history)
            continue

        cand_plan = analyze_viral_moment(
            client,
            candidate["title"],
            transcript,
            duration,
            candidate["used_ranges"],
            history["recent_memes"],
            history["recent_audio"],
        )
        score = cand_plan.get("rizz_score", 0)

        if score >= PASS_RIZZ_SCORE:
            print(f"[Gemini Gate] PASSED ({score}/10): '{candidate['title']}'", flush=True)
            source, plan = candidate, cand_plan
            break

        if score >= MIN_BACKUP_SCORE:
            print(f"[Gemini Gate] Saved backup ({score}/10): '{candidate['title']}'", flush=True)
            if best_backup is None or score > best_backup[0]:
                shutil.copy2(raw_video, backup_video)
                best_backup = (score, candidate, cand_plan)
            continue

        print(f"[Gemini Gate] REJECTED ({score}/10) '{candidate['title']}': {cand_plan.get('reject_reason')}", flush=True)
        history["rejected"].append(candidate["uid"])
        save_history(history)

    if not source and best_backup and backup_video.exists():
        b_score, source, plan = best_backup
        shutil.copy2(backup_video, raw_video)
        print(f"[Gemini Gate] Using best backup clip ({b_score}/10): '{source['title']}'", flush=True)

    if not source or not plan:
        raise RuntimeError(
            "No candidate passed download + duration + Gemini rizz relevance checks. "
            "Check your sources.txt channels or refresh YTDLP_COOKIES."
        )

    print(f"[Gemini Plan]\n{json.dumps(plan, indent=2)}", flush=True)

    final_short = build_edited_short(client, raw_video, plan)

    publish_dt = datetime.now(timezone.utc) + timedelta(minutes=SCHEDULE_OFFSET_MINUTES)
    publish_iso = publish_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    yt_caption, ig_caption = format_credited_captions(plan["caption"], source)
    yt_plan = {**plan, "caption": yt_caption}

    yt_id, ig_id = None, None
    errors = []

    try:
        yt_id = upload_to_youtube(final_short, yt_plan, publish_iso)
    except Exception as e:
        errors.append(f"YouTube upload failed: {e}")
        print(f"[ERROR] {errors[-1]}", flush=True)

    try:
        ig_id = upload_to_instagram_reels(final_short, ig_caption)
    except Exception as e:
        errors.append(f"Instagram upload failed: {e}")
        print(f"[ERROR] {errors[-1]}", flush=True)
    if yt_id or ig_id:
        history["clips"].setdefault(source["uid"], []).append({
            "start": plan["start_sec"],
            "end": plan["end_sec"],
            "meme": plan.get("meme_file"),
            "audio": plan.get("audio_file"),
            "yt_id": yt_id,
            "ig_id": ig_id,
            "posted_utc": datetime.now(timezone.utc).isoformat(),
        })
        if plan.get("meme_file"):
            history["recent_memes"].append(plan["meme_file"])
        if plan.get("audio_file"):
            history["recent_audio"].append(plan["audio_file"])
        save_history(history)

    if errors:
        raise RuntimeError(" | ".join(errors))

    print("[Pipeline] Both YouTube Short and Instagram Reel completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
