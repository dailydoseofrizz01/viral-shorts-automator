import base64
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

CHANNEL_SHORTS_URL = os.getenv(
    "CHANNEL_SHORTS_URL",
    "https://www.youtube.com/@Dailydoseof_Rizz/shorts",
)
BATCH_SIZE = int(os.getenv("COMPILATION_BATCH_SIZE", "90"))
COOLDOWN_DAYS = 10
COMPILED_HISTORY_FILE = Path("compiled_history.json")
POSTED_HISTORY_FILE = Path("posted_history.json")
COOKIES_FILE = Path("check_cookies.txt")


def write_output(should_compile: bool, count: int):
    gh_out = os.getenv("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(f"should_compile={'true' if should_compile else 'false'}\n")
            f.write(f"new_count={count}\n")


def load_history() -> dict:
    if COMPILED_HISTORY_FILE.exists():
        data = json.loads(COMPILED_HISTORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {"compiled_video_ids": [], "compilations": []}


def days_since_last_compilation(history: dict) -> float | None:
    comps = history.get("compilations") or []
    if not comps:
        return None
    last_ts = comps[-1].get("created_utc")
    if not last_ts:
        return None
    try:
        dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
        return (datetime.now(timezone.utc) - dt).total_seconds() / 86400
    except ValueError:
        return None


def setup_cookies() -> list:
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
    except Exception:
        return []


def fetch_short_ids() -> list:
    cookies_arg = setup_cookies()
    try:
        cmd = [
            "yt-dlp",
            "--flat-playlist",
            "--dump-single-json",
            "--no-warnings",
            *cookies_arg,
            CHANNEL_SHORTS_URL,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            ids = [e["id"] for e in (data.get("entries") or []) if e.get("id")]
            if ids:
                return ids
    finally:
        if COOKIES_FILE.exists():
            COOKIES_FILE.unlink()

    # Fallback to posted_history.json if yt-dlp scan fails
    if POSTED_HISTORY_FILE.exists():
        hist = json.loads(POSTED_HISTORY_FILE.read_text(encoding="utf-8"))
        return [
            rec["yt_id"]
            for clips in hist.get("clips", {}).values()
            for rec in clips
            if rec.get("yt_id")
        ]
    return []


def main():
    history = load_history()

    # On remaining catch-up days after a compilation already ran, skip immediately
    if os.getenv("GITHUB_EVENT_NAME") == "schedule":
        days_ago = days_since_last_compilation(history)
        if days_ago is not None and days_ago < COOLDOWN_DAYS:
            print(
                f"[Check] Last compilation was {days_ago:.1f} days ago "
                f"(< {COOLDOWN_DAYS}d cooldown). Skipping.",
                flush=True,
            )
            write_output(False, 0)
            return

    compiled = set(history.get("compiled_video_ids", []))
    all_ids = fetch_short_ids()
    new_ids = [vid for vid in all_ids if vid not in compiled]

    print(f"[Check] Total Shorts found: {len(all_ids)}", flush=True)
    print(f"[Check] New uncompiled Shorts: {len(new_ids)} / {BATCH_SIZE} required", flush=True)

    if len(new_ids) >= BATCH_SIZE:
        print("[Check] Threshold reached — starting compilation job!", flush=True)
        write_output(True, len(new_ids))
    else:
        print(
            f"[Check] Waiting for {BATCH_SIZE - len(new_ids)} more Shorts — "
            "will retry tomorrow.",
            flush=True,
        )
        write_output(False, len(new_ids))


if __name__ == "__main__":
    main()
