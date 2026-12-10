"""Sample official YouTube video pages and collect publication metadata only."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Event
from urllib.error import HTTPError
from urllib.request import Request, urlopen


CHANNELS = {
    "롯데홈쇼핑": "UCwhegDfCyzBBKZnJgs6ggqw",
    "GS SHOP": "UCFR22SdPEC3XmU7nIygGjXw",
    "CJ온스타일": "UCb5jRWg_DQDmgreTNyiztfQ",
    "현대홈쇼핑": "UCnPLbQdPoTSHdu8Us4jDmqg",
    "NS홈쇼핑": "UCa6BDn9bihjXw96FRkSQ4ow",
    "쿠팡": "UCTOPrhKvNxvCtNZ2uAy1pQw",
    "네이버": "UCjyYouHWnID_L4QaQ6U4voQ",
    "11번가": "UC-cK0fl5r0F0WKPxGvQulgQ",
}
OUTPUT = Path(__file__).resolve().parents[1] / "data/external/public_202311_202610/youtube.jsonl"
KST = timezone(timedelta(hours=9))
NAVER_SHOPPING = re.compile("쇼핑|커머스|스마트스토어|쇼라|장보기|멤버십|배송|shopping|commerce", re.I)


def channel_sample(item):
    company, channel_id = item
    url = f"https://www.youtube.com/channel/{channel_id}/videos"
    argv = ["yt-dlp", "--ignore-config", "--encoding", "utf-8", "--flat-playlist",
            "--skip-download", "--no-warnings", "--extractor-args", "youtubetab:approximate_date",
            "--playlist-end", "1200", "--socket-timeout", "12", "--retries", "1",
            "--dump-json", url]
    result = subprocess.run(argv, capture_output=True, encoding="utf-8", timeout=200)
    groups = defaultdict(list)
    for line in result.stdout.splitlines():
        r = json.loads(line)
        if company == "네이버" and not NAVER_SHOPPING.search(r.get("title") or ""):
            continue
        ts = r.get("timestamp") or r.get("release_timestamp")
        year = datetime.fromtimestamp(ts, KST).year if ts else None
        if year is None or 2023 <= year <= 2026:
            groups[year].append((company, channel_id, r["id"]))
    chosen = []
    for year, entries in groups.items():
        n = min(len(entries), 36 if year is None else 18)
        chosen.extend(entries[round(i * (len(entries) - 1) / max(1, n - 1))] for i in range(n))
    print(company, len(result.stdout.splitlines()), "listed;", len(chosen), "selected", result.stderr[-240:], flush=True)
    return chosen


def watch(item, paused):
    if paused.is_set():
        return None
    company, channel_id, video = item
    url = f"https://www.youtube.com/watch?v={video}"
    req = Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "ko-KR,ko;q=0.9"})
    try:
        with urlopen(req, timeout=12) as response:
            page = response.read().decode("utf-8")
    except HTTPError as exc:
        if exc.code == 429:
            paused.set()
        raise
    match = re.search(r"ytInitialPlayerResponse\s*=\s*", page)
    if not match:
        return None
    data, _ = json.JSONDecoder().raw_decode(page, match.end())
    details = data.get("videoDetails", {})
    micro = data.get("microformat", {}).get("playerMicroformatRenderer", {})
    if details.get("channelId") != channel_id or details.get("videoId") != video:
        return None
    raw = micro.get("publishDate")
    if not raw:
        return None
    dt = datetime.fromisoformat(raw)
    day = (dt.astimezone(KST) if dt.tzinfo else dt).date().isoformat()
    if not "2023-11-01" <= day <= "2026-10-31":
        return None
    return {"company": company, "date": day, "title": details["title"], "source_url": url,
            "source_type": "official_youtube_video", "channel_id": channel_id,
            "channel_name": details["author"], "source_published_at": raw,
            "retrieval_method": "youtube_watch_microformat",
            "notes": "공식 유튜브 채널 동영상 탭 표본. 공개 페이지의 publishDate 기준 게시일."}


def run(selected):
    channels = {k: v for k, v in CHANNELS.items() if not selected or k in selected}
    if selected and set(selected) != set(channels):
        raise ValueError("Unknown company")
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = []
        for company, job in [(c, pool.submit(channel_sample, (c, channel))) for c, channel in channels.items()]:
            try:
                tasks.extend(job.result())
            except Exception as exc:
                print(company, repr(exc), file=sys.stderr)
    existing = {}
    if OUTPUT.exists():
        for line in OUTPUT.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            existing[record["source_url"]] = record
    rows = []
    errors = Counter()
    paused = Event()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in [pool.submit(watch, x, paused) for x in tasks
                       if f"https://www.youtube.com/watch?v={x[2]}" not in existing]:
            try:
                row = future.result()
                if row:
                    rows.append(row)
            except Exception as exc:
                errors[str(exc)] += 1
    if not rows and not existing:
        raise RuntimeError(f"No verified pages returned: {errors}")
    unique = existing | {r["source_url"]: r for r in rows}
    tmp = OUTPUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in sorted(unique.values(), key=lambda r: (r["company"], r["date"], r["source_url"])):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(OUTPUT)
    print(len(unique), Counter(r["company"] for r in unique.values()), "errors", errors)


if __name__ == "__main__":
    run(sys.argv[1:])
