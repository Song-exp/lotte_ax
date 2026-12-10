"""Read published shopping schedules from the Ayaan-Life public archive."""

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup


ROOT = "https://ayaan-life.tistory.com"
OUT = Path(__file__).resolve().parents[1] / "data/external/public_202311_202610"
COMPANIES = {
    "CJ홈쇼핑": "CJ온스타일", "CJ온스타일": "CJ온스타일",
    "NS홈쇼핑": "NS홈쇼핑", "롯데홈쇼핑": "롯데홈쇼핑",
    "GS홈쇼핑": "GS SHOP", "GS샵": "GS SHOP", "현대홈쇼핑": "현대홈쇼핑",
    "롯데원티비": "롯데홈쇼핑", "GS마이샵": "GS SHOP",
    "현대홈쇼핑플러스샵": "현대홈쇼핑", "NS샵플러스": "NS홈쇼핑",
    "CJ온스타일플러스": "CJ온스타일",
}
DAY = re.compile(r"(20\d\d)년\s*(\d+)월\s*(\d+)일")
SLOT = re.compile(r"(?:(?P<price>[\d,]+)원\s*)?(?P<month>\d+)월\s*(?P<day>\d+)일\s*(?P<hour>\d+)시\s*(?P<minute>\d+)분")


def fetch(url):
    for attempt in range(3):
        try:
            req = Request(url, headers={"User-Agent": "PublicScheduleResearch/1.0"})
            with urlopen(req, timeout=12) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def parse(url):
    try:
        page = BeautifulSoup(fetch(url).decode("utf-8"), "html.parser")
        title = page.title.get_text(strip=True) if page.title else ""
        day = DAY.search(title)
        if not day:
            return [], "no_schedule_date"
        dt = date(*map(int, day.groups()))
        if not date(2023, 11, 1) <= dt <= date(2026, 10, 31):
            return [], "outside_period"
        rows = {}
        for block in page.select(".contents_style p"):
            lines = list(block.stripped_strings)
            if len(lines) < 3:
                continue
            company = COMPANIES.get("".join(lines[0].split()))
            if not company:
                continue
            slot = SLOT.search(" ".join(lines[2:]))
            if not slot:
                continue
            month, day_, hour, minute = map(int, slot.group("month","day","hour","minute"))
            if (month, day_) != (dt.month, dt.day) or hour >= 24 or minute >= 60:
                continue
            stamp = f"{dt}T{hour:02}:{minute:02}:00+09:00"
            price = slot.group("price")
            value = int(price.replace(",", "")) if price else None
            key = (lines[0], stamp, lines[1], value)
            rows[key] = dict(company=company, date=str(dt), title=title, source_url=url,
                             source_type="third_party_schedule", native_channel=lines[0],
                             broadcast_start=stamp, product_name=lines[1], listed_price_krw=value)
        return list(rows.values()), "collected" if rows else "no_matching_rows"
    except (ValueError, OSError) as exc:
        return [], f"error: {exc}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=["ayaan-life", "ayaan-developer", "mr-gicheon"], default="ayaan-life")
    site = parser.parse_args().site
    root = f"https://{site}.tistory.com"
    stem = "ayaan" if site == "ayaan-life" else site.replace("-", "_")
    index = ET.fromstring(fetch(root + "/sitemap.xml"))
    urls = []
    for entry in index:
        loc = entry.findtext("{*}loc", "")
        if re.fullmatch(re.escape(root) + r"/\d+", loc):
            urls.append(loc)
    OUT.mkdir(exist_ok=True, parents=True)
    tmp = OUT / f"{stem}_schedule.jsonl.tmp"
    audit = {}
    with ThreadPoolExecutor(max_workers=4) as pool, tmp.open("w", encoding="utf-8") as fp:
        for url, (rows, status) in zip(urls, pool.map(parse, urls)):
            audit[url] = {"status": status, "rows": len(rows)}
            for row in rows:
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(OUT / f"{stem}_schedule.jsonl")
    (OUT / f"{stem}_fetch_log.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(audit)} pages, {sum(x['rows'] for x in audit.values())} source rows")


if __name__ == "__main__":
    main()
