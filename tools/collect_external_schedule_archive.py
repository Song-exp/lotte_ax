"""Collect public daily schedules from the dated LNK Marketing archive."""

import json
import re
import sys
import time
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from bs4 import BeautifulSoup


ROOT = "https://lnkmarketing.tistory.com"
OUTPUT = Path(__file__).resolve().parents[1] / "data/external/public_202311_202610/schedule_archive.jsonl"
CHANNELS = {
    "GSSHOP": "GS SHOP", "GS샵": "GS SHOP", "GS마이샵": "GS SHOP",
    "CJ온스타일": "CJ온스타일", "CJ온스타일 플러스": "CJ온스타일",
    "현대홈쇼핑": "현대홈쇼핑", "현대홈쇼핑 플러스샵": "현대홈쇼핑",
    "NS홈쇼핑": "NS홈쇼핑", "NS샵 플러스": "NS홈쇼핑",
    "롯데홈쇼핑": "롯데홈쇼핑", "롯데원티비": "롯데홈쇼핑",
}


def fetch(url):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "PublicScheduleResearch/1.0"})
            with urlopen(request, timeout=20) as response:
                return response.read()
        except (URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code in (401, 403, 404, 429):
                raise
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def extract(url, html):
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    match = re.search(r"홈쇼핑\s*방송\s*편성표[_\s]*(20\d{6})", title)
    if not match:
        return []
    day = date.fromisoformat(match[1]).isoformat()
    if not "2023-11-01" <= day <= "2026-10-31":
        return []
    results = []
    for row in soup.select("article table tr, .entry-content table tr, .tt_article_useless_p_margin table tr"):
        cells = [" ".join(c.stripped_strings) for c in row.find_all(["td", "th"], recursive=False)]
        if len(cells) != 4:
            continue
        channel, clock, item, price = cells
        if channel not in CHANNELS or not item or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", clock):
            continue
        results.append({
            "company": CHANNELS[channel], "date": day, "title": item,
            "source_url": url, "source_type": "third_party_schedule_archive",
            "notes": "편성표에 게시된 방송 시작 시각과 표시 상품. 편성 예정 자료이며 가격은 게시 당시 표시가.",
            "broadcast_start": f"{day}T{clock}:00+09:00", "native_channel": channel,
            "time_precision": "minute", "product_name": item, "price_text": price,
            "listed_price_krw": int(price.replace(",", "")) if re.fullmatch(r"[\d,]+", price) else None,
        })
    return results


def main():
    sitemap = ElementTree.fromstring(fetch(f"{ROOT}/sitemap.xml"))
    urls = [tag.text for tag in sitemap.findall(".//{*}loc") if re.fullmatch(rf"{re.escape(ROOT)}/\d+", tag.text or "")]
    if not urls:
        raise RuntimeError("Sitemap provides no article addresses")
    print(f"{len(urls)} articles in public sitemap", flush=True)
    records = {}
    errors = []
    for url in urls:
        try:
            for row in extract(url, fetch(url)):
                key = (row["broadcast_start"], row["native_channel"], row["product_name"], row["price_text"])
                records.setdefault(key, row)
        except (HTTPError, URLError, TimeoutError) as exc:
            errors.append((url, str(exc)))
            if isinstance(exc, HTTPError) and exc.code in (401, 403, 429):
                break
        time.sleep(0.25)
    if not records:
        raise RuntimeError(f"No dated schedules found. Errors: {errors}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.with_suffix(".tmp").open("w", encoding="utf-8", newline="\n") as handle:
        for key in sorted(records):
            handle.write(json.dumps(records[key], ensure_ascii=False) + "\n")
    OUTPUT.with_suffix(".tmp").replace(OUTPUT)
    print(f"{len(records)} unique channel/slot/item/price observations; {len(errors)} fetch errors", flush=True)
    if errors:
        print(errors, file=sys.stderr)


if __name__ == "__main__":
    main()
