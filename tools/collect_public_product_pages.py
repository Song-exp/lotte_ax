"""Read dated product listings from the public HSmoa product pages in the seed list."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from urllib.parse import urlsplit
from urllib.request import urlopen

from bs4 import BeautifulSoup

from collect_public_tv_archive import OUT


COMPANIES = {"롯데홈쇼핑":"롯데홈쇼핑", "롯데원티비":"롯데홈쇼핑", "롯데OneTV":"롯데홈쇼핑",
             "CJ온스타일":"CJ온스타일","CJ온스타일플러스":"CJ온스타일", "GS샵":"GS SHOP",
             "GS마이샵":"GS SHOP","현대홈쇼핑":"현대홈쇼핑", "현대홈쇼핑플러스샵":"현대홈쇼핑",
             "NS홈쇼핑":"NS홈쇼핑","NS샵플러스":"NS홈쇼핑"}
SLOT = re.compile(r"방송\s*일시\s*:\s*(\d{4})년\s*(\d+)월\s*(\d+)일(?:\s*\([가-힣]+\))?\s*(\d\d?:\d\d)\s*~\s*(\d\d?:\d\d)")


def parse(url):
    try:
        with urlopen(url, timeout=12) as response:
            page = BeautifulSoup(response.read().decode(), "html.parser")
        for tag in page.select('script[type="application/ld+json"]'):
            product = json.loads(tag.get_text())
            if product.get("@type") == "Product":
                break
        else:
            return None
        match = SLOT.search(page.get_text(" ", strip=True))
        if not match:
            return None
        y,m,d,t1,t2 = match.groups()
        day = date(int(y),int(m),int(d))
        if not date(2023,11,1) <= day <= date(2026,10,31):
            return None
        start = datetime.fromisoformat(f"{day}T{t1.zfill(5)}")
        end = datetime.fromisoformat(f"{day}T{t2.zfill(5)}")
        if end < start:
            end += timedelta(days=1)
        channel = re.match(r"^\[([^\]]+)\]", product["name"])
        if not channel:
            return None
        native = channel[1]
        company = COMPANIES.get(native.replace(" ",""))
        if not company:
            return None
        offer = product.get("offers",{})
        score = product.get("aggregateRating",{})
        return dict(company=company,date=day.isoformat(),source_url=url,source_type="aggregator_product_page",
            title=product["name"], product_name=product["name"][channel.end():].strip(),
            native_channel=native, hsmoa_product_id=urlsplit(url).path.split("/")[-1],
            broadcast_start=start.isoformat()+"+09:00", broadcast_end=end.isoformat()+"+09:00",
            time_precision="minute", schedule_text=match[0], snapshot_date=date.today().isoformat(),
            current_display_price_krw=offer.get("price") if offer.get("priceCurrency")=="KRW" else None,
            current_review_count=score.get("reviewCount"), current_rating=score.get("ratingValue"))
    except (OSError, ValueError, KeyError):
        return None


if __name__ == "__main__":
    urls = (OUT/"hsmoa_product_urls.txt").read_text(encoding="utf-8").splitlines()
    tmp = OUT/"hsmoa_products.jsonl.tmp"
    with ThreadPoolExecutor(max_workers=4) as pool, tmp.open("w",encoding="utf-8") as fp:
        for row in pool.map(parse, urls):
            if row:
                fp.write(json.dumps(row, ensure_ascii=False)+"\n")
    tmp.replace(OUT/"hsmoa_products.jsonl")
