"""Collect dated, quoted product offers from the public 11st corporate press archive."""
import argparse
import concurrent.futures
from decimal import Decimal
import html
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen

INDEX = "commerce_press_index.jsonl"
OFFER = re.compile(r"[‘'“](?P<product>[^’'”‘“<>\n]{3,80})[’'”]\s*\((?P<detail>[^()<>\n]{2,80})\)")
PRICE = re.compile(r"(?<![\d.])(?:(?P<man>\d[\d,]*(?:\.\d+)?)\s*만\s*(?P<rest>\d[\d,]*)?|(?P<won>\d[\d,]*))\s*원\s*(?P<qualifier>대부터|대|부터|이하|이상|미만)?")
REJECT = re.compile(r"쿠폰.{0,12}(?:지급|할인|발급)|적립|포인트|캐시백|배송비|구매\s*시|구매시|원\s*할인|할인\s*쿠폰|만원\s*상당|경품|최대\s*[\d,]+\s*원|[~→]")
NON_PRODUCT = re.compile(r"타임딜|월간\s*십일절|그랜드\s*십일절|행사|장바구니|기획전|프로모션|이벤트|판매자|특별전|할인쿠폰|할인전|코너|퀴즈쇼|원데이딜|브랜드딜|브랜드위크|포인트 지급")
def read_article(row):
    for attempt in range(3):
        try:
            with urlopen(row["source_url"], timeout=12) as response:
                doc = response.read().decode("utf8")
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    body = re.search(r'<div class="article_body">(.*?)</section>', doc, re.S)
    if not body:
        raise ValueError("Missing article body: " + row["source_url"])
    body_text = html.unescape(re.sub(r"<[^>]+>", " ", body[1]))
    seen = set()
    result = []
    for match in OFFER.finditer(body_text):
        name = " ".join(match["product"].split())
        detail = " ".join(match["detail"].split())
        prices = list(PRICE.finditer(detail))
        if len(prices) != 1 or REJECT.search(detail) or NON_PRODUCT.search(name) or not re.search(r"[가-힣A-Za-z]", name):
            continue
        # Ambiguous conditions, list prices, unsupported units, and two-price comparisons are omitted.
        price = prices[0]
        if re.search(r"천|억|정상가|시중가|정가|출고가|매출|판매고|상당|특가권|한도|구매|추가|비용|증정|결제\s*시|적용\s*시|지원|할인된|이득|저렴|가격 차|원권|최대|환급|페이백|사은품", detail) or re.search(r"[\d.]\s*$", detail[:price.start()]):
            continue
        if re.search(r"추가\s*할인|%\s*할인|쿠폰\s*$", name):
            continue
        parse = lambda n: Decimal((n or "0").replace(",", ""))
        value = int(parse(price["man"]) * 10000 + parse(price["rest"]) + parse(price["won"]))
        if value<=0 or value>100000000 or (name,detail) in seen:
            continue
        seen.add((name,detail))
        record = {"company":"11번가", "date":row["date"], "date_type":"publication", "product_name":name,
            "advertised_amount_krw":value, "price_qualifier":price["qualifier"] or "표시액",
            "offer_details":detail, "title":row["title"], "source_url":row["source_url"],
            "source_type":"official_press_release"}
        discounts = re.findall(r"(\d+(?:\.\d+)?)\s*%\s*할인", detail)
        if len(discounts) == 1:
            record["advertised_discount_pct"] = float(discounts[0])
        result.append(record)
    return result
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    directory = parser.parse_args().directory
    rows = [json.loads(line) for line in (directory / INDEX).read_text(encoding="utf-8").splitlines()]
    releases = [r for r in rows if r["company"] == "11번가"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        offers = [offer for group in pool.map(read_article, releases) for offer in group]
    target = directory / "commerce_public_offers.jsonl"
    target.with_suffix(".tmp").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in offers),encoding="utf-8")
    target.with_suffix(".tmp").replace(target)
    print("Releases scanned",len(releases),"Releases with offers",len({o["source_url"] for o in offers}),"Offers", len(offers))
if __name__ == "__main__":
    main()

