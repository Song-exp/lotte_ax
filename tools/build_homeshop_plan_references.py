"""Build an offline proposal reference finder from local Lotte records and sourced competitor offers."""

import base64
import gzip
import json
from datetime import datetime
from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/homeshop"
PUBLIC = ROOT / "data/external/public_202311_202610"
OUTPUT = DATA / "홈쇼핑_기획안별_타사_참고사례.html"

# A source pointer, title fragment, editorial product group, comparable raw item, and advertised terms.
# The item is blank when only a broad category comparison is justified.
SELECTION = {
    "home": [
        (23, "데님팬츠", "패션", "팬츠", "대상 브랜드 최대 10% 적립, 한도 5만 포인트. 브랜드별 적용률은 다를 수 있음."),
        (26, "리뉴잉 크림", "뷰티", "크림", "브랜드 론칭 기념 크림 5개 구성 50% 할인 예고. 할인 기준가 및 낱개 가격은 수집 행에 미기재."),
        (83, "헤어스타일러", "가전", "", "방송에서 구매하고 상품평을 작성하면 샴푸 증정 예정."),
        (85, "토마토주스", "식품", "", "자동 또는 모바일 주문 시 5천원 할인, 행사 카드 5% 할인 예고. 중복 적용 여부 미확인."),
    ],
    "social_events": [
        (2, "시크릿 주방", "주방", "", "행사 대상 상품 30만원 이상 구매 시 미니스파츄라 증정. 취소·반품은 구매금액에서 제외."),
    ],
    "schedule_archive": [
        (389, "알티지오메가3", "건강식품", "오메가", "전 고객 적립금 5,000원. 오메가3·비타민D 8박스 구성."),
        (1145, "무스탕 부츠", "패션", "", "편성 상품명에 12월 18일부터 10% 적립 명시. 상한 미기재."),
        (5110, "프라이팬", "주방", "프라이팬", "프라이팬 5종 세트 구매 구성에 테팔 터보핸드블렌더를 사은품으로 표기."),
        (5436, "더블 세럼 크림", "뷰티", "크림", "방송 중 구매 조건으로 로얄세럼 60ml 증정."),
        (10221, "이뮨샷", "건강식품", "", "이뮨샷 본품 86병 구성에 8병 추가, 바이탈 60포 사은품."),
        (11454, "압축파우치", "생활", "", "압축파우치 5종 구성에 1종 사은품 표기."),
        (1, "삼성 UHD TV", "가전", "", "85인치 TV 편성 상품명에 36개월 무이자 표기. 적용 카드 미기재."),
    ],
    "hsmoa_products": [
        (72, "고추장", "식품", "", "고추장 만들기 세트에 5% 쿠폰과 구매 후 3천원 적립 표기."),
        (87, "핸드 블렌더", "가전", "믹서", "핸드 블렌더에 방송 중 사은품 표기. 사은품의 종류·가액은 미기재."),
    ],
    "schedule_recent": [
        (6137, "모듈 수납장", "생활", "", "4단 수납장 편성 상품명에 10% 적립 표기. 적립 상한 미기재."),
        (16546, "Mini LED TV", "가전", "", "TV 구매 구성에 60개월 무이자와 삼성 사운드바 사은품 표기."),
    ],
    "item_segments": [
        (("20260706", 244), "AHC 아이크림", "뷰티", "크림", "아이크림 매니아 구성에 선크림 증정 표기. 사은품 용량·가액 미기재."),
        (("20260606", 366), "엑소세럼", "뷰티", "", "앱 10% 쿠폰과 10% 적립 표기. 두 혜택의 적용 기준액·상한 미기재."),
        (("20260722", 311), "갱년기유산균", "건강식품", "유산균", "유산균 9개월분 구매 구성에 양우산 추가 증정 표기."),
        (("20260806", 457), "퀼팅 자켓", "패션", "재킷", "여성 퀼팅 재킷 편성 상품명에 앱 쿠폰 표기. 할인율·금액 미기재."),
        (("20260707", 277), "디오스", "가전", "", "냉장고 구매 구성에 60개월 무이자와 10만원 상품권 증정 표기."),
    ],
}


def reference_cases():
    segments = pl.read_parquet(DATA / "동시간대_경쟁편성/경쟁사_상품시간구간.parquet")
    segment_index = {(r["source_day"], r["source_index"]): r for r in segments.iter_rows(named=True)}
    cases = []
    for source, specs in SELECTION.items():
        if source != "item_segments":
            lines = (PUBLIC / f"{source}.jsonl").read_text("utf-8-sig").splitlines()
        for pointer, expected, group, item, terms in specs:
            if source == "item_segments":
                row = segment_index[pointer]
                title, day, channel = row["product"], row["item_start"].date(), row["channel"]
                url, evidence = row["report_url"] or row["archive_url"], "상품별 방송 기록의 상품명"
            else:
                row = json.loads(lines[pointer - 1])
                title = row.get("product_name") or row["title"]
                day, channel, url = row["date"], row.get("native_channel") or row["company"], row["source_url"]
                evidence = {
                    "home": "방송 예고", "social_events": "공식 행사 조건",
                    "hsmoa_products": "홈쇼핑모아 상품명", "schedule_archive": "과거 편성표 상품명",
                    "schedule_recent": "보관 편성표 상품명",
                }[source]
            if expected not in title or not url.startswith("https://"):
                raise ValueError(f"Review the source pointer for {source} {pointer}: {title}")
            if source == "social_events":
                surface = "행사 페이지"
            elif source == "home" and not row.get("medium"):
                surface = "방송 프로그램 · 세부 판매면 미확인"
            elif "플러스" in channel or channel == "GS마이샵":
                surface = "T커머스"
            else:
                surface = "TV 본채널"
            if source == "item_segments":
                start, end, price = row["item_start"], row["item_end"], row["listed_krw"]
            else:
                # A currently displayed product price is unavailable as a historical broadcast price.
                start, end = (datetime.fromisoformat(row[key]) if row.get(key) else None
                              for key in ("broadcast_start", "broadcast_end"))
                price = row.get("listed_price_krw")
            minute_precision = source == "item_segments" or row.get("time_precision") == "minute"
            cases.append(dict(title=title.strip(), date=str(day), channel=channel, group=group, item=item,
                              terms=terms, url=url, evidence=evidence, surface=surface,
                              company=row.get("company"), start=start.strftime("%H:%M") if start and minute_precision else None,
                              end=end.strftime("%H:%M") if end and minute_precision else None,
                              duration=int((end - start).total_seconds() / 60) if start and end and minute_precision else None,
                              price=price, published_at=row.get("published_at"),
                              online=source == "social_events" or any(word in terms for word in ("모바일 주문", "앱 ")),
                              source_file=f"{source}.jsonl" if source != "item_segments" else "경쟁사_상품시간구간.parquet",
                              source_row=pointer))
    return cases


def anchors():
    raw = next((ROOT / "data/raw").glob("*/data"))
    products = pl.read_parquet(raw / "products.parquet", columns=["GOODS_CODE", "GOODS_NAME", "MGROUP", "CATEGORY_NM"])
    tv = (
        pl.read_parquet(DATA / "stage2_broadcast_panel.parquet")
        .filter(pl.col("CHANNEL").is_in(["LIVE", "ONETV"]) & pl.col("EXPT_RUN_MTIME").is_in([40, 60]))
        .join(products.select("GOODS_CODE", "GOODS_NAME"), on="GOODS_CODE", how="left", validate="m:1")
        .select("BD_PRGM_ID", "CHANNEL", pl.col("BD_START_DT").dt.strftime("%Y-%m-%d %H:%M"), "CATEGORY_NM",
                "GOODS_NAME", "EXPT_RUN_MTIME", "registered_benefit", "DC_SAVU_RATE", "BASE_PRICE", "LIVE_YN")
        .sort("BD_START_DT", "BD_PRGM_ID")
    )
    online = (
        pl.read_parquet(raw / "online_daily_traffic.parquet")
        .join(products.select("MGROUP", "CATEGORY_NM").unique(), on="MGROUP", how="left", validate="m:1")
        .join(pl.read_parquet(raw / "promotion_benefits.parquet", columns=["PROMO_CODE","PROMO_TYPE_CODE","DC_SAVU_RATE"]),
              left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left", validate="m:1")
        .select("CHANNEL", pl.col("DATE").dt.strftime("%Y-%m-%d"), "CATEGORY_NM", "PROMO_TYPE_CODE", "DC_SAVU_RATE")
        .sort("DATE", "CHANNEL", "CATEGORY_NM")
    )
    assert tv["BD_PRGM_ID"].n_unique() == tv.height and tv["GOODS_NAME"].null_count() == 0
    assert online.select("CHANNEL", "DATE", "CATEGORY_NM").n_unique() == online.height and online["CATEGORY_NM"].null_count() == 0
    return tv.rows(), online.rows()


if __name__ == "__main__":
    tv, online = anchors()
    cases = reference_cases()
    payload = json.dumps(dict(tv=tv, online=online, cases=cases), ensure_ascii=False, separators=(",", ":"))
    packed = base64.b64encode(gzip.compress(payload.encode(), mtime=0)).decode("ascii")
    template = Path(__file__).with_name("homeshop_plan_references.html").read_text("utf-8")
    OUTPUT.write_text(template.replace("__DATA__", packed), encoding="utf-8")
    print(f"{len(tv):,} TV airings, {len(online):,} online category-days, {len(cases)} sourced references")
