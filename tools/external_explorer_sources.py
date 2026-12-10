"""Summarize public source observations and their derived files for the offline explorer."""

import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq

from build_public_collection_html import SOURCES


CONTEXT = {
    "schedule_archive": "한 행은 방송 채널과 시각에 표시된 상품 한 건이다. 표시가격은 원 단위이며 판매 수량은 알려주지 않는다.",
    "schedule_recent": "월별 JSON의 하루 배열에서 편성 상품 한 건을 읽었다. 같은 방송에 여러 상품이 있을 수 있다.",
    "ayaan_schedule": "블로그 글에 기재된 상품과 게시 시각이다. 정각으로 묶인 시각은 정확한 개별 방송의 시작 분을 보장하지 않는다.",
    "ayaan_developer_schedule": "카테고리별 글에서 확인한 편성 상품과 표시가격이다. 기재 시각은 정각으로 묶인 경우가 있다.",
    "mr_gicheon_schedule": "카테고리별 글에 나타난 편성 상품이다. 다른 편성 출처가 같은 방송의 상품을 다시 관측할 수 있다.",
    "hmall_rank_schedule": "공개 랭킹 페이지에 오른 상품 한 건이다. 순위와 구매지수의 원래 표기를 보존했다. 구매지수에서 주문 건수를 계산하지 않았다.",
    "hsmoa_products": "과거 방송 시각과 페이지 조회 시점의 표시가격·평점·후기 수가 함께 있다. 값의 기준일은 broadcast_start와 snapshot_date에서 각각 확인한다.",
    "recent_reported_sales": "제3자가 공개 웹페이지 정보를 이용해 추정한 방송 또는 방송 내 상품 구간의 원 단위 거래액이다. 쿠폰과 취소는 반영되지 않는다. 원값 0과 음수의 의미는 확인되지 않아 분석용 금액은 NULL이다. 원문 보고서와 스냅숏을 함께 기록했다.",
    "home": "방송 회차, 프로모션, 상품 카탈로그가 함께 있다. 방송 예고와 방영 후 발표 실적은 broadcast_status와 notes에서 구분한다. 카탈로그의 FOB 가격은 미 달러다.",
    "sales_episodes": "방송사·공급사가 발표한 실적과 독립 분석업체의 추정 회차를 source_type으로 구분한다. 주문액·매출은 원, 판매 수량은 개·대·세트 등 원문 단위를 따른다. metric_period는 집계한 방송 구간이다.",
    "commerce": "공식 자료에서 확인한 행사 한 건이다. date는 기사 기록일이며 행사 시작·종료일은 promo_start와 promo_end를 따른다.",
    "commerce_extra": "쿠팡·네이버의 추가 행사 기록이다. 날짜가 공개되지 않은 필드는 비워 두었다.",
    "commerce_public_offers": "한 행은 11번가가 기사에 표시한 상품 광고가격 한 건이다. price_qualifier에 정확한 표시액·가격대·시작가를 구분해 보존했다.",
    "commerce_coupon_terms": "쿠폰의 할인액과 최소 구매액은 원 단위다. 한 행사에서 구매 조건이 다르면 여러 행이 생긴다.",
    "commerce_campaign_metrics": "발표일과 집계 기간을 별도 기록했다. KRW는 원, people은 명, views는 조회 수, transactions는 거래 건수다. qualifier에 하한 등의 발표 조건이 남아 있다.",
    "commerce_press_index": "기사 한 편을 나타내는 검색 색인이다. 같은 원문에서 추출한 개별 행사·상품·성과 행은 다른 파일에도 있다.",
    "financial": "기업·사업부·채널의 회계 기간별 실적이다. value와 unit을 함께 읽어야 하며 KRW는 원, USD는 미 달러다. 분기·누적·연간과 전체·하위 채널은 범위가 겹칠 수 있다.",
    "youtube": "공식 채널의 영상 게시 기록이다. 확인 경로는 직접 조회 또는 검색 색인이다. 영상 한 건이 해당 날짜의 방문 수나 구매 건수를 의미하지 않는다.",
    "instagram": "쿠팡 공식 계정에서 확인한 게시물 한 건이다. 발견 경로와 원문 주소를 각각 기록했다.",
    "social_events": "공식 행사 페이지와 인스타그램 게시물이다. 당첨 예정 인원, 경품 액면가, 조회 시점의 SNS 반응을 원문 단위로 남겼다.",
}

DERIVED = {
    "source_links.parquet": ("관측행과 외부 키 연결", "한 행은 JSONL 파일 한 행과 대응한다. source_file과 1부터 시작하는 source_line이 원천 위치다."),
    "schedule_offers.parquet": ("출처별 편성 상품", "편성 원천 7곳의 상품 관측을 출처·업체·채널·시각·상품·가격 기준으로 중복 제거했다."),
    "broadcast_sales_estimates.parquet": ("방송 거래액 추정치와 편성 키", "추정 원행과 같은 수의 행을 유지한다. quality로 금액의 상태를, link_method로 방송·상품 연결 수준을 구분한다."),
    "reported_episode_results.parquet": ("발표된 방송 회차 실적", "home과 sales_episodes에서 방송사·공급사 발표 수량 또는 금액이 있는 회차를 모았다. 발표 범위·단위를 함께 보존한다."),
}

# JSONL fields can vary by observation. This dictionary describes observed keys; the set and
# types for each file below are computed across all rows, independently of the three samples.
FIELD_LABELS = {
    "company": "업체명", "date": "관측 기준일", "title": "원문 제목", "notes": "집계·관측 시 유의사항",
    "source_url": "관측을 추출한 원문 또는 스냅숏 URL", "source_type": "출처 유형",
    "upstream_report_url": "거래액을 추정한 제공사의 방송 보고서 URL", "date_source_url": "방송일 근거 URL",
    "source_file": "원천 JSONL 파일명", "source_line": "원천 JSONL 파일의 줄 번호 (1부터 시작)",
    "account": "공식 계정", "channel_id": "유튜브 채널 ID", "channel_name": "유튜브 채널명",
    "native_channel": "수집 자료에서 구분한 세부 채널", "source_native_channel": "원문 채널 표기",
    "source_channel": "제공 자료의 채널 구분", "source_published_at": "원문 게시 시각",
    "published_date": "공시·발표일", "catalog_registered_at": "상품 카탈로그 등록 일시",
    "category_name": "카탈로그 분류명", "brand": "브랜드", "source_product_id": "원문 상품 식별자",
    "hsmoa_product_id": "홈쇼핑모아 상품 식별자", "product_url": "상품 페이지 URL", "product_name": "상품명",
    "program_name": "방송 프로그램명", "item_name": "분석 대상 상품명", "broadcast_start": "방송 시작 일시",
    "broadcast_end": "방송 종료 일시", "broadcast_status": "편성 발표·방영 확인 구분",
    "medium": "방송 매체", "live_flag": "원문 생방송 구분", "time_precision": "원문 시각 정밀도",
    "schedule_text": "원문 방송 시각 표기", "snapshot_date": "페이지를 관측한 날짜",
    "current_rating": "조회 시점 상품 평점", "current_review_count": "조회 시점 상품 후기 수",
    "current_display_price_krw": "조회 시점 표시가격 (원)", "listed_price_krw": "편성 출처의 표시가격 (원)",
    "price_text": "원문 가격 표기", "price_qualifier": "표시액·시작가·가격대 구분",
    "discount_rate_pct": "할인율 (%)", "advertised_amount_krw": "기사에 표시한 상품 금액 (원)",
    "advertised_price_krw": "발표된 표시가격 (원)", "advertised_discount_pct": "기사에 표시한 할인율 (%)",
    "fob_price_usd": "상품 카탈로그의 FOB 가격 표기 (미 달러)", "offer_price_krw": "특정 행사 상품 가격 (원)",
    "offer_date": "해당 상품 행사가 표시된 날짜", "offer_details": "기사의 가격 표기 근거",
    "gift_choices": "선택할 수 있는 사은품 목록", "gift_name": "사은품·경품명", "gift_quantity": "사은품 수량",
    "min_order_count": "혜택에 필요한 최소 주문 횟수", "min_order_value_krw": "혜택에 필요한 최소 주문액 (원)",
    "minimum_purchase_krw": "쿠폰 최소 구매액 (원)", "coupon_fixed_krw": "쿠폰 정액 할인액 (원)",
    "conditions": "쿠폰 적용 조건", "benefit_start": "혜택 시작일", "benefit_end_inclusive": "혜택 종료일 (당일 포함)",
    "promo_name": "행사명", "promo_start": "행사 시작일", "promo_end": "행사 종료일",
    "start_date": "적용 시작일", "end_date_inclusive": "적용 종료일 (당일 포함)",
    "planned_prize_winners": "당첨 예정 인원", "prize_face_value_krw": "경품 액면가 (원)",
    "displayed_comments": "원문에 표시된 댓글 수", "displayed_likes": "원문에 표시된 좋아요 수",
    "engagement_observed_date": "SNS 반응 관측일", "observation_kind": "상품·행사·방송 등 관측 유형",
    "date_type": "기록일 종류", "retrieval_method": "근거 확인 경로", "discovery_url": "원문을 발견한 페이지",
    "index_url": "기사 목록 URL", "scope": "집계 대상 기업·채널·상품 범위", "metric": "지표명",
    "unit": "발표 단위", "currency": "통화", "value": "발표 지표 값", "qualifier": "근삿값·하한 등 발표 조건",
    "period_start": "실적 집계 시작일", "period_end": "실적 집계 종료일", "metric_period": "회차 실적 집계 구간",
    "reported_order_amount_krw": "발표 주문액 (원)", "reported_order_amount_band_krw": "발표 주문액 구간 (원)",
    "reported_order_count": "발표 주문 건수", "reported_sales_krw": "발표 매출액 (원)", "reported_unit": "발표 수량 단위",
    "reported_units": "발표 판매 수량", "reported_target_achievement_pct": "발표 목표 달성률 (%)",
    "reported_pv_lower_bound_exclusive": "발표 페이지뷰의 하한 (해당 수 초과)",
    "reported_count_qualifier": "주문 건수의 발표 조건", "reported_amount_qualifier": "주문액의 발표 조건",
    "reported_sales_qualifier": "매출액의 발표 조건", "reported_units_qualifier": "판매 수량의 발표 조건",
    "estimated_sales_krw": "외부 분석업체의 추정 매출 (원)", "estimated_sales_qualifier": "추정 금액 표기 조건",
    "quality": "양수 추정 또는 의미 미확인 원값 상태", "source_sales_amt": "스냅숏에 기록된 거래액 추정 원값 (원)",
    "estimated_gross_transaction_value_krw": "분석용 추정 거래액 (원), 양수만 수록",
    "source_day": "원본 배열의 일자 키", "source_row": "원본 날짜 배열 안의 인덱스 (0부터 시작)",
    "source_segment_type": "제공사의 상품 구간 유형", "source_item_start_hhmm": "원문 상품 구간 시작 시각",
    "source_item_end_hhmm": "원문 상품 구간 종료 시각", "source_broadcast_end_hhmm": "원문 방송 종료 시각",
    "source_purchase_index_display": "원문에 표시된 구매지수", "source_rank": "원문 순위",
    "BD_PRGM_ID": "외부용 방송 식별자", "GOODS_CODE": "외부용 상품 식별자", "PROMO_CODE": "외부용 행사 식별자",
    "identity_basis": "상품 키 생성에 사용한 식별 기준", "identity_value": "식별 기준에 해당하는 실제 값",
    "schedule_date": "편성표 방송일", "posted_start": "편성표의 방송 시작 표기", "precision": "편성 시각의 정밀도",
    "link_method": "편성 연결 방법·결과", "item_start_hhmm": "상품 구간 시작 시각", "item_end_hhmm": "상품 구간 종료 시각",
    "report_url": "제공사 방송 분석 보고서 URL",
}
JSON_TYPES = {
    str: "string", bool: "boolean", float: "number", int: "integer", type(None): "null",
    list: "array", dict: "object",
}


def _sample_class(name, row):
    """Favor samples which illustrate unlike metrics, measurement methods or channels."""
    if name == "financial":
        return "달러" if row["unit"] == "USD" else (
            "공시" if row["source_type"] == "regulatory_filing" else "원화 실적"
        )
    if name == "sales_episodes":
        if row.get("estimated_sales_krw") is not None:
            return "추정"
        return "발표 주문액" if row.get("reported_order_amount_krw") is not None else "기타 발표"
    field = {
        "recent_reported_sales": "quality",
        "home": "observation_kind",
        "commerce_campaign_metrics": "unit",
        "commerce_public_offers": "price_qualifier",
        "youtube": "retrieval_method",
        "social_events": "source_type",
    }.get(name, "company")
    return row[field]


def build_sources(root: Path) -> dict:
    """Profile source_url and date as recorded and preserve three complete, traceable rows."""
    root = Path(root)
    families = []
    all_urls = set()
    all_companies = Counter()
    if set(SOURCES) != {p.stem for p in root.glob("*.jsonl")}:
        raise ValueError("원천 JSONL 파일과 자료원 목록이 다릅니다.")
    for name, (group, label, method) in SOURCES.items():
        urls = set()
        companies = Counter()
        first_rows = []
        by_class = {}
        types = defaultdict(set)
        first = last = None
        with (root / f"{name}.jsonl").open(encoding="utf-8-sig") as source:
            for line, text in enumerate(source, 1):
                row = json.loads(text)
                for field, value in row.items():
                    types[field].add(JSON_TYPES[type(value)])
                date = row["date"]
                first = min(date, first) if first is not None else date
                last = max(date, last) if last is not None else date
                urls.add(row["source_url"])
                company = "GS SHOP" if row["company"] == "GS샵" else row["company"]
                companies[company] += 1
                if len(first_rows) < 3:
                    first_rows.append((line, row))
                if len(by_class) < 3:
                    by_class.setdefault(_sample_class(name, row), (line, row))
        # For single-company or single-type sources, use distinct original lines as the fallback.
        samples = dict([*by_class.values(), *first_rows])
        families.append({
            "id": name, "label": label, "group": group, "method": method, "context": CONTEXT[name],
            "file": f"{name}.jsonl", "rows": sum(companies.values()), "urls": len(urls),
            "period": [first, last], "companies": dict(companies),
            "examples": [{"line": i, "record": samples[i]} for i in list(samples)[:3]],
            "schema": [[key, " | ".join(sorted(values)), FIELD_LABELS[key]] for key, values in types.items()],
        })
        all_urls.update(urls)
        all_companies.update(companies)
    derived = [
        {"file": file, "label": label, "context": context, "rows": pq.read_metadata(root / file).num_rows}
        for file, (label, context) in DERIVED.items()
    ]
    return {
        "rows": sum(all_companies.values()), "urls": len(all_urls), "companies": dict(all_companies),
        "period": [min(f["period"][0] for f in families), max(f["period"][1] for f in families)],
        "families": families, "derived": derived,
    }


def _company_counts(counts):
    return [{"업체": c, "행 수": n} for c, n in sorted(counts.items(), key=lambda item: -item[1])]


def _source_page(family):
    name = family["id"]
    samples = [{"파일 행": item["line"], **item["record"]} for item in family["examples"]]
    sample_fields = dict.fromkeys(key for sample in samples for key in sample)
    lead_fields = ["파일 행", "company", "date", "source_url", "upstream_report_url"]
    sample_columns = [f for f in lead_fields if f in sample_fields] + [
        f for f in sample_fields if f not in lead_fields
    ]
    report_anchor = {
        "거래액 추정": "estimation", "홈쇼핑 발표": "evidence", "공시·IR": "evidence",
    }.get(family["group"], "manifest")
    rows = _company_counts(family["companies"])
    return dict(
        key="source_" + name, group="수집 원천", title=family["label"], grain=family["method"],
        source=family["file"], summary=family["context"], schema=family["schema"],
        schema_note="파일 전체에 등장하는 키와 실제 JSON 값의 타입. 행의 종류에 따라 일부 키가 생략된다.",
        row_count=family["rows"], metric_label="원천 관측행",
        metrics=[["고유 원천 URL", family["urls"]], ["업체 수", len(rows)], ["관측된 키", len(family["schema"])]],
        columns=["업체", "행 수"], rows=rows, table_title="업체별 관측행",
        table_note="파일 전체를 업체별로 집계했다. 실제 레코드와 원문 URL은 원본 행 미리보기에서 볼 수 있다.",
        filters=["업체"], checks=[["수집 기간", " ~ ".join(family["period"]) + " · 원천 date 기준"],
                                ["수치 해석", family["context"]]],
        preview=dict(columns=sample_columns, rows=samples, table_title="실제 수집 원행",
                     table_note="원천 파일에서 발췌한 3개 행과 해당 행에 등장한 모든 필드. 파일 행 번호는 1부터 시작한다.",
                     filters=[]),
        links=[["JSONL 원천 파일", family["file"]], ["수집 근거 보고서", "수집절차_근거보고서.html#" + report_anchor]],
    )


def _derived_page(root, descriptor):
    file = descriptor["file"]
    table = pq.read_table(root / file)
    schema = [[col.name, str(col.type), FIELD_LABELS[col.name]] for col in table.schema]
    size = min(8, table.num_rows)
    offsets = [i * (table.num_rows - 1) // max(1, size - 1) for i in range(size)]
    # Arrow's date types are serialized explicitly so callers can use a strict JSON encoder.
    samples = [{"파일 행": index + 1, **{k: v.isoformat() if isinstance(v, date) else v for k, v in row.items()}}
               for index, row in zip(offsets, table.take(offsets).to_pylist())]
    counts = {r["values"]: r["counts"] for r in table["company"].value_counts().to_pylist()}
    stem = Path(file).stem
    report_anchor = {"broadcast_sales_estimates": "estimation", "reported_episode_results": "evidence",
                     "schedule_offers": "coverage", "source_links": "method"}[stem]
    priority = ["company", "date", "schedule_date", "source_url", "report_url"]
    sample_columns = ["파일 행", *[k for k in priority if k in table.column_names],
                      *[k for k in table.column_names if k not in priority]]
    return dict(
        key="derived_" + stem, group="보조 가공표", title=descriptor["label"], source=file,
        grain=descriptor["context"], summary="공개 원천에서 생성한 별도 가공표. 내부와 동일한 20개 테이블의 건수와 분리해 집계했다.",
        schema=schema, schema_note="Parquet에 저장된 전체 필드와 Arrow 타입",
        row_count=table.num_rows, metric_label="가공표 행", metrics=[["업체 수", len(counts)], ["컬럼 수", len(schema)]],
        rows=_company_counts(counts), columns=["업체", "행 수"], table_title="업체별 가공표 행 수",
        table_note="전체 가공표를 업체별로 집계했다. 업체는 가공 단계의 표준 명칭을 따른다.", filters=["업체"],
        checks=[["계산·연결 기준", descriptor["context"]], ["원문 추적", "실제 행의 source_url에서 추출 근거를 확인할 수 있다."]],
        preview=dict(columns=sample_columns, rows=samples, table_title="가공표 실제 행",
                     table_note=f"파일 순서에서 일정한 간격으로 선택한 {size}행의 전체 컬럼. 파일 행 번호는 1부터 시작한다.",
                     filters=[]),
        links=[["Parquet 가공표", file], ["수집 근거 보고서", "수집절차_근거보고서.html#" + report_anchor]],
    )


def source_entries(root: Path, sources: dict) -> list:
    """Build one navigable inventory and detail pages for all raw and derived sources."""
    pages = [_source_page(f) for f in sources["families"]]
    pages.extend(_derived_page(Path(root), desc) for desc in sources["derived"])
    inventory = []
    for f in sources["families"]:
        inventory.append({"자료명": f["label"], "유형": "원천 JSONL", "자료군": f["group"], "행 수": f["rows"],
                          "고유 원천 URL": f["urls"], "관측 시작": f["period"][0], "관측 종료": f["period"][1],
                          "파일": f["file"]})
    for desc in sources["derived"]:
        inventory.append({"자료명": desc["label"], "유형": "보조 Parquet", "자료군": "가공표", "행 수": desc["rows"],
                          "고유 원천 URL": None, "관측 시작": None, "관측 종료": None, "파일": desc["file"]})
    index = dict(
        key="sources", group="수집 자료", title="수집 원천과 가공표", source="공개 수집 파일",
        grain="자료원 파일 한 개", schema=[], schema_note="아래 목록의 자료명을 선택하면 전체 필드와 실제 수집 행을 확인할 수 있다.",
        summary="원천 JSONL과 파생 Parquet를 함께 정리했다. 가공표는 이미 센 원천을 재구성하므로 전체 관측행 수에 더하지 않는다.",
        row_count=sources["rows"], metric_label="원천 관측행", metrics=[["고유 원천 URL", sources["urls"]],
                      ["원천 파일", len(sources["families"])], ["보조 가공표", len(sources["derived"])]],
        columns=list(inventory[0]), rows=inventory, filters=["유형", "자료군"],
        table_title="수집 자료 파일 목록", table_note="자료명을 선택하면 업체별 집계, 실제 값, 파일과 원문 링크를 확인할 수 있다.",
        navigation_column="자료명", routes={page["title"]: page["key"] for page in pages}, search_hint="자료명, 업체명 또는 파일명",
        checks=[["관측 기간", " ~ ".join(sources["period"]) + " · 원천 date의 최솟값과 최댓값"],
                ["URL 집계", "각 JSONL의 source_url을 중복 제거했다. 전체 URL 수는 파일 사이에 겹치는 주소까지 한 번만 센 값이다."]],
        links=[["전체 수집 절차와 수치 출처", "수집절차_근거보고서.html"], ["전체 원문 URL 조회", "수집절차_근거보고서.html#browse"]],
    )
    return [index, *pages]
