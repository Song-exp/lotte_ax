"""Build company and calendar-year coverage pages from the collected Parquets."""

import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq

from build_public_collection_html import COMPANIES


FIELDS = [
    ["원천 관측행", "행", "원천 JSONL에서 추출한 기록 수. 같은 원문 안의 상품·지표를 각각 셀 수 있다."],
    ["편성 상품행", "행", "출처·업체·채널·표시 시각·상품 키·가격이 같은 관측을 하나로 묶은 수."],
    ["편성 관측일", "일", "적어도 한 개의 편성 상품을 확인한 서로 다른 날짜 수."],
    ["방송 회차", "회", "공개 편성 또는 회차 발표를 통해 외부 방송 키를 부여한 프로그램 수."],
    ["방송 식별일", "일", "방송 테이블에 프로그램 키와 방송일이 함께 적재된 서로 다른 날짜 수."],
    ["양수 거래액 추정행", "행", "제3자가 추정한 방송 전체 또는 개별 상품 구간의 거래액이 양수인 행 수."],
    ["발표 실적 회차", "회", "방송사·공급사가 주문 건수·주문액·매출·수량 등 성과를 발표한 회차 수."],
]


def scope_entries(root: Path) -> list:
    root = Path(root)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    start, end = map(date.fromisoformat, summary["period"])
    years = range(start.year, end.year + 1)
    counts = defaultdict(Counter)
    dates = defaultdict(lambda: defaultdict(set))
    broadcast_company = {}

    def read_columns(relative_path, columns):
        table = pq.read_table(root / relative_path, columns=columns)
        return zip(*(table.column(field).to_pylist() for field in columns), strict=True)

    def count(company, day, measure, day_measure=None):
        for group in (company, day.year):
            counts[group][measure] += 1
            if day_measure:
                dates[group][day_measure].add(day)

    for company, day, program_id in read_columns(
        "source_links.parquet", ["company", "date", "BD_PRGM_ID"]
    ):
        count(company, day, "원천 관측행")
        if program_id is not None:
            if broadcast_company.setdefault(program_id, company) != company:
                raise ValueError(f"한 방송 키가 두 업체에 연결됨: {program_id}")

    for company, day in read_columns("schedule_offers.parquet", ["company", "schedule_date"]):
        count(company, day, "편성 상품행", "편성 관측일")

    for program_id, day in read_columns("data/broadcasts.parquet", ["BD_PRGM_ID", "BD_DATE"]):
        count(broadcast_company[program_id], day, "방송 회차", "방송 식별일")

    positive_dates = []
    for company, clock, quality in read_columns(
        "broadcast_sales_estimates.parquet", ["company", "broadcast_start", "quality"]
    ):
        if quality == "positive_estimate":
            day = date.fromisoformat(clock[:10])
            count(company, day, "양수 거래액 추정행")
            positive_dates.append(day)

    for company, day in read_columns("reported_episode_results.parquet", ["company", "date"]):
        count(company, day, "발표 실적 회차")

    def observations(group):
        return {
            label: len(dates[group][label]) if unit == "일" else counts[group][label]
            for label, unit, _ in FIELDS
        }

    companies = [{"업체": name, **observations(name)} for name in COMPANIES]
    annual = []
    for year in years:
        first = max(start, date(year, 1, 1))
        last = min(end, date(year, 12, 31))
        annual.append({
            "연도": year, "대상 기간": f"{first:%m.%d} ~ {last:%m.%d}",
            "대상 달력일": (last - first).days + 1, **observations(year),
        })

    sources = ("source_links.parquet · schedule_offers.parquet · data/broadcasts.parquet · "
               "broadcast_sales_estimates.parquet · reported_episode_results.parquet")
    program_days = sum(row["방송 식별일"] for row in annual)
    offer_days = sum(row["편성 관측일"] for row in annual)
    shared_days = sum(len(dates[year]["방송 식별일"] & dates[year]["편성 관측일"]) for year in years)
    calendar_days = (end - start).days + 1
    window = f"{min(positive_dates):%Y.%m.%d}~{max(positive_dates):%Y.%m.%d}"
    return [
        dict(
            key="companies", group="수집 범위", title="업체별 수집 범위", grain="업체 한 곳",
            source=sources, schema=FIELDS, schema_note="업체별 표에서 사용하는 지표와 집계 단위",
            row_count=len(companies), metric_label="수집 업체",
            metrics=[["원천 관측행", sum(r["원천 관측행"] for r in companies)],
                     ["방송 회차", sum(r["방송 회차"] for r in companies)],
                     ["발표 실적 회차", sum(r["발표 실적 회차"] for r in companies)]],
            summary="업체별 공개 자료에서 확보한 편성, 회차, 거래액 추정치와 발표 실적의 범위를 비교한다.",
            columns=list(companies[0]), rows=companies, table_title="업체별 관측 건수와 확인한 날짜",
            table_note="날짜는 업체 안에서 중복을 제거했다. 여러 업체가 같은 날에 방송할 수 있어 일수를 단순 합산하면 중복된다.",
            filters=["업체"], search_hint="업체명 검색", chart=["업체", "원천 관측행", "업체별 원천 관측행"],
            checks=[
                ["업체 확인", "방송 키를 출처 연결표의 업체에 대응시킨 뒤 프로그램 단위로 한 번만 집계했다. "
                 "회사별로 공개된 편성표, 발표, 공식 뉴스룸, 소셜 게시물의 종류와 양이 다르다."],
                ["수치의 범위", "편성 상품행은 출처에서 본 상품, 방송 회차는 외부 키로 묶은 방송이다. "
                 "숫자 0은 이 수집에서 해당 자료를 확보한 건수가 0이라는 뜻이다."],
                ["공개 실적", "회차 발표의 기간·단위에는 방송 전체와 첫 30분처럼 서로 다른 집계 구간이 있다. "
                 "회사의 재무제표와 행사 전체 실적은 각각 자료원에서 살펴볼 수 있다."],
            ],
        ),
        dict(
            key="years", group="수집 범위", title="연도별 수집 범위", grain="수집 기간에 포함된 한 해",
            source=sources, schema=[["대상 달력일", "일", "해당 연도와 전체 수집 기간이 겹치는 날짜 수."], *FIELDS],
            schema_note="연도별 표의 달력일·관측일·방송 식별일 기준",
            row_count=len(annual), metric_label="수집 연도",
            metrics=[["대상 달력일", calendar_days], ["편성 관측일", offer_days], ["방송 식별일", program_days]],
            summary=f"{start:%Y.%m.%d}~{end:%Y.%m.%d} 동안 편성 상품이 확인된 날짜와 프로그램 단위로 식별한 날짜를 센다.",
            columns=list(annual[0]), rows=annual, table_title="연도별 유효 기간과 자료량",
            table_note="원천 기록은 각 자료의 관측일, 프로그램과 회차 실적은 방송일, 거래액 추정행은 방송 시작일을 기준으로 집계했다.",
            filters=["연도"], search_hint="연도 검색", chart=["연도", "편성 관측일", "연도별 편성 상품 확인 일수"],
            checks=[
                ["날짜가 말하는 범위", f"8개사 전체에서 한 상품이라도 편성 정보가 있는 날은 {offer_days:,}일, "
                 f"정규 방송 키가 있는 날은 {program_days:,}일이다. 두 집계가 겹친 날은 {shared_days:,}일이다. "
                 f"편성 상품 기록 없이 회차를 식별한 날도 {program_days-shared_days:,}일 있다."],
                ["양수 추정값의 관측 기간", f"{window}에만 양수 거래액 추정행이 있다. "
                 "쿠폰과 취소를 반영하지 않는 제공사 추정치이며, 앞선 연도의 일별 실매출을 추정하는 근거로 사용할 수 없다."],
                ["방송 키를 붙이는 기준", "분 단위 편성 정보 또는 특정 회차를 식별하는 발표가 있어야 프로그램으로 등록했다. "
                 "블로그의 정각 단위 표시는 상품 관측에 포함했다."],
            ],
        ),
    ]
