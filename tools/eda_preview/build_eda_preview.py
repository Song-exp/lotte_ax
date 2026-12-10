"""Build the local EDA preview: python -m tools.eda_preview.build_eda_preview."""

import json
import math
from pathlib import Path

import polars as pl
from openpyxl import load_workbook

from src.promo_types import load_promos


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data/raw_convenience"
PROCESSED = ROOT / "data/processed"
EDA = PROCESSED / "causal_eda"

FIELDS = {
    "item": "상품 식별 키", "date": "판매일", "month": "집계 월",
    "units": "순판매수량. 반품을 상계하며 무료분이 포함될 수 있음",
    "revenue": "POS 순매출 (원)", "n_stores": "해당 품목이 판매된 점포 수",
    "n_tx": "해당 품목의 거래 수", "ITEM_CD": "상품 코드 · POS와 연결",
    "ITEM_NM": "상품명", "ITEM_LRDV_NM": "상품 대분류명", "ITEM_MDDV_NM": "상품 중분류명",
    "ITEM_SMDV_NM": "상품 소분류명", "ST_YMD": "상품 정보 기준일",
    "ST_CPM_AMT": "원가 필드", "ST_SLEM_AMT": "매가 필드", "STR_CD": "점포 코드",
    "BUSI_YMD": "영업일자", "POS_NO": "POS 번호", "DEAL_NO": "거래 번호",
    "ODR_YMD": "주문 일자", "ODR_TM": "주문 시각", "SAL_AMT": "판매 금액",
    "객단가": "한 거래 안 해당 상품 행의 단가",
    "arm": "분석용 행사 유형", "start": "블록 개시일", "end": "블록 종료일",
    "duration": "블록 지속 일수", "pure28": "첫 28일 동안 단일 분석 유형 유지 여부",
    "gap_before": "직전 무행사 간격 (일)", "gap_after": "다음 행사까지의 간격 (일)",
    "onset_id": "행사 블록 식별 키", "layer": "A 행사기간 · B 종료 후 분석 층",
    "step": "순차 적용한 적격 조건", "onsets": "해당 조건을 통과한 개시 사건 수",
    "items": "고유 상품 수", "days": "관측된 날짜 수", "rows": "행 수",
    "method": "대조군 구성 및 진단 가중 방식", "feature": "균형을 확인하는 사전 변수",
    "smd": "표준화 평균차", "reference_sd": "가중 전 기준 표준편차",
    "treated": "처치 집단 여부 또는 처치 건수", "controls": "대조 관측 수",
    "smd_status": "표준화 평균차 계산 상태", "control_ess_items": "품목 단위 대조군 유효표본크기",
    "treated_original": "공통 중분류 제한 적용 전 처치 사건 수",
    "max_abs_smd": "주요 사전 변수 4개의 최대 절대 SMD",
    "e": "행사 기준 상대 주차", "mean_log": "log(1+순판매수량)의 평균", "n": "관측 수",
    "sample": "사전 관측 표본 구성", "cohorts": "개시 코호트 수",
    "stable": "학습기간 판매주 비율이 80% 이상인 품목 여부",
    "train_wk_ratio": "1~9월 완전 ISO 주 중 순판매가 양수인 주의 비율",
    "annual_wk_ratio": "연간 판매주 비율. 학습기간 적격성 판단에서는 제외",
}


def parquet(name):
    return pl.read_parquet(EDA / f"{name}.parquet")


def records(frame):
    return [
        {key: ("∞" if value > 0 else "−∞") if isinstance(value, float) and math.isinf(value)
         else None if isinstance(value, float) and math.isnan(value) else value
         for key, value in row.items()}
        for row in frame.to_dicts()
    ]


def count_by(frame, field):
    return frame.group_by(field).len(name="rows").sort("rows", descending=True)


def dataset(key, group, title, source, grain, schema, row_count, table, table_title,
            checks, *, metrics=(), filters=(), chart=None, schema_note=None):
    return dict(key=key, group=group, title=title, source=source, grain=grain,
                schema=[(name, str(dtype), FIELDS.get(name, "")) for name, dtype in schema.items()],
                schema_note=schema_note, row_count=row_count, columns=table.columns,
                rows=records(table), table_title=table_title, checks=checks,
                metrics=list(metrics), filters=list(filters), chart=chart)


def build_payload():
    pos_path, = RAW.glob("pos_data*.parquet")
    pos = pl.scan_parquet(pos_path)
    pos_count = pos.select(pl.len()).collect().item()
    item_day = pl.read_parquet(PROCESSED / "item_day_sales.parquet")
    monthly = (item_day.with_columns(month=pl.col("date").dt.strftime("%Y-%m"))
               .group_by("month").agg(pl.col("date").n_unique().alias("days"),
                                      pl.col("item").n_unique().alias("items"),
                                      pl.col("units", "revenue").cast(pl.Float64).sum()).sort("month"))
    item_master = parquet("item_master")
    activity = parquet("item_activity")
    blocks = parquet("onsets")
    eligible = parquet("eligible_onsets")
    b5 = pl.read_parquet(PROCESSED / "b5_raw.parquet")
    promos = load_promos(PROCESSED / "b5_raw.parquet")
    arms = count_by(promos.with_columns(pl.col("arm").fill_null("분석 제외")), "arm")
    layer_counts = eligible.group_by("layer", "arm").agg(pl.len().alias("onsets"), pl.col("item").n_unique().alias("items")).sort("layer", "arm")
    flow = pl.read_csv(EDA / "eligibility_flow.csv").sort("layer", "arm", "step")
    balance = parquet("weighted_balance")
    overlap = parquet("overlap_summary")
    main_features = ["pre_log", "pre_trend", "log_price", "no_history"]
    max_smd = (balance.filter(pl.col("feature").is_in(main_features)).group_by("arm", "method")
               .agg(pl.col("smd").abs().max().alias("max_abs_smd")))
    balance_summary = overlap.join(max_smd, on=["arm", "method"]).select(
        "arm", "method", "treated", "treated_original", "controls", "control_ess_items", "max_abs_smd").sort("arm", "method")
    pre = parquet("extended_pre_curves").sort("arm", "sample", "treated", "e")
    scope = (
        ("기초 EDA", "Part A A0–A9 완료. 품목 연결과 판매 단위, 관측 범위, 가격 및 행사 기록 정합을 확인했습니다."),
        ("인과 설계", "Part B는 사전 추세·대조군 균형 진단까지 진행했습니다. 최종 비교 설계와 인과효과 추정은 진행 전입니다."),
        ("기간", "Part B 진단은 2025년 9월 30일까지입니다. 원천 및 POS 월별 기술 집계에는 연간 관측 범위가 포함됩니다."),
    )
    pos_checks = (
        ("거래와 수량 단위", "POS 한 행은 거래 안 상품 한 줄입니다. 취소·반품과 낱개·묶음 수량을 구분합니다."),
        ("점포 비교", "04는 균형 점포 패널을 사용합니다. 월별 표는 해당 규칙을 적용한 품목×일 판매 집계를 사용합니다."),
        ("결제수단", "POS에서 카드 사용과 청구할인 금액을 확인할 수 없습니다."),
    )
    entries = [
        dataset("pos", "원천 데이터", "POS 판매", pos_path.name, "한 거래 안 상품 한 줄",
                pos.collect_schema(), pos_count, monthly, "품목×일 집계에서 다시 합산한 월별 판매",
                pos_checks, metrics=[("관측 기간", "2025년"), ("POS 품목", item_master.height), ("달력 일수", 365)],
                chart=("month", "revenue", "월별 POS 순매출")),
        dataset("b5", "원천 데이터", "B5 행사 마스터", "B5_MNM_DATA.xlsx", "행사 기준이 등록된 상품 행",
                b5.schema, b5.height, arms, "정제 후 행사 유형별 등록 행",
                [("행사 정제", "날짜 역전과 테스트 행을 제외하고 관측 기간에 맞췄습니다. 한 품목에 여러 행사가 겹칠 수 있습니다."),
                 ("제공과 적용", "등록 행은 행사 제공 기록입니다. 결제수단 행사는 행사명 키워드로 분류합니다.")],
                metrics=[("기간 내 정제 행", promos.height)], chart=("arm", "rows", "행사 유형별 등록 행"),
                schema_note="스키마와 원천 행 수는 B5 엑셀을 변환한 b5_raw.parquet에서 읽었습니다."),
    ]
    csv_details = [
        ("b4", "B4 상품분류", "B4_ITEM_DV_INFO.csv", "상품 분류 매핑 행", "ITEM_LRDV_NM", "대분류별 등록 행",
         "POS 품목 분류의 기본 연결표로 사용합니다. 상품코드의 선행 0을 보존합니다."),
        ("a7", "A7 신상품 정보", "A7_NP_ITEM_INFO.csv", "기준일별 상품 정보 행", "ST_YMD", "등록 기준일별 행 수",
         "상품 가격의 보조 출처입니다. POS 전체 품목을 대표하기에는 연결 범위가 제한적입니다."),
        ("b3", "B3 온라인 주문", "B3_OLN_ODR_DLVR.csv", "온라인 주문·거래 연결 행", "ODR_YMD", "주문 월별 등록 행",
         "POS 매출 연결 비중이 약 0.24%로 확인되어 현재 인과 분석에서 제외했습니다."),
    ]
    for key, title, filename, grain, field, table_title, note in csv_details:
        frame = pl.scan_csv(RAW / filename, infer_schema=False)
        values = frame.select(field).collect()
        if key == "b3":
            values = values.select(pl.col(field).str.replace_all(r"[^0-9]", "").str.slice(0, 6).alias("month"))
            field = "month"
        entries.append(dataset(key, "원천 데이터", title, filename, grain, frame.collect_schema(),
                               values.height, count_by(values, field).sort(field), table_title,
                               [("EDA 해석", note)], schema_note="CSV 필드는 원본 표기를 보존하도록 문자열로 읽었습니다."))

    taxonomy_path, = RAW.glob("*상품분류체계.xlsx")
    workbook = load_workbook(taxonomy_path, read_only=True, data_only=True)
    header, *rows = workbook.active.values
    workbook.close()
    taxonomy = pl.DataFrame(rows, schema=list(header), orient="row", infer_schema_length=None).drop_nulls()
    entries.extend([
        dataset("taxonomy", "원천 데이터", "상품분류체계", taxonomy_path.name, "대·중·소분류 경로 한 줄",
                taxonomy.schema, len(rows), count_by(taxonomy, "상품대분류명"), "대분류별 분류 경로",
                [("용도", "분류 이름과 계층을 확인하는 참고표입니다. POS 상품코드 연결에는 B4를 사용합니다.")]),
        dataset("item_day", "분석 테이블", "품목×일 판매", "item_day_sales.parquet", "품목 × 판매일 · 점포 합산",
                item_day.schema, item_day.height, monthly, "월별 판매와 관측 범위", pos_checks,
                metrics=[("판매일", item_day["date"].n_unique()), ("품목", item_day["item"].n_unique())],
                chart=("month", "units", "월별 순판매수량")),
        dataset("item_master", "분석 테이블", "분석용 품목", "item_master.parquet · item_activity.parquet", "POS에서 관측된 품목 한 개",
                item_master.schema | activity.schema, item_master.height,
                item_master.join(activity, on="item").group_by("lrdv").agg(pl.len().alias("items"), pl.col("stable").sum().alias("stable_items")).sort("items", descending=True),
                "대분류별 분석 품목과 안정판매 품목", [("안정판매 기준", "학습기간의 완전 ISO 주 중 판매주 비율이 80% 이상인 품목입니다.")],
                metrics=[("학습기간 안정판매 품목", activity["stable"].sum()), ("연간 기준 품목", activity["annual_stable"].sum())]),
        dataset("blocks", "분석 테이블", "행사 블록", "onsets.parquet", "품목별 연속 또는 겹치는 행사 블록",
                blocks.schema, blocks.height, blocks.group_by("arm").agg(pl.len().alias("blocks"),
                       pl.col("duration").median().alias("median_days"), pl.col("pure28").sum().alias("pure28_blocks")).sort("blocks", descending=True),
                "블록 유형별 규모와 기간", [("블록 병합", "중복 및 바로 이어지는 행사를 합칩니다. 분석에서 제외하는 행사도 무행사 간격 계산에 포함됩니다.")],
                chart=("arm", "blocks", "유형별 행사 블록")),
        dataset("eligibility", "인과 설계 진단", "적격성 흐름", "eligibility_flow.csv · eligible_onsets.parquet", "분석 층 × 유형 × 적격 조건",
                flow.schema, flow.height, flow, "필터별 남은 개시 사건", [("층 A와 B", "A는 행사기간, B는 종료 후 구간까지 관측하는 후보입니다. 같은 사건이 두 층에 포함될 수 있습니다."),
                ("현재 범위", "적격 후보 수이며 최종 효과 추정 표본은 비교집단 설계에 따라 달라집니다.")],
                metrics=[("층 A 후보", layer_counts.filter(pl.col("layer") == "A")["onsets"].sum()),
                         ("층 B 후보", layer_counts.filter(pl.col("layer") == "B")["onsets"].sum())], filters=("layer", "arm", "step")),
        dataset("pre", "인과 설계 진단", "긴 사전 추세", "extended_pre_curves.parquet", "행사 유형 × 상대 주차 × 집단 × 사전 표본",
                pre.schema, pre.height, pre, "최대 12주 사전 판매 경로", [("관측과 이전 행사", "12주 관측 가능 표본과 이전 행사 없이 12주를 관측한 고정 표본을 구분합니다."),
                ("해석", "표본 구성도 함께 바뀝니다. 사전 추세 차이는 비교 설계를 점검하는 지표입니다.")], filters=("arm", "sample", "treated")),
        dataset("balance", "인과 설계 진단", "대조군 겹침·균형", "overlap_summary.parquet · weighted_balance.parquet", "행사 유형 × 대조군 구성 방식",
                overlap.schema | {"max_abs_smd": pl.Float64}, overlap.height, balance_summary, "처치 유지 · 대조 ESS · 최대 SMD",
                [("SMD", "사전 판매 수준·추세, 정상가, 행사 이력 없음의 최대 절대 표준화 평균차입니다."),
                 ("해석", "ATT 가중치는 사전 균형 진단에 사용했습니다. 개시일×중분류 안에는 불균형이 남아 있습니다.")], filters=("arm", "method")),
    ])
    checks = [
        ("대조군 커버리지", "control_pool.csv", "개시일×유형×층별 처리·대조 후보 수", "같은 중분류에 대조가 없는 사건과 대조 재사용을 확인합니다.", ("arm", "layer")),
        ("무행사 간격 민감도", "gap_sensitivity.csv", "사전 무행사 기간 × 유형", "14·28·56일 기준에 따라 남는 후보 사건 수를 확인합니다.", ("arm", "W")),
        ("결과 변수 분포", "outcome_distribution.csv", "행사 유형 × 집단", "사전 판매 0·음수 비율은 양수 판매 적격 필터에 영향을 받습니다.", ("arm", "treated")),
    ]
    for title, filename, grain, note, filters in checks:
        frame = pl.read_csv(EDA / filename)
        entries.append(dataset(Path(filename).stem, "인과 설계 진단", title, filename, grain, frame.schema,
                               frame.height, frame, title, [("EDA 해석", note)], filters=filters))

    overview_table = pl.DataFrame([{"dataset": d["title"], "source": d["source"], "rows": d["row_count"], "grain": d["grain"]} for d in entries])
    overview = dataset("overview", "프로젝트", "프로모션 데이터 개요", "2025 세븐일레븐 · 04 인과 EDA",
                       "원천 파일 및 분석 테이블", {}, len(entries), overview_table, "데이터 인벤토리", scope,
                       metrics=[("POS 거래 상품 행", pos_count), ("POS 품목", item_master.height), ("B5 등록 행", b5.height)])
    overview["trend"] = records(monthly.select("month", "revenue"))
    return [overview, *entries]


if __name__ == "__main__":
    payload = json.dumps(build_payload(), ensure_ascii=False, default=str, allow_nan=False).replace("<", "\\u003c")
    template = (HERE / "eda_preview_template.html").read_text(encoding="utf-8")
    output = PROCESSED / "eda-preview.html"
    output.write_text(template.replace("__EDA_PAYLOAD__", payload, 1), encoding="utf-8")
    print(output.relative_to(ROOT))
