"""Reproduce the 296 matched competitor broadcast slots from the November 2026 snapshot."""

import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/external/public_202311_202610"
OUTPUT = ROOT / "data/processed/homeshop/타사_프로모션_편성후보"
BASENAME = "타사_프로모션_편성후보_296"
REPORT_PAGE = "타사_프로모션_296건_수집부터_결과까지.html"
REPORTS = "recent_reported_sales.jsonl"
SCHEDULES = "schedule_recent.jsonl"
COMPANIES = {"CJ온스타일", "GS SHOP", "GS샵", "현대홈쇼핑", "NS홈쇼핑"}

# The inclusion rules reproduce the original title search. Labels describe evidence,
# without interpreting a clipped regex match as a numeric coupon rate or amount.
RULES = [
    ("증정", "증정"), ("사은품", "사은품"), ("무료체험", "무료체험"), ("체험분", "체험분"),
    ("무이자", "무이자"), ("정률 쿠폰·적립·할인", r"[0-9]\s*%\s*(?:쿠폰|적립|할인)"),
    ("금액·수치 표기 쿠폰·적립금", r"(?:쿠폰|적립금)\s*[0-9]"),
    ("방송 한정 추가 구성 문구", r"방송(?:에서만|중).*?추가"),
    ("리필 추가", r"리필\s*[0-9]+개\s*추가"), ("할인쿠폰", "할인쿠폰"),
]


def report_end(start, hhmm):
    hour, minute = map(int, hhmm.split(":"))
    end = start.replace(hour=0, minute=0) + timedelta(hours=hour, minutes=minute)
    return end + timedelta(days=1) if end < start else end


def index_slots(filename):
    slots = defaultdict(list)
    with (INPUT / filename).open(encoding="utf-8-sig") as source:
        for line, raw in enumerate(source, 1):
            row = json.loads(raw)
            if row["company"] not in COMPANIES:
                continue
            start = datetime.fromisoformat(row["broadcast_start"])
            if filename == REPORTS:
                if not row.get("source_broadcast_end_hhmm"):
                    continue
                end = report_end(start, row["source_broadcast_end_hhmm"])
            else:
                if not row.get("broadcast_end"):
                    continue
                end = datetime.fromisoformat(row["broadcast_end"])
            slots[(row["native_channel"], start, end)].append((line, row))
    return slots


def normalize_title(title):
    return re.sub(r"\s+", "", title).casefold()


def candidates():
    reports = index_slots(REPORTS)
    schedules = index_slots(SCHEDULES)
    rows = []
    for (channel, start, end), report_group in reports.items():
        schedule_group = schedules.get((channel, start, end), [])
        if len(report_group) != 1 or len(schedule_group) != 1:
            continue
        report_line, report = report_group[0]
        schedule_line, schedule = schedule_group[0]
        name = report["item_name"] or ""
        tags = [label for label, pattern in RULES if re.search(pattern, name)]
        if not tags:
            continue
        rows.append({
            "후보_ID": f"R{report_line}-S{schedule_line}",
            "업체": schedule["company"], "세부채널": channel,
            "방송시작_KST": start, "방송종료_KST": end,
            "방송길이_분": int((end - start).total_seconds() / 60),
            "라방바_상품명": name, "편성표_상품명": schedule["product_name"],
            "혜택_검색항목": " / ".join(tags),
            "상품명_대조": "공백·대소문자 정리 후 일치"
            if normalize_title(name) == normalize_title(schedule["product_name"]) else "원문 대조 필요",
            "편성표_표시가_원": schedule.get("listed_price_krw"),
            "라방바_편성유형": report.get("source_segment_type"),
            "라방바_JSONL_행": report_line, "편성표_JSONL_행": schedule_line,
            "라방바_보고서_URL": report["upstream_report_url"],
            "편성표_상품_URL": schedule.get("product_url"),
            "라방바_아카이브_URL": report["source_url"],
            "라방바_날짜키": report["source_day"], "라방바_배열인덱스": report["source_row"],
            "편성표_아카이브_URL": schedule["source_url"],
            "편성표_날짜키": schedule["source_day"], "편성표_배열인덱스": schedule["source_row"],
        })
    return (
        pl.DataFrame(rows, infer_schema_length=None)
        .with_columns(pl.col("방송시작_KST", "방송종료_KST").dt.convert_time_zone("Asia/Seoul"))
        .sort("방송시작_KST", "세부채널", "후보_ID")
    )


if __name__ == "__main__":
    data = candidates()
    if data.height != 296 or data["후보_ID"].n_unique() != data.height:
        raise ValueError("Input files differ from the 296-slot snapshot; check the archive version")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data.write_parquet(OUTPUT / (BASENAME + ".parquet"))
    data.write_csv(OUTPUT / (BASENAME + ".csv"), include_bom=True, datetime_format="%Y-%m-%dT%H:%M:%S%:z")
    template = Path(__file__).with_name("homeshop_offer_provenance.html").read_text(encoding="utf-8")
    records = json.dumps(data.to_dicts(), ensure_ascii=False, default=lambda dt: dt.isoformat())
    (OUTPUT / REPORT_PAGE).write_text(template.replace("{{CANDIDATE_DATA}}", records.replace("<", "\\u003c")), encoding="utf-8")
    print(f"{data.height} candidate slots written to {OUTPUT}")
