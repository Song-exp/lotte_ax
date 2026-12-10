"""Export curated offer evidence and a compact synthetic planning index for the dashboard."""

import base64
import gzip
import json
from datetime import datetime

import polars as pl

from build_homeshop_plan_references import DATA, PUBLIC, ROOT, reference_cases


DIST = ROOT / "dashboard/md-promo-site/dist"
COMPANIES = {
    "CJ온스타일": "CJ온스타일", "현대홈쇼핑": "현대홈쇼핑", "NS홈쇼핑": "NS홈쇼핑",
    "GS SHOP": "GS SHOP", "GS샵": "GS SHOP", "GS홈쇼핑": "GS SHOP", "GS마이샵": "GS SHOP",
}


def write_script(name, variable, payload):
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    (DIST / name).write_text(f"window.{variable} = {body};\n", encoding="utf-8")


def source_rows(name, wanted):
    with (PUBLIC / f"{name}.jsonl").open(encoding="utf-8-sig") as source:
        return {i: json.loads(line) for i, line in enumerate(source, 1) if i in wanted}


def verified_cases():
    selected = [
        (13959, 853, "변기클리너", "청소", "핸들·걸이·케이스 각 2개, 리필 16팩, 체험분 12개입 구성.",
         ["상품 구성"], ["생재방 여부", "쿠폰율", "체험분 가액"]),
        (12048, 17259, "차량용 방향탈취제", "차량용", "방송에서 구매하면 더블세트에 리필 5개 추가.",
         ["차량용 방향·탈취 용도"], ["생재방 여부", "쿠폰율"]),
        (9871, 5273, "탈취제 패밀리 구성", "탈취", "탈취제 300g 10개, 차량용 100g 2개와 쇼핑백, 방송 중 적립금 표기.",
         ["탈취 용도"], ["생재방 여부", "쿠폰율", "적립액"]),
    ]
    reports = source_rows("recent_reported_sales", {item[0] for item in selected})
    schedules = source_rows("schedule_recent", {item[1] for item in selected})
    for report_no, schedule_no, title, item, terms, differences, unknown in selected:
        report, schedule = reports[report_no], schedules[schedule_no]
        start = datetime.fromisoformat(schedule["broadcast_start"])
        end = datetime.fromisoformat(schedule["broadcast_end"])
        channel = schedule["native_channel"]
        if (report["native_channel"] != channel or report["broadcast_start"] != schedule["broadcast_start"]
                or report["source_broadcast_end_hhmm"] != end.strftime("%H:%M")
                or title.split()[0] not in report["item_name"]):
            raise ValueError(f"Competitor evidence no longer aligns: {report_no}, {schedule_no}")
        yield dict(company=schedule["company"], channel=channel, title=title, group="생활", item=item,
                   date=schedule["date"], start=start.strftime("%H:%M"), end=end.strftime("%H:%M"),
                   duration=round((end - start).total_seconds() / 60), price=schedule["listed_price_krw"],
                   terms=terms, surface="T커머스" if "플러스" in channel else "TV 본채널",
                   online=False, published_at=report.get("published_at"), differences=differences, unknown=unknown,
                   sources=[
                       dict(role="상품 구성 원문", file="recent_reported_sales.jsonl", row=report_no,
                            url=report["upstream_report_url"]),
                       dict(role="편성 원문", file="schedule_recent.jsonl", row=schedule_no, url=schedule["source_url"]),
                   ])


def export_cases():
    grouped = {}
    for case in verified_cases():
        grouped[(case["channel"], case["date"], case["start"], case["title"])] = case
    for case in reference_cases():
        company = next((name for alias, name in COMPANIES.items()
                        if alias in (case["company"] or case["channel"])), None)
        if not company:
            continue
        case["company"] = company
        case["sources"] = [dict(role=case.pop("evidence") + " 원문", url=case.pop("url"),
                                file=case.pop("source_file"), row=case.pop("source_row"))]
        key = (case["channel"], case["date"], case["start"], case["title"])
        if key not in grouped:
            grouped[key] = case
        elif case["sources"][0]["url"] not in {source["url"] for source in grouped[key]["sources"]}:
            grouped[key]["sources"].extend(case["sources"])
    return list(grouped.values())


def export_plan_index(source, products, benefits):
    # Plan lookup includes historical schedules even when the broadcast has no settlement row.
    tv = pl.read_parquet(source / "broadcasts.parquet").join(
        pl.read_parquet(source / "broadcast_products.parquet", columns=["BD_PRGM_ID", "GOODS_CODE", "EXPT_RUN_MTIME"]),
        on="BD_PRGM_ID", validate="1:1",
    ).join(
        products.select("GOODS_CODE", "GOODS_NAME", "MGROUP", "BASE_PRICE"), on="GOODS_CODE", validate="m:1",
    ).join(
        benefits, left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left", validate="m:1",
    )
    tv = tv.select("BD_PRGM_ID", "CHANNEL", "MGROUP", pl.col("BD_START_DT").dt.strftime("%Y-%m-%d %H:%M"),
                   "GOODS_CODE", "GOODS_NAME", "EXPT_RUN_MTIME", "LIVE_YN", "BASE_PRICE",
                   "PROMO_TYPE_CODE", "DC_SAVU_RATE", "MAX_DC_SAVU_AMT", "SEL_GIFT_NCNT")
    online = pl.read_parquet(source / "online_daily_traffic.parquet").join(
        benefits,
        left_on="ELIGIBLE_PROMO_CODE", right_on="PROMO_CODE", how="left", validate="m:1",
    ).select("CHANNEL", "MGROUP", pl.col("DATE").dt.strftime("%Y-%m-%d"), "PROMO_TYPE_CODE",
             "DC_SAVU_RATE", "MAX_DC_SAVU_AMT", "SEL_GIFT_NCNT")
    if tv["BD_PRGM_ID"].n_unique() != tv.height or online.select("CHANNEL", "MGROUP", "DATE").unique().height != online.height:
        raise ValueError("Duplicate planning keys")
    payload = json.dumps(dict(tv=tv.sort("BD_PRGM_ID").rows(), online=online.sort("CHANNEL", "MGROUP", "DATE").rows()),
                         ensure_ascii=False, separators=(",", ":")).encode()
    return base64.b64encode(gzip.compress(payload, mtime=0)).decode("ascii")


def export_replay(panel):
    replay = json.loads((DATA / "stage2_matched_replay.json").read_text("utf-8"))
    pair = next(channel for channel in replay["channels"] if channel["channel"] == "ONETV")["closest_scenario"]
    proposal, base = pair["treated_rows"][0], pair["control_rows"][0]
    ids = [proposal["BD_PRGM_ID"], base["BD_PRGM_ID"]]
    if ids != [195800, 196612] or pair["n_control"] != 1 or pair["n_treated"] != 1:
        raise ValueError("Review the ONETV demo before exporting a different matched pair")
    actual = panel.filter(pl.col("BD_PRGM_ID").is_in(ids)).select(
        "BD_PRGM_ID", "NET_SALE_AMT", "orders_net", "FEE_PSAL_AMT", "CONTB_TOT_COST_AMT", "PSAL_GOAL_AMT",
    )
    return dict(proposal=proposal, base=base, units=pair["units"], profit=pair["profit"],
                actual={row.pop("BD_PRGM_ID"): row for row in actual.to_dicts()})


def main():
    source = next((ROOT / "data/raw").glob("*/data"))
    products = pl.read_parquet(source / "products.parquet")
    benefits = pl.read_parquet(source / "promotion_benefits.parquet")
    panel = pl.read_parquet(DATA / "stage2_broadcast_panel.parquet")
    groups = dict(products.select("MGROUP", "CATEGORY_NM").drop_nulls().unique().sort("MGROUP").rows())
    write_script("plan-reference-data.js", "PLAN_REFERENCE_DATA",
                 dict(groups=groups, cases=export_cases(), replay=export_replay(panel)))
    write_script("plan-lookup-data.js", "PLAN_LOOKUP_DATA", export_plan_index(source, products, benefits))


if __name__ == "__main__":
    main()
