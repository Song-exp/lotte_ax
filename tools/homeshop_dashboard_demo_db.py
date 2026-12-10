"""Export historical offer evidence and fixed-plan scenario forecasts to a local SQLite catalog."""

from argparse import ArgumentParser
from contextlib import closing
import json
from math import isclose
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import polars as pl


DATA = Path(__file__).resolve().parents[1] / "data/processed/homeshop"
DB_NAME = "homeshop_dashboard_demo.sqlite"
SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE matched_comparison(
    id INTEGER PRIMARY KEY, channel TEXT NOT NULL, contrast TEXT NOT NULL, stratum_json TEXT NOT NULL,
    n_treated INTEGER NOT NULL, n_control INTEGER NOT NULL,
    observed_delta_units REAL NOT NULL, observed_delta_profit_krw REAL NOT NULL,
    predicted_delta_units REAL NOT NULL, predicted_delta_profit_krw REAL NOT NULL,
    UNIQUE(channel, contrast, stratum_json)
);
CREATE TABLE matched_control(
    comparison_id INTEGER NOT NULL REFERENCES matched_comparison(id), control_plan_id TEXT NOT NULL,
    sale_date TEXT NOT NULL, planned_units INTEGER, observed_units REAL NOT NULL, observed_profit_krw REAL NOT NULL,
    PRIMARY KEY(comparison_id,control_plan_id)
);
CREATE TABLE historical_plan(
    plan_id TEXT PRIMARY KEY, comparison_id INTEGER NOT NULL REFERENCES matched_comparison(id),
    channel TEXT NOT NULL, sale_date TEXT NOT NULL, planning_asof TEXT NOT NULL, category_code TEXT NOT NULL,
    category_name TEXT NOT NULL, broadcast_id INTEGER UNIQUE, sku TEXT, product TEXT,
    starts_at TEXT, duration_minutes INTEGER, live INTEGER, price_krw INTEGER, planned_units INTEGER,
    target_net_sales_krw INTEGER, actual_net_sales_krw INTEGER,
    actual_offer TEXT NOT NULL, rate_pct REAL, cap_krw INTEGER, coupon_class TEXT, campaign_id TEXT, gift_id TEXT,
    on_units REAL NOT NULL, off_units REAL NOT NULL, on_profit_krw REAL NOT NULL, off_profit_krw REAL NOT NULL,
    actual_units REAL NOT NULL, actual_profit_krw REAL NOT NULL
);
CREATE TABLE scenario_setting(
    setting TEXT PRIMARY KEY, benefit TEXT NOT NULL, rate_pct REAL, cap_krw INTEGER, coupon_class TEXT,
    training_count INTEGER NOT NULL
);
CREATE TABLE tv_scenario(
    plan_id TEXT NOT NULL REFERENCES historical_plan(plan_id), setting TEXT NOT NULL REFERENCES scenario_setting(setting),
    predicted_units REAL NOT NULL, predicted_profit_krw REAL NOT NULL, delta_units REAL NOT NULL,
    delta_profit_krw REAL NOT NULL, train_sku_channel_count INTEGER NOT NULL,
    holdout_same_stratum_count INTEGER NOT NULL, holdout_other_count INTEGER NOT NULL,
    PRIMARY KEY(plan_id,setting)
);
CREATE TABLE tv_stability(
    plan_id TEXT PRIMARY KEY REFERENCES historical_plan(plan_id), stability_rank INTEGER NOT NULL UNIQUE,
    score_pct REAL NOT NULL, units_range REAL NOT NULL, profit_range_krw REAL NOT NULL,
    units_range_pct REAL NOT NULL, profit_range_pct REAL NOT NULL, units_scale REAL NOT NULL, profit_scale_krw REAL NOT NULL
);
CREATE VIEW historical_effect AS
    SELECT p.*, on_units-off_units AS delta_units, on_profit_krw-off_profit_krw AS delta_profit_krw,
           m.n_treated,m.n_control,m.observed_delta_units,m.observed_delta_profit_krw
      FROM historical_plan AS p JOIN matched_comparison AS m ON m.id=p.comparison_id;
CREATE VIEW tv_effect_leaderboard AS
    SELECT row_number() OVER (ORDER BY delta_profit_krw DESC, broadcast_id) AS effect_rank, *
      FROM historical_effect WHERE broadcast_id IS NOT NULL;
CREATE VIEW tv_stable_ten AS
    SELECT s.*, e.broadcast_id,e.product,e.channel,e.effect_rank,e.target_net_sales_krw,
           e.target_net_sales_krw/10000.0 AS target_manwon,e.actual_offer,e.delta_profit_krw AS historical_delta_profit_krw
      FROM tv_stability AS s JOIN tv_effect_leaderboard AS e USING(plan_id)
     WHERE s.stability_rank<=10;
"""


def row_id(channel, row):
    if row.get("BD_PRGM_ID") is not None:
        return f'{channel}/{row["BD_PRGM_ID"]}'
    return f'{channel}/{row["MGROUP"]}/{row["DATE"]}'


def insert(db, table_name, fields):
    columns = ", ".join(fields)
    placeholders = ", ".join("?" for _ in fields)
    return db.execute(f"INSERT INTO {table_name} ({columns}) VALUES ({placeholders})", tuple(fields.values()))


def load_history(db, directory, all_offers, tv_plans):
    columns = ["BD_PRGM_ID", "GOODS_CODE", "PSAL_GOAL_AMT", "NET_SALE_AMT"]
    tv = pl.read_parquet(directory / "stage2_broadcast_panel.parquet", columns=columns)
    tv = {row["BD_PRGM_ID"]: row for row in tv.filter(pl.col("BD_PRGM_ID").is_in(list(tv_plans))).to_dicts()}
    for group in all_offers["channels"]:
        ch = group["channel"]
        for cell in group["all_cells"]:
            comparison = insert(db, "matched_comparison", dict(
                channel=ch, contrast=group["contrast"], stratum_json=json.dumps(cell["stratum"], sort_keys=True),
                n_treated=cell["n_treated"], n_control=cell["n_control"],
                observed_delta_units=cell["units"]["actual_delta"], observed_delta_profit_krw=cell["profit"]["actual_delta"],
                predicted_delta_units=cell["units"]["scenario_delta"], predicted_delta_profit_krw=cell["profit"]["scenario_delta"],
            )).lastrowid
            for row in cell["control_rows"]:
                insert(db, "matched_control", dict(comparison_id=comparison, control_plan_id=row_id(ch, row),
                       sale_date=row["DATE"], planned_units=row.get("SALE_EXPT_CQTY"),
                       observed_units=row["obs_units"], observed_profit_krw=row["obs_profit"]))
            for row in cell["treated_rows"]:
                bid = row.get("BD_PRGM_ID")
                plan = tv_plans[bid] if bid is not None else {}
                raw = tv[bid] if bid is not None else {}
                if raw and (raw["PSAL_GOAL_AMT"] != plan["original_goal_krw"] or raw["GOODS_CODE"] != row["GOODS_CODE"]
                            or raw["NET_SALE_AMT"] != plan["factual"]["actual_net_sales_krw"]):
                    raise ValueError(f"TV schedule or settled net sales does not match plan {bid}")
                insert(db, "historical_plan", dict(
                    plan_id=row_id(ch, row), comparison_id=comparison, channel=ch, sale_date=row["DATE"],
                    planning_asof=row["planning_asof"], category_code=row["MGROUP"], category_name=row["CATEGORY_NM"],
                    broadcast_id=bid, sku=row.get("GOODS_CODE"), product=plan.get("product"), starts_at=row.get("BD_START_DT"),
                    duration_minutes=row.get("EXPT_RUN_MTIME"), live=None if not raw else int(row["LIVE_YN"]=="Y"),
                    price_krw=row.get("BASE_PRICE"), planned_units=row.get("SALE_EXPT_CQTY"),
                    target_net_sales_krw=raw.get("PSAL_GOAL_AMT"), actual_net_sales_krw=raw.get("NET_SALE_AMT"),
                    actual_offer=group["contrast"], rate_pct=row["DC_SAVU_RATE"], cap_krw=row["MAX_DC_SAVU_AMT"],
                    coupon_class=row["COUPON_DIV_CODE"], campaign_id=row["ELIGIBLE_PROMO_CODE"], gift_id=row.get("GIFT_CODE"),
                    on_units=row["pred_units"], off_units=row["no_offer_units"], on_profit_krw=row["pred_profit"],
                    off_profit_krw=row["no_offer_profit"], actual_units=row["obs_units"], actual_profit_krw=row["obs_profit"],
                ))


def load_tv_scenarios(db, cases):
    for setting in cases["grid"]:
        insert(db, "scenario_setting", dict(setting=setting["code"], **{k: setting[k] for k in
               ("benefit", "rate_pct", "cap_krw", "coupon_class", "training_count")}))
    for plan in cases["plans"]:
        key = f'{plan["channel"]}/{plan["broadcast_id"]}'
        insert(db, "tv_stability", dict(plan_id=key, stability_rank=plan["stability_rank"], **plan["variation"]))
        for scenario in plan["scenarios"]:
            insert(db, "tv_scenario", dict(plan_id=key, setting=scenario["code"], **{k: scenario[k] for k in
                    ("predicted_units", "predicted_profit_krw", "delta_units", "delta_profit_krw",
                     "train_sku_channel_count", "holdout_same_stratum_count", "holdout_other_count")}))
        pred = db.execute("SELECT delta_profit_krw FROM historical_effect WHERE plan_id=?", (key,)).fetchone()[0]
        if not isclose(pred, plan["factual"]["delta_profit_krw"], abs_tol=1e-5):
            raise ValueError(f"Original offer and replay disagree for {key}")


def build(directory=DATA):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))
    historical = read("stage2_multi_offer_replay.json")
    cases = read("stage2_dashboard_demo_cases.json")
    tv_plans = {p["broadcast_id"]: p for p in cases["plans"]}
    with TemporaryDirectory(dir=directory) as temp:
        path = Path(temp) / DB_NAME
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(SCHEMA)
            db.executemany("INSERT INTO metadata VALUES (?, ?)", [
                ("replay", "stage2_multi_offer_replay.json"), ("scenario_source", "stage2_dashboard_demo_cases.json"),
                ("models", "stage1_adopted_model.json"), ("evaluation_period", json.dumps(historical["period"])),
                ("goal_source", "broadcasts.PSAL_GOAL_AMT in KRW; no corresponding online goal, stored as NULL"),
                ("date_grain", "TV broadcast; online channel x product category x sales date"),
                ("target_units", "TV gross ordered items; online sample net items"),
                ("stability", "Equal-weight normalized ranges of predicted units and contribution profit on the fixed TV grid"),
                ("rank_scope", "Historical model-estimated incremental contribution among matched plans, original registered terms, versus unregistered. TV leaderboard restricted to TV."),
            ])
            load_history(db, directory, historical, tv_plans)
            load_tv_scenarios(db, cases)
            stable_ids = [x[0] for x in db.execute("SELECT broadcast_id FROM tv_stable_ten ORDER BY stability_rank")]
            effect_ids = [x[0] for x in db.execute("SELECT broadcast_id FROM tv_effect_leaderboard ORDER BY effect_rank LIMIT 10")]
            if stable_ids != cases["stability_top10"] or effect_ids != cases["effect_top10"]:
                raise ValueError("The catalog ranking differs from the model analysis")
            for plan_id, count in db.execute("SELECT plan_id, COUNT(*) FROM tv_scenario GROUP BY plan_id"):
                if count != len(cases["grid"]):
                    raise ValueError(f"Incomplete demo scenarios for {plan_id}")
            if db.execute("PRAGMA foreign_key_check").fetchall() or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Invalid demo catalog")
        path.replace(directory / DB_NAME)
    return directory / DB_NAME


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    print(build(parser.parse_args().data))
