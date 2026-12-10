"""Build the fixed ten-pair serving database from the verified historical catalog."""

from argparse import ArgumentParser
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import polars as pl

from homeshop_dashboard_demo_db import DATA, DB_NAME, SCHEMA
from homeshop_publish_artifact import publish
from import_homeshop_competitor_promotions import install as install_competitors


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "homeshop_runtime/artifacts/demo_pairs.sqlite"
# These IDs freeze the actual cases and controls selected for the dashboard demonstration.
PAIRS = [(196258, 200086), (201363, 202987), (195326, 196138), (195800, 196612), (194167, 197531),
         (194525, 198353), (198805, 194861), (196084, 199912), (199100, 195272), (194232, 195392)]


def build(directory=DATA, output=OUTPUT):
    source = directory / DB_NAME
    if not source.is_file():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    requested = [p[0] for p in PAIRS]
    control_ids = [p[1] for p in PAIRS]
    control_data = pl.read_parquet(directory / "stage2_broadcast_panel.parquet", columns=[
        "BD_PRGM_ID", "CHANNEL", "GOODS_CODE", "BD_START_DT", "EXPT_RUN_MTIME", "LIVE_YN",
        "BASE_PRICE", "PSAL_GOAL_AMT", "SALE_EXPT_CQTY", "NET_SALE_AMT", "registered_benefit",
    ]).filter(pl.col("BD_PRGM_ID").is_in(control_ids))
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        with closing(sqlite3.connect(path, uri=True)) as db, db:
            db.executescript(SCHEMA)
            db.execute("ATTACH DATABASE ? AS archive", (source.resolve().as_uri() + "?mode=ro",))
            original = db.execute("SELECT broadcast_id FROM archive.tv_stable_ten ORDER BY stability_rank").fetchall()
            if [r[0] for r in original] != requested:
                raise ValueError("The historical catalog no longer contains the ten agreed plans in order")
            db.execute("CREATE TEMP TABLE selected AS SELECT plan_id,comparison_id FROM archive.historical_plan "
                       "WHERE plan_id IN (SELECT plan_id FROM archive.tv_stable_ten)")
            for tbl, condition in [
                ("metadata", "1"), ("scenario_setting", "1"),
                ("matched_comparison", "id IN (SELECT comparison_id FROM selected)"),
                ("matched_control", "comparison_id IN (SELECT comparison_id FROM selected)"),
                ("historical_plan", "plan_id IN (SELECT plan_id FROM selected)"),
                ("tv_scenario", "plan_id IN (SELECT plan_id FROM selected)"),
                ("tv_stability", "plan_id IN (SELECT plan_id FROM selected)"),
            ]:
                db.execute(f"INSERT INTO {tbl} SELECT * FROM archive.{tbl} WHERE {condition}")
            # Preserve the face value of the actually designated gift for the planning controls.
            cases = json.loads((directory / "stage2_dashboard_demo_cases.json").read_text(encoding="utf-8"))["plans"]
            factual = {p["broadcast_id"]: p["factual"] for p in cases}
            db.execute("ALTER TABLE historical_plan ADD COLUMN gift_value_krw INTEGER")
            for bid, gift_code in db.execute("SELECT broadcast_id,gift_id FROM historical_plan WHERE actual_offer='gift'").fetchall():
                gift = factual[bid]
                if gift["gift_code"] != gift_code or gift["gift_face_value_krw"] <= 0:
                    raise ValueError(f"Gift price disagrees with the archived factual plan {bid}")
                db.execute("UPDATE historical_plan SET gift_value_krw=? WHERE broadcast_id=?", (gift["gift_face_value_krw"], bid))
            db.execute("CREATE TABLE control_broadcast(control_plan_id TEXT PRIMARY KEY, broadcast_id INTEGER UNIQUE NOT NULL, "
                       "sku TEXT NOT NULL, starts_at TEXT NOT NULL, duration_minutes INTEGER, live INTEGER, base_price_krw INTEGER, "
                       "target_net_sales_krw INTEGER, planned_units INTEGER, actual_net_sales_krw INTEGER, registered_benefit TEXT NOT NULL)")
            for row in control_data.iter_rows(named=True):
                db.execute("INSERT INTO control_broadcast VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                    f'{row["CHANNEL"]}/{row["BD_PRGM_ID"]}', row["BD_PRGM_ID"], row["GOODS_CODE"], row["BD_START_DT"].isoformat(),
                    row["EXPT_RUN_MTIME"], int(row["LIVE_YN"]=="Y"), row["BASE_PRICE"], row["PSAL_GOAL_AMT"],
                    row["SALE_EXPT_CQTY"], row["NET_SALE_AMT"], row["registered_benefit"]))
            db.execute("CREATE VIEW demo_pair AS SELECT s.stability_rank,p.broadcast_id AS treated_broadcast_id,"
                       "b.broadcast_id AS control_broadcast_id,p.plan_id,c.control_plan_id,p.actual_offer,p.comparison_id "
                       "FROM historical_plan p JOIN tv_stability s USING(plan_id) JOIN matched_control c USING(comparison_id) "
                       "JOIN control_broadcast b USING(control_plan_id)")
            installed = db.execute("SELECT treated_broadcast_id,control_broadcast_id FROM demo_pair ORDER BY stability_rank").fetchall()
            counts = tuple(db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in
                           ("historical_plan", "matched_control", "control_broadcast", "matched_comparison", "tv_scenario"))
            if installed != PAIRS or counts != (10, 10, 10, 10, 100):
                raise ValueError(f"Deployment contains a different population: {counts}")
            if db.execute("SELECT count(*) FROM control_broadcast WHERE registered_benefit!='none'").fetchone()[0]:
                raise ValueError("A paired control has a registered offer")
            db.executemany("INSERT OR REPLACE INTO metadata VALUES (?,?)", [
                ("rank_scope", "Ten selected TV plans. Effects rank original registered conditions against no registration."),
                ("catalog_version", "tv-demo-10-v1"),
                ("serving", "SQLite contains actual, audit and support data. The fitted predictor calculates scenario estimates."),
            ])
            install_competitors(db, directory)
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or db.execute("PRAGMA foreign_key_check").fetchall():
                raise ValueError("Serving database integrity check failed")
        publish(path, output)
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(build(args.data, args.output))
