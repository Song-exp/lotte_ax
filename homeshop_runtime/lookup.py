"""Export the legacy browser lookup format from only the twenty broadcasts in the demo database."""

import base64
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3


def paired_lookup(database):
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    query = """
        SELECT broadcast_id, channel, category_code, starts_at, sku, product, duration_minutes, live,
               price_krw, CASE WHEN actual_offer LIKE 'coupon%' THEN 'DC'
                               WHEN actual_offer LIKE 'points%' THEN 'PT' WHEN actual_offer='gift' THEN 'GF' END,
               CAST(rate_pct AS INTEGER), cap_krw, (gift_id IS NOT NULL)
        FROM historical_plan
        UNION ALL
        SELECT c.broadcast_id, p.channel, p.category_code, c.starts_at, c.sku, p.product,
               c.duration_minutes, c.live, c.base_price_krw, NULL, NULL, NULL, NULL
        FROM demo_pair AS pair JOIN historical_plan AS p USING(plan_id)
        JOIN control_broadcast AS c USING(control_plan_id)
        WHERE c.sku=p.sku AND c.registered_benefit='none'
        ORDER BY 1
    """
    with closing(sqlite3.connect(uri, uri=True)) as db:
        data = [list(row) for row in db.execute(query)]
    if len(data) != 20 or len({row[0] for row in data}) != 20:
        raise ValueError("Expected exactly ten selected broadcasts and ten distinct matched controls")
    for row in data:
        row[3] = row[3][:16].replace("T", " ")
        row[7] = "Y" if row[7] else "N"
    content = json.dumps({"tv": data, "online": []}, ensure_ascii=False, separators=(",", ":")).encode()
    packed = base64.b64encode(gzip.compress(content, mtime=0)).decode("ascii")
    return f"window.PLAN_LOOKUP_DATA = {json.dumps(packed)};\n".encode()


if __name__ == "__main__":
    from argparse import ArgumentParser

    root = Path(__file__).resolve().parents[1]
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination browser index in the staged dashboard")
    args = parser.parse_args()
    args.output.write_bytes(paired_lookup(root / "homeshop_runtime/artifacts/demo_pairs.sqlite"))
