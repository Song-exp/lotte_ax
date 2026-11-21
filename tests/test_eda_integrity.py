import tempfile
import unittest
from pathlib import Path

from src.eda_integrity import run


class IntegrityContractTest(unittest.TestCase):
    def test_alternate_schema_preserves_ids_and_counts_temporal_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "broadcast.csv").write_text(
                'sku,air_time,orders,sales\n'
                '001,2026-12-01 10:00:00,2,"1,200"\n'
                '001,2026-12-01 12:00:00,3,1500\n'
                '1,2026-12-01 11:00:00,1,100\n', encoding="utf-8")
            (root / "benefits.csv").write_text(
                "sku,start,finish\n001,2026-12-01 10:00:00,2026-12-01 12:00:00\n"
                "001,2026-12-01 10:00:00,2026-12-01 11:00:00\n"
                "001,2026-12-01 15:00:00,2026-12-01 16:00:00\n", encoding="utf-8")
            clock = {"precision": "datetime", "format": "%Y-%m-%d %H:%M:%S", "required": True}
            contract = {
                "dataset": "회차 단위 테스트",
                "files": {
                    "broadcast": {"path": "broadcast.csv", "grain": "상품 × 회차", "affected_eda": "반응",
                                  "dates": {"air_time": clock}, "numbers": {"orders": {}, "sales": {"grouped": True}},
                                  "keys": [{"columns": ["sku", "air_time"]}]},
                    "benefits": {"path": "benefits.csv", "grain": "혜택 적용 기간", "affected_eda": "반응",
                                 "dates": {"start": clock, "finish": clock}},
                },
            }
            base = {"left": "broadcast", "right": "benefits", "left_on": ["sku"], "right_on": ["sku"],
                    "left_date": "air_time", "right_start": "start", "measures": {"sales": "sales"},
                    "affected_eda": "반응"}
            contract["joins"] = [
                dict(base, name="기간", kind="interval", right_end="finish"),
                dict(base, name="과거", kind="latest", allow_exact_matches=False),
            ]
            report = run(contract, root, hash_files=True)
            period, latest = (entry["counts"] for entry in report["joins"])
            self.assertEqual((period["zero"], period["one"], period["multiple"]), (1, 1, 1))
            self.assertEqual((period["sales_before"], period["sales_after"]), (2800, 4000))
            self.assertEqual((latest["zero"], latest["one"], latest["multiple"]), (2, 0, 1))
            self.assertEqual(latest["sales_delta"], 1500)
            self.assertEqual(len(report["files"][0]["sha256"]), 64)

    def test_ragged_csv_is_blocked_even_if_extra_fields_are_not_queried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input.csv").write_text("id,value\n01,100,extra\n", encoding="utf-8")
            result = run({"dataset": "test", "files": {"input": {"path": "input.csv", "grain": "record",
                         "affected_eda": "sales"}}}, root, hash_files=False)
            self.assertEqual(result["files"][0]["results"][0]["status"], "분석 보류")
            self.assertEqual(result["files"][0]["results"][0]["exceptions"], 1)
