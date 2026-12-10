"""Guard the as-of boundary, item-only fallback and dashboard lookup."""
from pathlib import Path
import unittest

from homeshop_runtime.competitors import references
from homeshop_runtime.predictor import Predictor
from homeshop_runtime.service import DemoService


class CompetitorPromotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[1] / "homeshop_runtime/artifacts"
        cls.service = DemoService(folder / "demo_pairs.sqlite", Predictor(folder / "tv_model.json.gz"))

    def test_actual_broadcast_cutoff_and_product_only(self):
        detail = self.service.get_plan(196084)
        refs = detail["competitor_promotions"]
        self.assertEqual(refs["before"], detail["plan"]["starts_at"])
        self.assertTrue(all(r["match"] == "product_only" for r in refs["examples"]))
        later = self.service.get_plan(198805)
        self.assertTrue(any(r["starts_at"] > later["plan"]["planning_asof"]
                            for r in later["competitor_promotions"]["examples"]))
        self.assertTrue(all(r["ends_at"] <= refs["before"] + "+09:00" for r in refs["examples"]))
        self.assertEqual(self.service.competitor_promotions(199100)["examples"], [])
        with self.service.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM competitor_promotion").fetchone()[0], 296)
            plan = dict(detail["plan"], starts_at=None, sale_date="2026-08-18")
            fallback = references(db, plan)
            self.assertTrue(fallback["examples"])
            self.assertTrue(all(r["clock_difference_minutes"] is None for r in fallback["examples"]))
            self.assertTrue(all(r["ends_at"][:10] < plan["sale_date"] for r in fallback["examples"]))

    def test_detail_returns_the_popover_examples(self):
        expected = self.service.get_plan(195800)["competitor_promotions"]
        self.assertEqual(expected["examples"][0]["match"], "product_and_time")
        self.assertEqual(self.service.competitor_promotions(195800), expected)
