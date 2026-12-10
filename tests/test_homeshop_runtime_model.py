"""The portable server estimator must reproduce the signed-off TV forecasts."""

from contextlib import closing
from math import isclose
import sqlite3
import unittest

from homeshop_runtime.predictor import DEFAULT_BUNDLE, Predictor


class RuntimeModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Predictor()

    def test_all_published_forecasts_match_live_inference(self):
        database = DEFAULT_BUNDLE.with_name("demo_pairs.sqlite")
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            reference = db.execute("""
                SELECT p.broadcast_id, s.setting, s.predicted_units, s.predicted_profit_krw,
                       s.delta_units, s.delta_profit_krw
                FROM tv_scenario AS s JOIN historical_plan AS p USING (plan_id)
                UNION ALL
                SELECT broadcast_id, 'factual', on_units, on_profit_krw, delta_units, delta_profit_krw
                FROM historical_effect
            """).fetchall()
        self.assertEqual(len(reference), 110)
        self.assertEqual(self.model.plan_ids, {r[0] for r in reference})
        for bid, term, *expected in reference:
            with self.subTest(broadcast_id=bid, offer=term):
                prediction = self.model.predict(bid, term)
                for key, val in zip(("predicted_units", "predicted_profit_krw", "delta_units", "delta_profit_krw"),
                                    expected, strict=True):
                    self.assertTrue(isclose(prediction[key], val, rel_tol=1e-10, abs_tol=1e-5), key)
                self.assertAlmostEqual(prediction["predicted_units"]-prediction["baseline_units"], prediction["delta_units"])
                self.assertAlmostEqual(prediction["predicted_profit_krw"]-prediction["baseline_profit_krw"],
                                       prediction["delta_profit_krw"])

    def test_rejects_queries_outside_the_reviewed_scope(self):
        with self.assertRaises(ValueError):
            self.model.predict(200792, "factual")  # Valid historical broadcast, outside the stable ten.
        for offer in ("coupon8", "card7", "coupon5+gift", None, {}):
            with self.subTest(offer=offer), self.assertRaises(ValueError):
                self.model.predict(198805, offer)


if __name__ == "__main__":
    unittest.main()
