"""The four planner controls use the trained estimator, dated evidence and one-unit basket."""
import unittest

from homeshop_runtime.server import create_app, make_handler
from test_homeshop_runtime_api import request, running


def proposal(**changed):
    return {"coupon_pct": 0, "points_pct": 0, "gift_value_krw": 0, "card_pct": 0, **changed}


class ProposalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.service = cls.app.service

    def test_archived_scenarios_are_preserved_at_every_curve_anchor(self):
        for bid in self.service.plan_ids:
            for code in self.service.settings:
                with self.subTest(bid=bid, setting=code):
                    saved = self.service.predict(bid, code)
                    spec = saved["proposal"].copy()
                    if code == "gift":
                        self.assertIsNone(spec["gift_value_krw"])
                        spec["gift_value_krw"] = 1000
                    result = self.service.predict_proposal(bid, spec)
                    for scored in (saved, result):
                        self.assertAlmostEqual(scored["forecast"]["gross_order_value_krw"],
                                               scored["forecast"]["units"] * scored["plan"]["price_krw"])
                    for target in ("units", "profit_krw"):
                        self.assertAlmostEqual(result["forecast"][target], saved["forecast"][target])
                        self.assertAlmostEqual(result["delta"][target], saved["delta"][target])
                    if code == "factual":
                        self.assertTrue(result["evidence"]["available"])

    def test_factual_coupon_class_is_retained_when_changing_its_rate(self):
        bid = 198805
        for source, cls in (("standard","MD"), ("factual","MK")):
            p = self.service.predict_proposal(bid, proposal(coupon_pct=11.9, terms_basis=source))
            self.assertEqual(p["economics"]["coupon_class"], cls)
            self.assertFalse(p["evidence"]["available"])
            self.assertEqual(p["method"], "model")
            p = self.service.predict_proposal(bid, proposal(coupon_pct=12, terms_basis=source))
            self.assertEqual(p["evidence"]["available"], source == "factual")
        adjacent = self.service.predict_proposal(196258, proposal(coupon_pct=14.99999999, terms_basis="factual"))
        self.assertIsNone(adjacent["support"])
        self.assertFalse(adjacent["evidence"]["available"])

    def test_card_alone_prices_an_eligible_basket_without_fabricating_card_lift(self):
        bid = 198805
        with_card = self.service.predict_proposal(bid, proposal(card_pct=7.5))
        self.assertEqual(with_card["method"], "unsupported_card")
        self.assertEqual(with_card["forecast"], {"units": None,"profit_krw": None, "gross_order_value_krw": None})
        money = with_card["economics"]
        self.assertEqual((money["coupon_krw"],money["points_krw"],money["card_discount_krw"]), (0,0,6817))
        self.assertEqual(money["cash_pay_krw"], 84083)
        self.assertEqual(money["total_face_benefit_krw"], 6817)

    def test_eight_percent_compares_stage_one_contrast_to_a_dated_similar_pair(self):
        bid = 198805
        result = self.service.predict_proposal(bid, proposal(coupon_pct=8, terms_basis="factual"))
        on = self.service.predictor.predict_rate(bid, "coupon", 8, "factual")
        off = self.service.predictor.predict(bid, "none")
        for idx, target in enumerate(("units","profit_krw")):
            self.assertAlmostEqual(result["delta"][target], on[idx] - off["baseline_" + target])
        case = result["comparable"]
        self.assertEqual((case["broadcast_id"],case["control_id"]), (198805,194861))
        self.assertEqual((case["match_kind"], case["rate_gap_pp"]), ("similar",4))
        self.assertEqual(case["observed_delta"], {"units":13,"profit_krw":156080})
        self.assertIn("12%", case["offer_label"])
        self.assertFalse(result["evidence"]["available"])
        self.assertEqual(self.service.predict(bid,"factual")["comparable"]["match_kind"], "exact")

    def test_only_eligible_cases_can_appear_and_actual_zero_is_preserved(self):
        bid = 198805
        gift = self.service.predict_proposal(bid, proposal(gift_value_krw=6000))["comparable"]
        self.assertEqual((gift["broadcast_id"],gift["control_id"],gift["gift_gap_krw"]), (194167,197531,3500))
        self.assertEqual((gift["observed_delta"]["units"],gift["match_kind"]), (0,"similar"))
        for no_case in (proposal(), proposal(points_pct=4), proposal(card_pct=7)):
            self.assertIsNone(self.service.predict_proposal(bid, no_case)["comparable"])
        unspecified = self.service.predict(194167, "gift")
        self.assertFalse(unspecified["evidence"]["available"])
        self.assertEqual(unspecified["comparable"]["match_kind"], "similar")

    def test_gift_amount_changes_face_value_while_the_model_uses_presence(self):
        factual = self.service.predict(194167,"factual")
        self.assertEqual(factual["plan"]["gift_value_krw"], 2500)
        varied = self.service.predict_proposal(194167, proposal(gift_value_krw=2600,terms_basis="factual"))
        self.assertEqual(factual["forecast"], varied["forecast"])
        self.assertFalse(varied["evidence"]["available"])
        self.assertEqual(100, varied["economics"]["total_face_benefit_krw"]-factual["economics"]["total_face_benefit_krw"])

    def test_http_accepts_fractional_proposals_and_rejects_ambiguous_inputs(self):
        with running(make_handler(self.app)) as base:
            url = base + "/api/demo/predict"
            def evaluate(spec, **extra):
                return request(url, {"broadcast_id":198805, "proposal":spec, **extra})
            for valid in [proposal(), proposal(coupon_pct=15),proposal(points_pct=7),proposal(card_pct=10),proposal(gift_value_krw=7000),
                          proposal(points_pct=4.25)]:
                self.assertEqual(evaluate(valid)[0], 200)
            for invalid in [None, {}, proposal(coupon_pct=5, points_pct=3), proposal(coupon_pct=4.9), proposal(card_pct=6.9),
                            proposal(points_pct=2.9), proposal(gift_value_krw=900), proposal(points_pct=-.1), proposal(coupon_pct=15.01), proposal(card_pct=True),
                            proposal(card_pct="5"), proposal(gift_value_krw=1500.1), proposal(terms_basis="unknown"),
                            proposal(gift_value_krw=7001), {**proposal(),"ignored":3}]:
                self.assertEqual(evaluate(invalid)[0], 400)
            self.assertEqual(evaluate(proposal(),setting="factual")[0], 400)
