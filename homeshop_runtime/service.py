"""Read-only ten-broadcast catalog and live model predictions for the demo API."""

import math
import sqlite3
from contextlib import closing
from pathlib import Path

from .proposal import LIMITS, grid_code, preset_proposal, unit_economics, validate_proposal
from .competitors import references


class RequestError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def validate_id(broadcast_id):
    if type(broadcast_id) is not int or broadcast_id < 1 or broadcast_id > 2**63 - 1:
        raise RequestError("방송 ID는 양의 정수여야 합니다.")
    return broadcast_id


def offer_label(setting):
    if setting == "factual":
        return "당시 실제 등록안"
    if setting == "none":
        return "등록 혜택 없음"
    if setting == "gift":
        return "구매 사은품"
    if setting.startswith("coupon"):
        return f"즉시할인 {setting[6:]}% (MD)"
    if setting.startswith("points"):
        return f"구매적립 {setting[6:]}%"
    raise ValueError("Unsupported catalog setting")


def was_observed(plan, code, terms):
    return code == "factual" or (
        code != "gift" and code == plan["actual_offer"]
        and all(terms[field] == plan[field] for field in ("rate_pct", "cap_krw", "coupon_class"))
    )


class DemoService:
    def __init__(self, db_path, predictor):
        self.predictor = predictor
        self.uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        with self.connect() as db:
            plan_ids = {r[0] for r in db.execute("SELECT broadcast_id FROM historical_plan")}
            settings = {r[0] for r in db.execute("SELECT setting FROM scenario_setting")}
            pairs = db.execute("SELECT COUNT(*) FROM matched_comparison").fetchone()[0]
            controls = db.execute("SELECT COUNT(*) FROM matched_control").fetchone()[0]
            if len(plan_ids) != 10 or plan_ids != predictor.plan_ids or pairs != 10 or controls != 10:
                raise ValueError("Expected the ten selected broadcasts and ten matched controls")
            if settings | {"factual"} != set(predictor.settings):
                raise ValueError("Catalog settings and model bundle do not match")
            # Only the ten verified one-to-one historical pairs may appear as actuals.
            self._case_pairs = tuple(dict(r) for r in db.execute("""
                SELECT p.broadcast_id,p.sku,p.channel,p.product,p.category_code,p.category_name,p.price_krw,
                       p.planned_units,p.sale_date,p.actual_offer,p.rate_pct,p.cap_krw,p.coupon_class,p.gift_value_krw,
                       p.observed_delta_units,p.observed_delta_profit_krw,b.broadcast_id AS control_id,m.sale_date AS control_date
                FROM tv_effect_leaderboard p JOIN matched_control m USING(comparison_id)
                JOIN control_broadcast b USING(control_plan_id)
                WHERE p.n_treated=1 AND p.n_control=1 AND b.registered_benefit='none' AND p.sku=b.sku
            """))
            if len(self._case_pairs) != pairs:
                raise ValueError("A displayed case requires a measured same-SKU control")
            # Historical effect ranking in SQLite must correspond to the model actually served.
            rows = db.execute("SELECT broadcast_id,on_units,off_units,on_profit_krw,off_profit_krw FROM historical_plan")
            for bid, on_u, off_u, on_p, off_p in rows:
                score = predictor.predict(bid, "factual")
                comparisons = ((on_u, "predicted_units"), (off_u, "baseline_units"),
                               (on_p, "predicted_profit_krw"), (off_p, "baseline_profit_krw"))
                if not all(math.isclose(database, score[key], abs_tol=1.e-5, rel_tol=1.e-10)
                           for database, key in comparisons):
                    raise ValueError(f"Catalog replay does not match the runtime model for broadcast {bid}")
        self.plan_ids = frozenset(plan_ids)
        self.settings = ("factual", "none", "coupon5", "coupon7", "coupon10", "coupon12", "coupon15",
                         "points3", "points5", "points7", "gift")
        if set(self.settings) != set(predictor.settings):
            raise ValueError("Update the API contract for this model")

    def connect(self):
        db = sqlite3.connect(self.uri, uri=True)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        return closing(db)

    def select_id(self, bid):
        if validate_id(bid) not in self.plan_ids:
            raise RequestError("시연용 방송 10건에서 해당 방송 ID를 찾을 수 없습니다.", 404)
        return bid

    def select_setting(self, setting):
        if not isinstance(setting, str) or setting not in self.settings:
            raise RequestError("실제 등록안 또는 지원하는 단일 혜택 조건을 선택해 주세요.")
        return setting

    def list_plans(self, sort="stability"):
        try:
            order = {"stability": "stability_rank", "effect": "effect_rank"}[sort]
        except (TypeError, KeyError):
            raise RequestError("정렬 기준은 stability 또는 effect입니다.") from None
        with self.connect() as db:
            rows = db.execute(f"""SELECT s.plan_id,s.broadcast_id,s.channel,s.product,s.stability_rank,
                       s.score_pct,s.effect_rank,s.target_net_sales_krw,s.actual_offer,p.category_name,
                       p.starts_at,p.sku,p.rate_pct,p.live,p.duration_minutes,
                       s.historical_delta_profit_krw AS delta_profit_krw
                  FROM tv_stable_ten s JOIN historical_plan p USING(plan_id) ORDER BY {order},s.broadcast_id""").fetchall()
        cards = []
        for row in rows:
            card = dict(row)
            # Factual coupons can have several classes. The generic scenario label assumes MD.
            card["offer_label"] = offer_label(row["actual_offer"]).removesuffix(" (MD)")
            cards.append(card)
        return {"plans": cards}

    @staticmethod
    def _plan(db, bid):
        row = db.execute("""SELECT e.*,s.stability_rank,s.score_pct FROM tv_effect_leaderboard e
                            JOIN tv_stability s USING(plan_id) WHERE e.broadcast_id=?""", (bid,)).fetchone()
        if row is None:
            raise RequestError("방송을 찾을 수 없습니다.", 404)
        return dict(row)

    @staticmethod
    def _controls(db, comparison_id):
        rows = db.execute("""SELECT m.control_plan_id,m.sale_date,m.planned_units,m.observed_units,m.observed_profit_krw,
                              b.broadcast_id,b.sku,b.starts_at,b.duration_minutes,b.live,b.base_price_krw,
                              b.target_net_sales_krw,b.actual_net_sales_krw,b.registered_benefit
                              FROM matched_control m JOIN control_broadcast b USING(control_plan_id)
                              WHERE m.comparison_id=? ORDER BY m.control_plan_id""",
                          (comparison_id,)).fetchall()
        return [dict(row) for row in rows]

    def get_plan(self, bid):
        self.select_id(bid)
        with self.connect() as db:
            plan = self._plan(db, bid)
            controls = self._controls(db, plan["comparison_id"])
            settings = {r["setting"]: dict(r) for r in db.execute("SELECT * FROM scenario_setting")}
            sensitivity = self._sensitivity(db, plan, settings)
            public_offers = references(db, plan)
        best = max(sensitivity["scenarios"], key=lambda s: (s["delta"]["profit_krw"], s["setting"] == "none"))
        return {"plan": plan, "controls": controls, "competitor_promotions": public_offers, "recommended_setting": best["setting"],
                "sensitivity": sensitivity,
                "settings": [dict(settings.get(code, {}), setting=code, label=offer_label(code)) for code in self.settings]}

    def competitor_promotions(self, bid):
        self.select_id(bid)
        with self.connect() as db:
            return references(db, self._plan(db, bid))

    def _sensitivity(self, db, plan, settings):
        # The stability study ranks the ten shared scenarios. The factual plan is a
        # separate comparison, as its coupon class or cap may differ at the same rate.
        key = (plan["plan_id"],)
        archive = {row["setting"]: row for row in db.execute(
            "SELECT setting, predicted_units, predicted_profit_krw, delta_units, delta_profit_krw "
            "FROM tv_scenario WHERE plan_id=?", key)}
        stability = db.execute(
            "SELECT stability_rank,score_pct,units_range,profit_range_krw,units_range_pct,"
            "profit_range_pct,units_scale,profit_scale_krw FROM tv_stability WHERE plan_id=?", key).fetchone()
        if set(archive) != set(settings) or stability is None:
            raise RuntimeError("Incomplete archived sensitivity study")
        scores = []
        for code in self.settings:
            terms = plan if code == "factual" else settings[code]
            forecast = self.predictor.predict(plan["broadcast_id"], code)
            label = offer_label(code)
            if code == "factual":
                label += " · " + offer_label(plan["actual_offer"]).removesuffix(" (MD)")
                if plan["coupon_class"]:
                    label += " (" + plan["coupon_class"] + ")"
            else:
                for field in ("predicted_units", "predicted_profit_krw", "delta_units", "delta_profit_krw"):
                    if not math.isclose(archive[code][field], forecast[field], abs_tol=1.e-5, rel_tol=1.e-10):
                        raise ValueError(f"Sensitivity ledger does not match the deployed model for {plan['plan_id']} / {code}")
            scores.append(dict(setting=code, label=label, rate_pct=terms["rate_pct"], cap_krw=terms["cap_krw"],
                               coupon_class=terms["coupon_class"], observed=was_observed(plan, code, terms),
                               forecast=forecast_amounts(forecast["predicted_units"], forecast["predicted_profit_krw"], plan["price_krw"]),
                               delta=dict(units=forecast["delta_units"], profit_krw=forecast["delta_profit_krw"])))
        return dict(model_version=self.predictor.model_version, scenarios=scores, stability=dict(stability))

    def predict(self, bid, setting):
        self.select_id(bid)
        self.select_setting(setting)
        with self.connect() as db:
            plan = self._plan(db, bid)
            observed = setting == "factual"
            support = None
            if not observed:
                row = db.execute("""SELECT g.rate_pct,g.cap_krw,g.coupon_class,s.train_sku_channel_count,
                        s.holdout_same_stratum_count,s.holdout_other_count FROM tv_scenario s
                        JOIN scenario_setting g USING(setting) WHERE s.plan_id=? AND s.setting=?""",
                                 (plan["plan_id"], setting)).fetchone()
                if row is None:
                    raise RuntimeError("Missing scenario support row")
                observed = was_observed(plan, setting, row)
                support = {k: row[k] for k in ("train_sku_channel_count", "holdout_same_stratum_count", "holdout_other_count")}
            controls = self._controls(db, plan["comparison_id"]) if observed else []
        forecast = self.predictor.predict(bid, setting)
        if not all(math.isfinite(value) for value in forecast.values()):
            raise RuntimeError("Nonfinite forecast")
        evidence = dict(available=observed, controls=controls, n_treated=plan["n_treated"] if observed else 0,
                        n_control=len(controls), absolute_error_units=None, absolute_error_profit_krw=None)
        for field in ("actual_units", "actual_profit_krw", "observed_delta_units", "observed_delta_profit_krw"):
            evidence[field] = plan[field] if observed else None
        if observed:
            for target in ("units", "profit_krw"):
                evidence["absolute_error_" + target] = abs(forecast["delta_" + target] - evidence["observed_delta_" + target])
        proposal = preset_proposal(setting, plan)
        terms = self._rate_terms(bid, proposal)
        gift = setting == "gift" or setting == "factual" and plan["actual_offer"] == "gift"
        return dict(broadcast_id=bid, setting=setting, model_version=self.predictor.model_version, plan=plan,
                    baseline=dict(units=forecast["baseline_units"], profit_krw=forecast["baseline_profit_krw"]),
                    forecast=forecast_amounts(forecast["predicted_units"], forecast["predicted_profit_krw"], plan["price_krw"]),
                    delta=dict(units=forecast["delta_units"], profit_krw=forecast["delta_profit_krw"]),
                    evidence=evidence, support=support, proposal=proposal, method="gift_presence" if gift else "model",
                    comparable=self._comparable(plan, proposal, terms, observed),
                    economics=unit_economics(plan["price_krw"], proposal, terms), registered_reference=None,
                    note="사은품은 제공 여부로 수량·이익을 예측합니다. 제안가는 고객 1개 구매의 액면 혜택에 반영합니다." if gift else "")

    def _rate_terms(self, bid, proposal):
        return {k: self.predictor.rate_terms(bid, k, proposal[k+"_pct"], proposal["terms_basis"])
                for k in ("coupon", "points")}

    def _comparable(self, plan, proposal, terms, observed):
        if proposal["card_pct"]:
            return None
        values = {"coupon": proposal["coupon_pct"], "points": proposal["points_pct"], "gift": proposal["gift_value_krw"]}
        # None is the legacy gift-present preset with unspecified face value.
        active = {kind for kind, value in values.items() if value != 0}
        candidates = []
        for case in self._case_pairs:
            if (case["channel"], case["category_code"]) != (plan["channel"], plan["category_code"]):
                continue
            kind = case["actual_offer"].rstrip("0123456789")
            if kind not in active:
                continue
            same_sku = case["sku"] == plan["sku"]
            if kind == "gift":
                gap = abs(case["gift_value_krw"] - values[kind]) if values[kind] is not None else None
                normalized_gap = (gap or 0) / LIMITS["gift_value_krw"]
                same_class = same_cap = True
            else:
                gap = abs(case["rate_pct"] - values[kind])
                normalized_gap = gap / LIMITS[kind + "_pct"]
                same_class = case["coupon_class"] == terms[kind]["coupon_class"]
                same_cap = case["cap_krw"] == terms[kind]["cap_krw"]
            # No sales, profit, effect size or prediction error enters the ranking.
            order = (not (observed and case["broadcast_id"] == plan["broadcast_id"]), not same_sku,
                     not same_class, normalized_gap, not same_cap, abs(case["price_krw"] - plan["price_krw"]),
                     abs(case["planned_units"] - plan["planned_units"]), case["broadcast_id"])
            candidates.append((order, case, kind, same_sku, gap))
        if not candidates:
            return None
        _, case, kind, same_sku, gap = min(candidates, key=lambda entry: entry[0])
        exact = observed and case["broadcast_id"] == plan["broadcast_id"]
        label = offer_label(case["actual_offer"]).removesuffix(" (MD)")
        if kind == "coupon":
            label += f' ({case["coupon_class"]})'
        elif kind == "gift":
            label += f' {case["gift_value_krw"]:,}원'
        reason = ["같은 상품·채널" if same_sku else "같은 채널·상품 중분류"]
        if exact:
            reason.append("당시 집행 조건 일치")
        elif len(active) > 1:
            reason.append("복합안 중 한 가지 혜택만 집행한 사례")
        else:
            reason.append("같은 혜택 유형")
        if gap:
            reason.append(f'사은품 가액 차이 {gap:,}원' if kind == "gift" else f'요율 차이 {gap:g}%p')
        if kind == "coupon" and case["coupon_class"] != terms[kind]["coupon_class"]:
            reason.append(f'쿠폰 종류가 다름 (현재 {terms[kind]["coupon_class"]}, 사례 {case["coupon_class"]})')
        if kind in ("coupon", "points") and case["cap_krw"] != terms[kind]["cap_krw"]:
            reason.append("사례 혜택 상한 없음" if case["cap_krw"] is None else f'사례 혜택 상한 {case["cap_krw"]:,}원')
        return {**{k: case[k] for k in ("broadcast_id","control_id","sale_date","control_date","channel","sku",
                                        "category_name","product","coupon_class","cap_krw")},
                "offer_label": label, "match_kind": "exact" if exact else "similar", "match_reason": " · ".join(reason),
                "rate_gap_pp": gap if kind != "gift" else None, "gift_gap_krw": gap if kind == "gift" else None,
                "observed_delta": {"units": case["observed_delta_units"], "profit_krw": case["observed_delta_profit_krw"]}}

    def predict_proposal(self, bid, raw):
        """Score the modeled portion and price a complete eligible basket, preserving evidence provenance."""
        self.select_id(bid)
        try:
            proposal = validate_proposal(raw)
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
        result = self.predict(bid, "none")
        plan, baseline = result["plan"], result["baseline"]
        terms = self._rate_terms(bid, proposal)
        active = [k for k in ("coupon", "points") if proposal[k+"_pct"]]
        if proposal["gift_value_krw"]:
            active.append("gift")
        notes = []
        increments = []
        for kind in active:
            if kind == "gift":
                single = self.predictor.predict(bid, "gift")
                increments.append((single["delta_units"], single["delta_profit_krw"]))
                notes.append("사은품은 제공 여부로 예측하며 제안가는 구매자 액면 혜택에 반영합니다.")
            else:
                rate = proposal[kind+"_pct"]
                units, profit = self.predictor.predict_rate(bid, kind, rate, proposal["terms_basis"])
                increments.append((units - baseline["units"], profit - baseline["profit_krw"]))
                if grid_code(kind, rate) not in self.settings:
                    label = "즉시할인" if kind == "coupon" else "구매적립"
                    notes.append(f"{label} {rate:g}%는 실험 요율 사이의 모델 추정입니다.")
        delta = dict(units=math.fsum(x[0] for x in increments), profit_krw=math.fsum(x[1] for x in increments))
        forecast = {k: baseline[k] + delta[k] for k in baseline}
        method = "model"
        if active == ["gift"]:
            method = "gift_presence"
        template = None
        if proposal["card_pct"]:
            method = "unsupported_card"
            result["registered_reference"] = {"forecast": forecast, "delta": delta}
            forecast = dict.fromkeys(baseline)
            delta = dict.fromkeys(baseline)
            notes.insert(0, "카드할인은 구매당 청구할인액을 계산합니다. 방송 모델에서 공헌이익은 미추정입니다.")
        elif len(active) == 1:
            kind = active[0]
            if kind == "gift":
                if (proposal["terms_basis"] == "factual" and plan["actual_offer"] == "gift"
                        and proposal["gift_value_krw"] == plan.get("gift_value_krw")):
                    template = "factual"
            else:
                rate = proposal[kind+"_pct"]
                code = grid_code(kind, rate)
                same_terms = all(terms[kind][key] == plan[key] for key in ("rate_pct","cap_krw","coupon_class"))
                standard = self.predictor.rate_terms(bid, kind, rate, "standard")
                if code == plan["actual_offer"] and same_terms:
                    template = "factual"
                elif code in self.settings and terms[kind] == standard:
                    template = code
        if template:
            exact = self.predict(bid, template)
            result.update(evidence=exact["evidence"], support=exact["support"])
        elif active or proposal["card_pct"]:
            result["support"] = None
        result.update(setting="custom", proposal=proposal,
                      forecast=forecast_amounts(forecast["units"], forecast["profit_krw"], plan["price_krw"]), delta=delta, method=method,
                      comparable=self._comparable(plan, proposal, terms, result["evidence"]["available"]),
                      economics=unit_economics(plan["price_krw"], proposal, terms), note=" ".join(notes))
        return result


def forecast_amounts(units, profit, price):
    """ORD_AMT in the fixed-price TV panel is ORD_CQTY times BASE_PRICE, before returns or coupons."""
    return {"units": units, "profit_krw": profit, "gross_order_value_krw": None if units is None else units * price}
