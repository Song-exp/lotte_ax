"""Serve the fitted TV demand and contribution-profit ensemble using Python's standard library."""

import gzip
import hashlib
import json
import math
from pathlib import Path


DEFAULT_BUNDLE = Path(__file__).resolve().parent / "artifacts/tv_model.json.gz"
FORMAT_VERSION = 1


class _Forest:
    """Portable sklearn histogram gradient boosting regression trees."""

    def __init__(self, spec):
        self.base = spec["intercept"]
        self.link = spec["link"]
        self.trees = spec["trees"]
        # sklearn re-encodes nominal columns separately inside each fitted estimator.
        self.categories = [
            {raw: encoded for encoded, raw in enumerate(column) if raw is not None}
            for column in spec["categories"]
        ]

    def predict(self, row):
        values = list(row)
        for index, mapping in enumerate(self.categories):
            values[index] = mapping.get(values[index])
        total = self.base
        for tree in self.trees:
            node = tree[0]
            while isinstance(node, list):
                feature, split, missing_left, left, right = node
                value = values[feature]
                if value is None:
                    go_left = missing_left
                elif isinstance(split, list):
                    go_left = value in split
                elif isinstance(split, str):
                    # A split at infinity separates observed numeric values from missing values.
                    go_left = split == "+inf"
                else:
                    go_left = value <= split
                node = tree[left if go_left else right]
            total += node
        return math.exp(total) if self.link == "log" else total


class Predictor:
    """One read-only ensemble shared by requests; only the benefit changes in these ten plans."""

    def __init__(self, bundle_path=None):
        with gzip.open(bundle_path or DEFAULT_BUNDLE, "rt", encoding="utf-8") as stream:
            bundle = json.load(stream)
        if bundle["format_version"] != FORMAT_VERSION:
            raise ValueError("Unsupported TV model artifact")
        self.model_version = bundle.pop("model_version")
        encoded = json.dumps(bundle, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if self.model_version != "tv-" + hashlib.sha256(encoded).hexdigest()[:16]:
            raise ValueError("TV artifact contents do not match its model version")
        self._plans = {int(key): plan for key, plan in bundle["plans"].items()}
        self.plan_ids = frozenset(self._plans)
        self._terms = bundle["settings"]
        self.settings = ("factual", *self._terms)
        self._index = {name: i for i, name in enumerate(bundle["features"])}
        self._classes = bundle["coupon_classes"]
        self._components = {name: _Forest(spec) for name, spec in bundle["components"].items() if spec is not None}
        self._fallback_prior = bundle["fallback_prior_units"]

    def _evaluate(self, plan, terms):
        benefit = terms["benefit"]
        row = list(plan["contexts"][benefit])
        rate = terms["rate_pct"] or 0
        cap = terms["cap_krw"] or 0
        price = row[self._index["BASE_PRICE"]]
        row[self._index["offer_rate_pct"]] = rate
        row[self._index["offer_cap_krw"]] = cap
        row[self._index["coupon_class"]] = self._classes[terms["coupon_class"] or "none"]
        row[self._index["effective_unit_benefit_rate"]] = min(rate, 100 * cap / price)
        historical = row[self._index["historical_unit_estimate"]]
        prior = max(1.0, self._fallback_prior if historical is None else historical)
        components = self._components
        units = (components["units"].predict(row) + prior * components["multiplier"].predict(row)) / 2
        profit = units * price * components["margin"].predict(row)
        if "zero_profit" in components:
            profit += components["zero_profit"].predict(row)
        return units, profit

    def predict(self, broadcast_id, offer):
        """Forecast the requested and unregistered plan with the same as-of context."""
        if type(broadcast_id) is not int or broadcast_id not in self.plan_ids:
            raise ValueError("Unknown demo broadcast ID")
        if not isinstance(offer, str) or offer not in self.settings:
            raise ValueError("Unknown registered offer setting")
        plan = self._plans[broadcast_id]
        baseline_units, baseline_profit = self._evaluate(plan, self._terms["none"])
        if offer == "none":
            units, profit = baseline_units, baseline_profit
        else:
            terms = plan["factual"] if offer == "factual" else self._terms[offer]
            units, profit = self._evaluate(plan, terms)
        return dict(predicted_units=units, predicted_profit_krw=profit,
                    baseline_units=baseline_units, baseline_profit_krw=baseline_profit,
                    delta_units=units-baseline_units, delta_profit_krw=profit-baseline_profit)

    def rate_terms(self, bid, benefit, rate, basis):
        """Preserve factual terms within that same benefit family, or use the common study terms."""
        if benefit not in ("coupon", "points") or basis not in ("factual", "standard"):
            raise ValueError("Unsupported rate or terms basis")
        if type(rate) not in (int, float) or not 0 <= rate <= {"coupon": 15, "points": 7}[benefit]:
            raise ValueError("Rate outside the planner range")
        plan = self._plans[bid]
        original = plan["factual"]
        template = original if basis == "factual" and original["benefit"] == benefit else self._terms[benefit+"5"]
        return {**template, "rate_pct": rate}

    def predict_rate(self, bid, benefit, rate, basis):
        """Evaluate a single numeric rate in the trained trees, at the same broadcast context."""
        terms = self.rate_terms(bid, benefit, rate, basis)
        plan = self._plans[bid]
        return self._evaluate(plan, terms if rate else self._terms["none"])
