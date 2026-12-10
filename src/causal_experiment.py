"""Clean-window, covariate-weighted stacked DiD for the full POS extract."""

from dataclasses import dataclass
from datetime import date, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl

from src.causal_eda import MAIN_ARMS, START, merge_blocks
from src.promo_types import load_promos


YEAR_END = date(2025, 12, 31)
DAYS = (YEAR_END - START).days + 1
TRAIN_STOP = (date(2025, 10, 1) - START).days
HOLDOUT_STOP = (date(2025, 12, 1) - START).days
ARMS = [*MAIN_ARMS, "pay"]
OUTCOMES = ["units", "revenue"]
HOLIDAYS = {
    "2025-01-01", "2025-01-27", "2025-01-28", "2025-01-29", "2025-01-30",
    "2025-03-01", "2025-03-03", "2025-05-05", "2025-05-06", "2025-06-03",
    "2025-06-06", "2025-08-15", "2025-10-03", "2025-10-05", "2025-10-06",
    "2025-10-07", "2025-10-08", "2025-10-09", "2025-12-25",
}
FEATURES = ["log_pre_sales", "pre_trend", "log_normal_price", "log_store_slot_coverage"]


def _day(value):
    return (value - START).days


def _read_master(root):
    return (pl.read_csv(root / "data/raw_convenience/B4_ITEM_DV_INFO.csv", infer_schema_length=0)
            .select(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6),
                    category=pl.col("ITEM_MDDV_NM").str.strip_chars().replace("", None),
                    large_category=pl.col("ITEM_LRDV_NM").str.strip_chars().replace("", None))
            .group_by("item").agg(
                category=pl.col("category").drop_nulls().unique().sort().first(),
                categories=pl.col("category").drop_nulls().n_unique(),
                large_category=pl.col("large_category").drop_nulls().unique().sort().first(),
                large_categories=pl.col("large_category").drop_nulls().n_unique(),
            ).with_columns(
                category=pl.when(pl.col("categories") == 1).then(pl.col("category")),
                large_category=pl.when(pl.col("large_categories") == 1).then(pl.col("large_category")),
            ))


B5_SCHEMA = {"행사기준": pl.String, "행사정보코드": pl.String, "행사코드": pl.Int64, "행사명": pl.String,
             "행사개시일": pl.Datetime("us"), "행사종료일": pl.Datetime("us"), "대분류": pl.String, "상품코드": pl.String,
             "상품명": pl.String, "행사원가": pl.Float64, "행사매가": pl.Int64, "할인매가": pl.Float64,
             "행사형태": pl.String, "행사유형": pl.String, "정산방식": pl.String}


def convert_b5(source, target):
    """B5 Excel → parquet with fixed column types (codes stay text so leading zeros survive)."""
    from openpyxl import load_workbook

    workbook = load_workbook(source, read_only=True, data_only=True)
    try:
        rows = [row for sheet in workbook.worksheets for row in sheet.iter_rows(min_row=2, values_only=True)]
        head = next(workbook.worksheets[0].iter_rows(max_row=1, values_only=True))
    finally:
        workbook.close()
    assert list(head) == list(B5_SCHEMA), f"unexpected B5 columns: {head}"
    frame = pl.DataFrame({h: pl.Series(h, [r[k] for r in rows], dtype=t, strict=False) for k, (h, t) in enumerate(B5_SCHEMA.items())})
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(target)


def load_inputs(root, paths):
    from openpyxl import load_workbook

    root = Path(root)
    source, = (root / "data/raw_convenience").glob("B5*.xlsx")
    converted = root / "data/processed/b5_raw.parquet"
    if not converted.exists():
        convert_b5(source, converted)
    workbook = load_workbook(source, read_only=True, data_only=True)
    try:
        source_rows = sum(sheet.max_row - 1 for sheet in workbook.worksheets if sheet.max_row)
    finally:
        workbook.close()
    cached = pl.read_parquet(converted)
    if source_rows != cached.height:
        raise ValueError("B5 Excel data rows and converted parquet counts differ.")
    promo = load_promos(converted, include_event_code=True)
    master = _read_master(root)
    items = (pl.scan_parquet(paths).filter("valid_item").select("item").unique()
             .collect().sort("item").join(master, on="item", how="left", validate="1:1")
             .with_row_index("i"))
    promo_audit = pl.DataFrame({
        "check": ["B5 원본 행", "B5 변환본 행", "날짜·테스트·관측기간 검사 통과", "POS SKU와 연결",
                  "POS SKU", "중분류 미매칭·충돌 SKU"],
        "rows": [source_rows, cached.height, promo.height,
                 promo.filter(pl.col("item").is_in(items["item"].implode())).height,
                 items.height, items["category"].null_count()],
    })
    price_history = (pl.read_csv(root / "data/raw_convenience/A7_NP_ITEM_INFO.csv", infer_schema_length=0)
                     .select(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6),
                             known=pl.col("ST_YMD").str.replace_all("-", "").str.to_date("%Y%m%d", strict=False),
                             price=pl.col("ST_SLEM_AMT").str.replace_all(",", "").cast(pl.Float64, strict=False))
                     .filter(pl.col("known").is_not_null(), pl.col("price") > 0)
                     .group_by("item", "known").agg(price=pl.col("price").median()).sort("known"))
    return items, promo, price_history, promo_audit


@dataclass
class DailyPanel:
    values: np.ndarray
    coverage: np.ndarray
    observed_days: np.ndarray
    store_band_coverage: np.ndarray | None = None


def read_daily(paths, items, size=None, slot=None, *, include_unclassified=True, store_band_coverage=False,
               where=None, columns=("units", "revenue")):
    """`where` adds a row filter (e.g. weekday, channel); `columns` picks the two panel outcomes."""
    scan = pl.scan_parquet(paths).filter("valid_item")
    if where is not None:
        scan = scan.filter(where)
    if tuple(columns) != ("units", "revenue"):
        scan = scan.with_columns(pl.col(c).alias(o) for c, o in zip(columns, OUTCOMES))
    if not include_unclassified:
        scan = scan.filter(pl.col("size") < 3)
    if size is not None:
        scan = scan.filter(pl.col("size") == size)
    if slot is not None:
        scan = scan.filter(pl.col("slot") == slot)
    band_columns = [f"stores_{size}" for size in range(3)] if store_band_coverage else []
    band_counts = [pl.col("stores").filter(pl.col("size") == size).sum().alias(column)
                   for size, column in enumerate(band_columns)]
    data = (scan.group_by("item", "day").agg(pl.col("units", "revenue", "bad_y", "stores").sum(), *band_counts)
            .collect(engine="streaming").join(items.select("item", "i"), on="item", validate="m:1")
            .with_columns(d=(pl.col("day").cast(pl.String).str.to_date("%Y%m%d") - pl.lit(START)).dt.total_days()))
    i, d = data["i"].to_numpy(), data["d"].to_numpy()
    days = np.zeros(DAYS, bool)
    days[d] = True
    values = np.zeros((items.height, DAYS, len(OUTCOMES)))
    values[:, ~days] = np.nan
    values[i, d] = data.select(OUTCOMES).to_numpy()
    values[i[data["bad_y"].to_numpy() > 0], d[data["bad_y"].to_numpy() > 0]] = np.nan
    coverage = np.zeros((items.height, DAYS), dtype=np.float32)
    coverage[i, d] = data["stores"].to_numpy()
    stores_by_band = None
    if band_columns:
        stores_by_band = np.zeros((items.height, DAYS, len(band_columns)), dtype=np.float32)
        stores_by_band[i, d] = data.select(band_columns).to_numpy()
    return DailyPanel(values, coverage, days, stores_by_band)


@dataclass
class Programs:
    events: list
    any_promo: np.ndarray
    pay: np.ndarray
    terms: np.ndarray
    terms_arm: np.ndarray
    terms_depth: np.ndarray


def _depth_band(depth):
    if depth is None or not np.isfinite(depth):
        return "미상"
    return "15% 미만" if depth < .15 else "15–30% 미만" if depth < .30 else "30% 이상"


def build_programs(items, promo):
    index = {item: i for i, item in enumerate(items["item"])}
    promo = promo.filter(pl.col("item").is_in(items["item"].implode()))
    ordinary = merge_blocks(promo).to_dicts()
    pay_rows = promo.filter(pl.col("arm") == "pay")
    pay_events = merge_blocks(pay_rows).to_dicts() if pay_rows.height else []
    any_promo = np.zeros((items.height, DAYS), dtype=bool)
    pay = np.zeros_like(any_promo)
    terms = np.zeros_like(any_promo, dtype=np.int32)
    signatures = {}
    terms_arm, terms_depth = ["off"], ["미상"]
    registrations = {}
    for row in promo.iter_rows(named=True):
        i = index[row["item"]]
        a, b = _day(row["start"]), _day(row["end"]) + 1
        any_promo[i, a:b] = True
        if row["arm"] == "pay":
            pay[i, a:b] = True
            continue
        registrations.setdefault(row["item"], []).append(row)
        if row["arm"] not in MAIN_ARMS:
            terms[i, a:b] = -1
            continue
        key = (row["arm"], row["nm"], row["price"], row["disc_price"], row["eff_disc"])
        if key not in signatures:
            signatures[key] = len(terms_arm)
            terms_arm.append(row["arm"])
            terms_depth.append(_depth_band(row["eff_disc"]))
        code = signatures[key]
        current = terms[i, a:b]
        terms[i, a:b] = np.where((current == 0) | (current == code), code, -1)
    events = []
    for is_pay, rows in [(False, ordinary), (True, pay_events)]:
        for row in rows:
            if not is_pay and row["arm"] == "pay":
                continue  # Count pure payment blocks through the add-on design.
            day = _day(row["start"])
            arm = "pay" if is_pay else row["arm"]
            depth = None
            if arm == "disc_uncond":
                active = [r["eff_disc"] for r in registrations.get(row["item"], [])
                          if r["start"] <= row["start"] + timedelta(days=27) and r["end"] >= row["start"]]
                if active and all(v is not None and np.isfinite(v) for v in active) and len(set(active)) == 1:
                    depth = active[0]
            events.append({**row, "id": f"{'P' if is_pay else 'S'}{row['onset_id']}",
                           "i": index[row["item"]], "day": day, "end_day": _day(row["end"]),
                           "arm": arm, "depth": _depth_band(depth)})
    return Programs(events, any_promo, pay, terms, np.array(terms_arm), np.array(terms_depth))


class Design:
    """All comparison eligibility uses observable, fixed pre-period features."""

    def __init__(self, items, panel, programs, price_history, *, excluded_category_groups=()):
        self.items = items
        self.panel = panel
        self.programs = programs
        self.category = np.array(items["category"].fill_null("").to_list())
        self.large_category = np.array(items["large_category"].fill_null("").to_list())
        self._related_categories = {}
        for group in excluded_category_groups:
            for category in group:
                self._related_categories.setdefault(category, set()).update(group)
        self._features = {}
        self._matching_profiles = {}
        self._category_pools = {}
        index = {item: i for i, item in enumerate(items["item"])}
        self.prices = [(index[item], _day(t), price) for item, t, price in price_history.iter_rows()
                       if item in index]

    def pre(self, day):
        if day in self._features:
            return self._features[day]
        units, rev = self.panel.values[:, :, 0], self.panel.values[:, :, 1]
        n_weeks = day // 7
        history = units[:, day - n_weeks * 7:day].reshape(len(units), n_weeks, 7).sum(axis=2)
        pre4 = history[:, -4:]
        valid = np.isfinite(history)
        stable = np.divide((history > 0).sum(axis=1), valid.sum(axis=1),
                           out=np.zeros(len(units)), where=valid.any(axis=1)) >= .8
        base = pre4.mean(axis=1)
        trend = (pre4[:, -2:].sum(axis=1) - pre4[:, :2].sum(axis=1)) / np.maximum(2 * base, 1)
        start = day - 28
        u, r = units[:, start:day], rev[:, start:day]
        eligible = (~self.programs.any_promo[:, start:day]) & (u > 0) & (r > 0)
        price = np.full(len(units), np.nan)
        source = np.full(len(units), "미상", dtype="U8")
        for i, known, value in self.prices:
            if known >= day:
                break
            price[i], source[i] = value, "과거 A7"
        priced = eligible.sum(axis=1) >= 7
        price[priced] = np.nanmedian(np.divide(r[priced], u[priced], where=eligible[priced],
                                              out=np.full_like(r[priced], np.nan)), axis=1)
        source[priced] = "사전 POS"
        stores = self.panel.coverage[:, start:day].mean(axis=1)
        features = np.column_stack([np.log1p(np.maximum(base, 0)), trend, np.log(price), np.log1p(stores)])
        result = (stable, (pre4 > 0).all(axis=1), base, price, source, features)
        self._features[day] = result
        return result

    def fit_bands(self, matches):
        pairs = {(r["i"], r["day"]) for r in matches}
        base = [self.pre(day)[2][i] for i, day in sorted(pairs)]
        price = [self.pre(day)[3][i] for i, day in sorted(pairs)]
        price = [x for x in price if np.isfinite(x)]
        return {"demand": np.quantile(base, [1 / 3, 2 / 3]), "price": np.quantile(price, [1 / 3, 2 / 3])}

    def _category_pool(self, category, large_category, scope):
        key = (category, large_category, scope)
        if key not in self._category_pools:
            if scope == "same_category":
                allowed = (self.category == category) & (self.large_category == large_category)
            elif scope == "other_category":
                allowed = (self.category != category) & (self.large_category == large_category)
            else:
                excluded = self._related_categories.get(large_category, {large_category})
                allowed = (self.category != category) & ~np.isin(self.large_category, ["", *excluded])
            self._category_pools[key] = allowed & (self.category != "") & (large_category != "")
        return self._category_pools[key]

    def _matching_profile(self, day):
        if day not in self._matching_profiles:
            base = self.pre(day)[2]
            weekly = self.panel.values[:, day - 28:day, 0].reshape(len(base), 4, 7).sum(axis=2)
            relative = weekly / np.maximum(base, 1)[:, None]
            shares = np.empty((len(base), 0))
            if self.panel.store_band_coverage is not None:
                band_totals = self.panel.store_band_coverage[:, day - 28:day].sum(axis=1)
                shares = band_totals / np.maximum(band_totals.sum(axis=1, keepdims=True), 1)
            self._matching_profiles[day] = relative, shares
        return self._matching_profiles[day]

    def _control_weights(self, day, features, i, controls, use_weights, profile_matching):
        if not use_weights and not profile_matching:
            return controls, np.full(len(controls), 1 / len(controls))
        delta = features[controls] - features[i]
        price_missing = np.isfinite(features[controls, 2]) != np.isfinite(features[i, 2])
        levels = np.abs(delta[:, 0]) <= np.log(4)
        controls, delta, price_missing = controls[levels], delta[levels], price_missing[levels]
        if not len(controls):
            return controls, np.array([])
        scaled = np.nan_to_num(delta / [np.log(2), .5, np.log(2), np.log(2)])
        distance = (scaled ** 2).sum(axis=1) + price_missing
        if profile_matching:
            weekly, shares = self._matching_profile(day)
            distance += (((weekly[controls] - weekly[i]) / .5) ** 2).mean(axis=1)
            distance += (((shares[controls] - shares[i]) / .35) ** 2).sum(axis=1)
            nearest = np.argsort(distance, kind="stable")[:30]
            controls, distance = controls[nearest], distance[nearest]
        if not use_weights:
            return controls, np.full(len(controls), 1 / len(controls))
        weight = np.exp(-.5 * np.minimum(distance if not profile_matching else distance - distance.min(), 80))
        return controls, weight / weight.sum()

    def matches(self, *, layer="A", gap=28, cutoff=DAYS, other_category=False,
                weighted=True, placebo=False, arm_set=ARMS, controls_mode="all", control_scope="same_category",
                profile_matching=False):
        if other_category:
            control_scope = "other_category"
        if control_scope not in {"same_category", "other_category", "screened"}:
            raise ValueError(f"Unknown control scope: {control_scope}")
        profile_matching = profile_matching or control_scope == "screened"
        results, audit = [], []
        programs = self.programs
        pool_cache = {}
        for event in programs.events:
            if event["arm"] not in arm_set and event["arm"] != "mixed_or_excluded":
                continue
            r = event.copy()
            i, day, end_day, arm = (r[k] for k in ["i", "day", "end_day", "arm"])
            if day >= cutoff:
                continue
            if placebo:
                if arm not in MAIN_ARMS or not r["pure28"] or r["duration"] < 28:
                    continue
                day, end_day = day - 28, day - 1
                r.update(day=day, end_day=end_day)
            pay = arm == "pay"
            need_pre = max(gap, 28)
            stop = day + 28 if layer == "A" else end_day + 29
            if day < max(need_pre, _day(date(2025, 2, 1))) or stop > cutoff:
                reason = "관측창 경계"
            elif not r["pure28"] or arm not in arm_set:
                reason = "혼합·기타 유형"
            elif r["duration"] < 28 or (layer == "B" and (pay or r["duration"] > 31 or r["gap_after"] < 28)):
                reason = "행사 길이·종료 후 재행사"
            elif (programs.pay if pay else programs.any_promo)[i, day - gap:day].any():
                reason = "직전 무행사 기간 부족"
            elif placebo and programs.any_promo[i, day:stop].any():
                reason = "위약 창의 실제 행사"
            elif not self.category[i] or not self.large_category[i]:
                reason = "상품 중분류 미상"
            elif not np.isfinite(self.panel.values[i, day - need_pre:stop]).all():
                reason = "필수 결과 관측 누락"
            else:
                stable, all4, base, price, src, feature = self.pre(day)
                if not stable[i]:
                    reason = "사전 판매주 80% 미달"
                elif not all4[i]:
                    reason = "사전 4주 연속 판매 미달"
                elif base[i] < 10:
                    reason = "사전 주평균 10개 미달"
                else:
                    left = day - need_pre
                    key = (day, stop, pay)
                    if key not in pool_cache:
                        clean = ~(programs.pay if pay else programs.any_promo)[:, left:stop].any(axis=1)
                        available = np.isfinite(self.panel.values[:, left:stop]).all(axis=(1, 2))
                        pool_cache[key] = clean & available & stable & all4 & (base >= 10)
                    candidate = pool_cache[key] & self._category_pool(
                        self.category[i], self.large_category[i], control_scope
                    )
                    if controls_mode == "never":
                        candidate &= ~programs.any_promo.any(axis=1)
                    elif controls_mode == "later":
                        candidate &= ~programs.any_promo[:, :left].any(axis=1) & programs.any_promo[:, stop:].any(axis=1)
                    reason = "동일 범위 무행사 대조군 없음"
                    if pay:
                        schedule = programs.terms[:, left:stop]
                        first = schedule[:, 0]
                        if first[i] < 0 or not (schedule[i] == first[i]).all():
                            reason = "기저 행사 상태·조건 변경"
                            candidate[:] = False
                        else:
                            same_terms = (schedule == first[:, None]).all(axis=1) & (first >= 0)
                            candidate &= (same_terms & (programs.terms_arm[first] == programs.terms_arm[first[i]])
                                          & (programs.terms_depth[first] == programs.terms_depth[first[i]]))
                            r["base_arm"] = programs.terms_arm[first[i]]
                    candidate[i] = False
                    controls = np.flatnonzero(candidate)
                    candidates = len(controls)
                    if candidates:
                        controls, weights = self._control_weights(day, feature, i, controls, weighted, profile_matching)
                        reason = "사용" if len(controls) else "사전 판매 규모 겹침 부족"
                        if len(controls):
                            r.update(controls=controls, weights=weights, candidates=candidates,
                                     category=self.category[i], base=base[i], price=price[i], price_source=src[i],
                                     control_scope=control_scope,
                                     holiday=any((START + timedelta(days=v)).isoformat() in HOLIDAYS
                                                 for v in range(day, day + 28)))
                            results.append(r)
            audit.append({"arm": arm, "id": r["id"], "month": (START + timedelta(days=day)).month, "reason": reason})
        return results, pl.DataFrame(audit, schema={"arm": pl.String, "id": pl.String,
                                                  "month": pl.Int64, "reason": pl.String})


def _ranges(r, layer):
    day, stop = r["day"], r["end_day"] + 1
    first = [(day + e * 7, day + (e + 1) * 7) for e in range(-4, 4)]
    if layer == "A":
        return first
    return first + [(day + 28, stop)] + [(stop + e * 7, stop + (e + 1) * 7) for e in range(4)]


def _statistics(cumulative, indices, ranges, transform):
    left, right = np.asarray(ranges).T
    values = cumulative[indices[:, None], right] - cumulative[indices[:, None], left]
    if transform:
        values = np.log1p(np.maximum(values, 0))  # Negative paths are filtered before this call.
    return values - values[:, 3:4] * ((right - left) / 7)[None, :, None], values


@dataclass
class Effects:
    events: list
    point: np.ndarray
    boot_sku: np.ndarray
    boot_category: np.ndarray
    actual: np.ndarray
    counterfactual: np.ndarray
    controls: list
    draws_sku: np.ndarray
    draws_category: np.ndarray


def estimate(panel, matches, category, *, layer="A", transform=False, n_boot=299):
    """Cluster multiplier bootstrap, holding the pre-selected comparison rule fixed."""
    cumulative = np.pad(np.nan_to_num(panel.values).cumsum(axis=1), ((0, 0), (1, 0), (0, 0)))
    missing = np.pad((~np.isfinite(panel.values).all(axis=2)).cumsum(axis=1), ((0, 0), (1, 0)))
    rng = np.random.default_rng(20251120)
    draws_sku = rng.exponential(size=(len(category), n_boot)).astype(np.float32)
    _, category_index = np.unique(category, return_inverse=True)
    draws_category = rng.exponential(size=(category_index.max() + 1, n_boot)).astype(np.float32)
    events, points, skus, categories, actual, baseline, controls = [], [], [], [], [], [], []
    bins = 8 if layer == "A" else 13
    for r in matches:
        i, c, w = r["i"], r["controls"], r["weights"]
        ranges = _ranges(r, layer)
        left, right = np.asarray(ranges).T
        observed = ~((missing[c[:, None], right] - missing[c[:, None], left]) > 0).any(axis=1)
        if ((missing[i, right] - missing[i, left]) > 0).any():
            continue
        c, w = c[observed], w[observed]
        if not len(c):
            continue
        indices = np.r_[i, c]
        if transform:
            _, raw = _statistics(cumulative, indices, ranges, False)
            nonnegative = (raw >= 0).all(axis=(1, 2))
            if not nonnegative[0]:
                continue
            c, w = c[nonnegative[1:]], w[nonnegative[1:]]
            indices = np.r_[i, c]
            if not len(c):
                continue
        w = w / w.sum()
        delta, raw = _statistics(cumulative, indices, ranges, transform)
        t, c_delta = delta[0], delta[1:]
        point = t - np.einsum("c,ctm->tm", w, c_delta)
        events.append(r)
        points.append(point)
        actual.append(raw[0])
        baseline.append(raw[0] - point)
        controls.append(c)
        for target, multiplier, codes in [(skus, draws_sku, indices),
                                          (categories, draws_category, category_index[indices])]:
            first, other = codes[0], codes[1:]
            if not n_boot:
                target.append(np.empty((0, bins, len(OUTCOMES))))
            elif (other == first).all():
                target.append(multiplier[first, :, None, None] * point)
            else:
                bw = multiplier[other].T * w
                boot_control = ((bw @ c_delta.reshape(len(c), -1)) / bw.sum(axis=1, keepdims=True))
                target.append(multiplier[first, :, None, None]
                              * (t - boot_control.reshape(n_boot, bins, len(OUTCOMES))))
    shape = (-1, bins, len(OUTCOMES))
    boot_shape = (len(points), n_boot, bins, len(OUTCOMES))
    return Effects(events, np.asarray(points).reshape(shape), np.asarray(skus).reshape(boot_shape),
                   np.asarray(categories).reshape(boot_shape), np.asarray(actual).reshape(shape),
                   np.asarray(baseline).reshape(shape), controls, draws_sku,
                   draws_category[category_index])


PERIODS = {
    "A": {"pre_-4": [0], "pre_-3": [1], "pre_-2": [2], "pre_-1": [3],
          "week_1": [4], "week_2": [5], "week_3": [6], "week_4": [7],
          "first_28": list(range(4, 8))},
    "B": {"full_event": list(range(4, 9)), "after_1": [9], "after_2": [10],
          "after_3": [11], "after_4": [12], "after_28": list(range(9, 13)),
          "net": list(range(4, 13))},
}


def _band(value, limits):
    if not np.isfinite(value):
        return "미상"
    return ["낮음", "중간", "높음"][int(np.searchsorted(limits, value, side="left"))]


def event_context(r, bands):
    demand = _band(r["base"], bands["demand"])
    return {"중분류": r["category"], "기준 판매 규모": demand,
            "정상가": _band(r["price"], bands["price"]),
            "중분류 × 기준 판매": f"{r['category']} | {demand}",
            "공휴일": "포함" if r["holiday"] else "미포함",
            **({"등록 할인율": r["depth"]} if r["arm"] == "disc_uncond" else {}),
            **({"기저 행사": r.get("base_arm", "미상")} if r["arm"] == "pay" else {})}


def grouped_indices(events, bands=None, dimensions=None):
    groups = {}
    for j, r in enumerate(events):
        contexts = {"전체": "전체"}
        if bands is not None:
            contexts.update(event_context(r, bands))
        if dimensions is not None:
            contexts = {axis: value for axis, value in contexts.items() if axis in dimensions}
        for axis, value in contexts.items():
            groups.setdefault((r["arm"], axis, value), []).append(j)
    return groups


def summarize(effects, groups, *, layer="A", period_names=None, arm_set=ARMS):
    periods = PERIODS[layer]
    if period_names is not None:
        periods = {k: periods[k] for k in period_names}
    rows = []
    for (arm, axis, context), group_idx in sorted(groups.items()):
        if arm not in arm_set:
            continue
        idx = np.asarray(group_idx)
        treated_items = np.array([effects.events[k]["i"] for k in idx])
        control_items = np.unique(np.concatenate([effects.controls[k] for k in idx]))
        categories = {effects.events[k]["category"] for k in idx}
        n_t = len(np.unique(treated_items))
        n_c = len(control_items)
        style = "중분류" if len(categories) >= 10 else "SKU"
        supported = n_t >= 5 and n_c >= 5
        if supported and effects.boot_sku.shape[1]:
            boot = effects.boot_category if style == "중분류" else effects.boot_sku
            weights = effects.draws_category if style == "중분류" else effects.draws_sku
            estimates = boot[idx].sum(axis=0) / weights[treated_items].sum(axis=0)[:, None, None]
        else:
            estimates = None
        point = effects.point[idx].mean(axis=0)
        base = effects.counterfactual[idx].mean(axis=0)
        actual = effects.actual[idx].mean(axis=0)
        for period, parts in periods.items():
            mean = point[parts].sum(axis=0)
            b = base[parts].sum(axis=0)
            y = actual[parts].sum(axis=0)
            interval = np.quantile(estimates[:, parts].sum(axis=1), [.025, .975], axis=0) if estimates is not None else None
            for m, outcome in enumerate(OUTCOMES):
                rows.append({"arm": arm, "axis": axis, "context": context, "period": period,
                             "outcome": outcome, "events": len(idx), "treated_skus": n_t,
                             "control_skus": n_c, "categories": len(categories), "cluster": style,
                             "supported": supported, "effect": float(mean[m]) if supported else None,
                             "low": float(interval[0, m]) if interval is not None else None,
                             "high": float(interval[1, m]) if interval is not None else None,
                             "baseline": float(b[m]) if supported else None,
                             "actual": float(y[m]) if supported else None,
                             "lift_pct": float(100 * mean[m] / b[m]) if supported and b[m] > 0 else None})
    return pl.DataFrame(rows, schema={
        "arm": pl.String, "axis": pl.String, "context": pl.String, "period": pl.String,
        "outcome": pl.String, "events": pl.Int64, "treated_skus": pl.Int64, "control_skus": pl.Int64,
        "categories": pl.Int64, "cluster": pl.String, "supported": pl.Boolean,
        "effect": pl.Float64, "low": pl.Float64, "high": pl.Float64, "baseline": pl.Float64,
        "actual": pl.Float64, "lift_pct": pl.Float64,
    })


def store_time_results(paths, design, matches, *, include_unclassified=True):
    """Compute outcomes on the same registered events by pre-frozen store band and time."""
    schedules = [(0, "06–10시"), (1, "11–15시"), (2, "16–21시"), (3, "22–05시")]
    sizes = [(0, "소형"), (1, "중형"), (2, "대형"), (3, "1월 정보 부족")]
    if not include_unclassified:
        sizes = sizes[:3]
    contexts = [("점포 규모", label, size, None) for size, label in sizes]
    contexts += [("시간대", label, None, slot) for slot, label in schedules]
    contexts += [("점포 규모 × 시간대", f"{label} | {hours}", size, slot)
                 for (size, label), (slot, hours) in product(sizes[:3], schedules)]
    result, coverage = [], []
    for axis, label, size, slot in contexts:
        panel = read_daily(paths, design.items, size, slot, include_unclassified=include_unclassified)
        coverage.append({"axis": axis, "context": label, "observed_days": int(panel.observed_days.sum()),
                         "net_units": float(np.nansum(panel.values[:, :, 0])),
                         "net_revenue": float(np.nansum(panel.values[:, :, 1]))})
        results = estimate(panel, matches, design.category, n_boot=199)
        groups = {(arm, axis, label): ids for (arm, _, _), ids in grouped_indices(results.events).items()}
        result.append(summarize(results, groups, period_names=["first_28"]))
    return pl.concat(result), pl.DataFrame(coverage)
