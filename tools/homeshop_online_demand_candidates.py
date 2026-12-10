"""Planning-time EC/ETV demand forecasts at channel × merchandise group × day."""

from math import tau

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from homeshop_content_models import ONLINE_TARGETS, online_design
from homeshop_content_online_features import CONTENT, GROUPS


VARIANTS = ("scaled_ridge", "traffic_rate", "scaled_boost", "channel_ridge", "learned_traffic", "trend_ridge")
LABELS = {
    "scaled_ridge": "채널·중분류 규모 보정 릿지",
    "traffic_rate": "사전 방문량당 판매·이익 릿지",
    "scaled_boost": "채널·중분류 규모 보정 부스팅",
    "channel_ridge": "EC·ETV 채널별 독립 보정 릿지",
    "learned_traffic": "예측 세션 × 학습 세션당 순수량·이익",
    "trend_ridge": "채널·중분류별 장기 추세 릿지",
}
C = pl.col
HISTORY = GROUPS["traffic"] + GROUPS["demand"] + GROUPS["offer_history"]
TRAFFIC_COL = "sessions_mean_7d"
SCALE_COLS = ["unit_scale", "profit_scale", "traffic_scale"]


def training_scales(train, test):
    """Estimate magnitudes once per training fold; retain an overall fallback for new content."""
    expressions = [C(ONLINE_TARGETS[0]).abs().mean().alias("unit_scale"),
                   C(ONLINE_TARGETS[1]).abs().mean().alias("profit_scale"),
                   C(TRAFFIC_COL).median().alias("traffic_scale")]
    group_stats = train.group_by(CONTENT).agg(expressions)
    overall = train.select(expressions).row(0)
    fallback = np.array([v if v is not None and np.isfinite(v) and v > 0 else 1.0 for v in overall])
    scales = []
    for frame in (train, test):
        values = (frame.select(CONTENT).join(group_stats, on=CONTENT, how="left", validate="m:1", maintain_order="left")
                  .select(SCALE_COLS).to_numpy())
        scales.append(np.where(np.isfinite(values) & (values > 0), values, fallback))
    return scales


def demand_history(frame, scale):
    unit, profit, traffic = scale.T
    denominators = {"sessions_mean_7d": traffic, "sessions_same_weekday_4w": traffic,
                    "mature_units_mean_28d": unit, "mature_units_change_7v28": unit,
                    "mature_profit_mean_28d": profit}
    history = {}
    for field in HISTORY:
        values = frame[field].to_numpy()
        history[field] = np.log1p(values) if field == "days_since_registered" else values / denominators.get(field, 1)
    # Average the 7-day and same-weekday estimates when present. At a cold start the reference is one.
    exposures = np.column_stack([history["sessions_mean_7d"], history["sessions_same_weekday_4w"]])
    known = np.isfinite(exposures) & (exposures > 0)
    total = np.where(known, exposures, 0).sum(axis=1)
    counts = known.sum(axis=1)
    expected_traffic = np.divide(total, counts, out=np.ones(len(frame)), where=counts > 0)
    return np.column_stack([history[field] for field in HISTORY]), expected_traffic


def tree_design(frame):
    category = frame.select(pl.concat_str(*CONTENT, separator="/"), C("registered_benefit"),
                            C("COUPON_DIV_CODE").fill_null("none"), C("weekday").cast(pl.String))
    day = C("DATE")
    phase = (day.dt.ordinal_day() - 1) * tau / pl.when(day.dt.is_leap_year()).then(366).otherwise(365)
    numeric = frame.select(phase.sin().alias("annual_sin"), phase.cos().alias("annual_cos"),
                           C("DC_SAVU_RATE"), C("MAX_DC_SAVU_AMT"), C("OPRI"))
    return category.to_numpy(), numeric.to_numpy()


def ridge_design(train, test, train_history, test_history):
    enc = DictVectorizer()
    train_offer = enc.fit_transform(online_design(train, True))
    test_offer = enc.transform(online_design(test, True))
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    scaler = StandardScaler()
    ridge_train = sparse.hstack([train_offer, scaler.fit_transform(imputer.fit_transform(train_history))], format="csr")
    ridge_test = sparse.hstack([test_offer, scaler.transform(imputer.transform(test_history))], format="csr")
    return ridge_train, ridge_test


def calendar_slopes(frame, center):
    days = frame["DATE"].to_numpy().astype("datetime64[D]").astype(float)
    years = (days - center) / 365.25
    return [{"shared": time, f"channel/{channel}": time, f"category/{category}": time,
             f"content/{channel}/{category}": time}
            for (channel, category), time in zip(frame.select(CONTENT).iter_rows(), years, strict=True)]


def fit_scaled_boost(train, test, train_history, test_history, targets, test_scale, *, units_only=False):
    """Fit the retained scale-adjusted tree on the supplied numeric history block."""
    cats_tr, numeric_tr = tree_design(train)
    cats_te, numeric_te = tree_design(test)
    ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    tree_train = np.column_stack((ordinal.fit_transform(cats_tr), numeric_tr, train_history))
    tree_test = np.column_stack((ordinal.transform(cats_te), numeric_te, test_history))
    losses = ("poisson",) if units_only else ("poisson", "squared_error")
    pred = np.empty((len(test), len(losses)), dtype=float)
    with threadpool_limits(limits=1):
        for i, loss in enumerate(losses):
            if np.all(targets[:, i] == 0):
                pred[:, i] = 0
                continue
            model = HistGradientBoostingRegressor(
                loss=loss, max_iter=100, max_leaf_nodes=9, learning_rate=0.06, min_samples_leaf=80,
                l2_regularization=6.0, early_stopping=False, random_state=42,
                categorical_features=list(range(cats_tr.shape[1])))
            model.fit(tree_train, targets[:, i])
            pred[:, i] = model.predict(tree_test) * test_scale[:, i]
    return pred


def predict(train, test):
    """Fit the fixed candidates on mature training rows; columns are units and profit.

    History columns are expected to have been frozen at the campaign planning origin.
    Test identifiers, scheduled offers, dates and historical covariates suffice for prediction.
    """
    if not len(test):
        return {variant: np.empty((0, 2), dtype=float) for variant in VARIANTS}
    train_scale, test_scale = training_scales(train, test)
    train_history, train_traffic = demand_history(train, train_scale)
    test_history, test_traffic = demand_history(test, test_scale)
    targets = train.select(ONLINE_TARGETS).to_numpy() / train_scale[:, :2]
    ridge_train, ridge_test = ridge_design(train, test, train_history, test_history)
    output = {}
    # Jointly learn a relative response over content with sparse observations for individual offers.
    with threadpool_limits(limits=1):
        demand = Ridge(alpha=35, solver="lsqr", tol=1e-7).fit(ridge_train, targets)
        output["scaled_ridge"] = demand.predict(ridge_test) * test_scale[:, :2]
        center = np.median(train["DATE"].to_numpy().astype("datetime64[D]").astype(float))
        enc = DictVectorizer()
        trend_train = sparse.hstack([ridge_train, enc.fit_transform(calendar_slopes(train, center))], format="csr")
        trend_test = sparse.hstack([ridge_test, enc.transform(calendar_slopes(test, center))], format="csr")
        trend = Ridge(alpha=35, solver="lsqr", tol=1e-7).fit(trend_train, targets)
        output["trend_ridge"] = trend.predict(trend_test) * test_scale[:, :2]
        per_channel = np.empty((len(test), 2))
        for channel in test["CHANNEL"].unique():
            local_train = train.filter(C("CHANNEL") == channel)
            if not len(local_train):
                raise ValueError(f"No historical training rows for the separate {channel} model")
            mask = test["CHANNEL"] == channel
            local_test = test.filter(mask)
            tr_scale, te_scale = training_scales(local_train, local_test)
            tr_hist, _ = demand_history(local_train, tr_scale)
            te_hist, _ = demand_history(local_test, te_scale)
            tr_x, te_x = ridge_design(local_train, local_test, tr_hist, te_hist)
            local_y = local_train.select(ONLINE_TARGETS).to_numpy() / tr_scale[:, :2]
            local_model = Ridge(alpha=35, solver="lsqr", tol=1e-7).fit(tr_x, local_y)
            per_channel[mask.to_numpy()] = local_model.predict(te_x) * te_scale[:, :2]
        output["channel_ridge"] = per_channel
        # Weight estimated rates by relative exposure, so a low-exposure day has less leverage.
        rate = Ridge(alpha=35, solver="lsqr", tol=1e-7).fit(
            ridge_train, targets / train_traffic[:, None], sample_weight=train_traffic)
        output["traffic_rate"] = rate.predict(ridge_test) * test_scale[:, :2] * test_traffic[:, None]

        # Sessions are an auxiliary training label. The daily forecast never reads realized test traffic.
        sessions = train["SESSION_CNT"].cast(pl.Float64).to_numpy()
        observed_sessions = np.isfinite(sessions) & (sessions >= 0)
        positive_sessions = observed_sessions & (sessions > 0)
        if not positive_sessions.any():
            raise ValueError("Estimating realized sales per visit requires positive historical session counts")
        relative_sessions = sessions / train_scale[:, 2]
        visits = Ridge(alpha=35, solver="lsqr", tol=1e-7).fit(
            ridge_train[observed_sessions], relative_sessions[observed_sessions])
        estimated_sessions = np.maximum(visits.predict(ridge_test), 0) * test_scale[:, 2]
        # A pooled, regularized rate in the category's native units. Zero-session days inform visits only.
        rate_per_visit = Ridge(alpha=35, solver="lsqr", tol=1e-7).fit(
            ridge_train[positive_sessions], targets[positive_sessions] / relative_sessions[positive_sessions, None],
            sample_weight=relative_sessions[positive_sessions])
        native_rate = rate_per_visit.predict(ridge_test) * test_scale[:, :2] / test_scale[:, [2]]
        output["learned_traffic"] = native_rate * estimated_sessions[:, None]

        output["scaled_boost"] = fit_scaled_boost(train, test, train_history, test_history, targets, test_scale)
    for pred in output.values():
        pred[:, 0] = np.maximum(pred[:, 0], 0)
    return output
