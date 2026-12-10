"""Online category-day demand candidates using history known at campaign launch."""

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits

from homeshop_content_models import ONLINE_TARGETS, online_design
from homeshop_content_online import FOLLOWUP_DAYS, GRAIN
from homeshop_content_online_features import CONTENT, add_history, freeze_at_start


C = pl.col
WEEKDAY = [*CONTENT, "weekday"]
SESSION = "prior_weekday_sessions_8w"
MEANS = ["prior_weekday_units_8w", "prior_weekday_profit_8w"]
UNIT_RATE = "prior_weekday_units_per_1000_sessions_12w"
MARGIN = "prior_weekday_profit_per_unit_12w"
CANDIDATES = ["online_weekday_history", "online_history_ridge", "online_poisson", "online_scaled_boost"]


def prepare(panel, source):
    """Align histories with launch-day information but with the *selling* day's weekday."""
    daily = add_history(panel)
    frozen, _ = freeze_at_start(daily, source)
    # Each weekday occurs exactly once per week in the complete daily panel.
    readings = daily.sort(*WEEKDAY, "DATE").with_columns(
        C("SESSION_CNT").rolling_mean(8, min_samples=3).over(WEEKDAY).alias(SESSION),
        *[C(field).rolling_mean(8, min_samples=3).over(WEEKDAY).alias(name)
          for field, name in zip(ONLINE_TARGETS, MEANS, strict=True)],
        *[C(field).rolling_sum(12, min_samples=4).over(WEEKDAY).alias(alias)
          for field, alias in [("SESSION_CNT", "sessions"), ("sample_net_units", "units"),
                               ("sample_profit_krw", "profit")]],
    ).with_columns(
        pl.when(C("sessions") > 0).then(1000 * C("units") / C("sessions")).alias(UNIT_RATE),
        pl.when(C("units") > 0).then(C("profit") / C("units")).alias(MARGIN),
    )
    for lag, fields in [(1, [SESSION]), (FOLLOWUP_DAYS + 1, [*MEANS, UNIT_RATE, MARGIN])]:
        right = readings.select(*WEEKDAY, C("DATE").alias("cutoff"), *fields).sort("cutoff")
        frozen = (frozen.with_columns(cutoff=C("history_asof") - pl.duration(days=lag)).sort("cutoff")
                  .join_asof(right, on="cutoff", by=WEEKDAY, strategy="backward", check_sortedness=False)
                  .drop("cutoff"))
    # freeze_at_start sorts the panel. Restore the caller's row order for external evaluation.
    return panel.select(GRAIN).join(frozen, on=GRAIN, how="left", validate="1:1", maintain_order="left")


def _scales(train, test):
    fields = [*ONLINE_TARGETS, "sessions_mean_7d"]
    means = train.group_by(CONTENT).agg(C(fields).mean())
    global_mean = train.select(C(fields).mean()).row(0)
    # When a group has no history, use only finite positive training magnitudes.
    fallback = np.array([x if x is not None and np.isfinite(x) and x > 0 else 1. for x in global_mean])
    arrays = []
    for frame in [train, test]:
        local = (frame.select(CONTENT).join(means, on=CONTENT, how="left", validate="m:1", maintain_order="left")
                 .select(fields).to_numpy())
        arrays.append(np.where(np.isfinite(local) & (local > 0), local, fallback))
    return arrays


def _history_matrix(frame, scale):
    u, p, sessions = scale.T
    exposure = frame[SESSION].to_numpy()
    fallback = frame["sessions_mean_7d"].to_numpy()
    exposure = np.where(np.isfinite(exposure) & (exposure > 0), exposure,
                        np.where(np.isfinite(fallback) & (fallback > 0), fallback, sessions))
    fields = [SESSION, "sessions_mean_7d", "sessions_change_7v28", *MEANS,
              "mature_units_mean_28d", "mature_profit_mean_28d", UNIT_RATE, MARGIN,
              "registered_share_28d", "coupon_share_28d"]
    denominators = [sessions, sessions, 1, u, p, u, p, 1000 * u / sessions, p / u, 1, 1]
    values = np.column_stack([frame[name].to_numpy() / denom for name, denom in zip(fields, denominators, strict=True)])
    return values, exposure / sessions


def _plan(frame):
    records = online_design(frame, True)
    for row, (channel, group, day, weekday, arm) in zip(
        records, frame.select("CHANNEL", "MGROUP", "DATE", "weekday", "registered_benefit").iter_rows(), strict=True
    ):
        row["channel_arm"] = f"{channel}/{arm}"
        row["group_arm"] = f"{group}/{arm}"
        row["group_month"] = f"{group}/{day.month}"
        row["channel_weekday"] = f"{channel}/{weekday}"
    return records


def predict(train, test):
    """Predict sample net units and contribution in won. Only the first method omits the offer."""
    y = train.select(ONLINE_TARGETS).to_numpy().astype(float)
    train_scale, test_scale = _scales(train, test)
    tr, train_traffic = _history_matrix(train, train_scale)
    te, test_traffic = _history_matrix(test, test_scale)
    previous = test.select(MEANS).to_numpy()
    predictions = {"online_weekday_history": np.where(np.isfinite(previous), previous, test_scale[:, :2])}
    encoder = DictVectorizer()
    categorical_train = encoder.fit_transform(_plan(train))
    categorical_test = encoder.transform(_plan(test))
    # Center missing history at its training median and expose missingness separately.
    fill = np.array([np.median(a[np.isfinite(a)]) if np.isfinite(a).any() else 0 for a in tr.T])
    def linear_block(values):
        return np.column_stack((np.where(np.isfinite(values), values, fill), ~np.isfinite(values)))
    a = sparse.hstack([categorical_train, linear_block(tr)], format="csr")
    b = sparse.hstack([categorical_test, linear_block(te)], format="csr")
    normalized = y / train_scale[:, :2]
    with threadpool_limits(limits=1):
        ridge = Ridge(alpha=32, solver="lsqr", tol=1e-7).fit(a, normalized)
        predictions["online_history_ridge"] = ridge.predict(b) * test_scale[:, :2]

        # Quantity per forecast traffic exposure, then expected contribution per retained unit.
        # Train exposure is also estimated without reading the same day's sessions.
        unit_model = PoissonRegressor(alpha=.01, max_iter=300, tol=1e-6)
        unit_model.fit(a, normalized[:, 0] / train_traffic,
                       sample_weight=train_scale[:, 0] * train_traffic)
        units = unit_model.predict(b) * test_traffic * test_scale[:, 0]
        sold = y[:, 0] > 0
        if not sold.any():
            raise ValueError("Unit-margin estimation requires observed sales in the training period")
        train_margin = train_scale[:, 1] / train_scale[:, 0]
        margin = Ridge(alpha=32, solver="lsqr", tol=1e-7).fit(
            a[sold], y[sold, 1] / (y[sold, 0] * train_margin[sold]), sample_weight=y[sold, 0])
        profit = units * margin.predict(b) * (test_scale[:, 1] / test_scale[:, 0])
        predictions["online_poisson"] = np.column_stack((units, profit))

        cats = ["CHANNEL", "MGROUP", "weekday", "registered_benefit", "COUPON_DIV_CODE"]
        terms = ["DC_SAVU_RATE", "MAX_DC_SAVU_AMT", "OPRI"]
        def design(frame, history, categories):
            day = frame["DATE"].dt.ordinal_day().to_numpy()
            phase = 2 * np.pi * (day - 1) / 365.25
            return np.column_stack((categories, frame.select(terms).to_numpy(), np.sin(phase), np.cos(phase), history))
        def labels(frame):
            return frame.select(C(k).cast(pl.String).fill_null("unknown") for k in cats).to_numpy()
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        x_train = design(train, tr, enc.fit_transform(labels(train)))
        x_test = design(test, te, enc.transform(labels(test)))
        boosted = []
        for j in range(2):
            model = HistGradientBoostingRegressor(
                loss="poisson" if j == 0 else "squared_error", learning_rate=.055, max_iter=80,
                max_leaf_nodes=9, min_samples_leaf=100, l2_regularization=3,
                categorical_features=list(range(len(cats))), early_stopping=False, random_state=42,
            ).fit(x_train, normalized[:, j])
            boosted.append(model.predict(x_test) * test_scale[:, j])
        predictions["online_scaled_boost"] = np.column_stack(boosted)
    for values in predictions.values():
        values[:, 0] = np.maximum(values[:, 0], 0)
    return predictions
