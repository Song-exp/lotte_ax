"""Common numeric design and fixed-budget conditional-mean models for Phase 1."""

import numpy as np
import polars as pl
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits


LABELS = {"cart": "단일 결정트리", "forest": "랜덤 포레스트", "extra": "엑스트라 트리",
          "gbr": "그래디언트 부스팅", "hist": "히스토그램 부스팅", "lightgbm": "LightGBM", "catboost": "CatBoost"}
SEED = 42
THREADS = 3


def design(train, plans, fields):
    categorical, numeric = fields
    cat = [pl.col(k).cast(pl.String).fill_null("__missing__") for k in categorical]
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    x = [enc.fit_transform(train.select(cat).to_numpy()), imp.fit_transform(train.select(numeric).to_numpy())]
    new = [enc.transform(plans.select(cat).to_numpy()), imp.transform(plans.select(numeric).to_numpy())]
    return np.column_stack(x).astype("float32"), np.column_stack(new).astype("float32")


def estimator(family):
    if family == "cart":
        return DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=SEED)
    if family in ("forest", "extra"):
        cls = RandomForestRegressor if family == "forest" else ExtraTreesRegressor
        return cls(n_estimators=96, max_depth=12, max_features=1.0, min_samples_leaf=10, n_jobs=THREADS, random_state=SEED)
    if family == "gbr":
        return GradientBoostingRegressor(n_estimators=140, learning_rate=.06, max_depth=3,
                                         min_samples_leaf=20, random_state=SEED)
    if family == "hist":
        return HistGradientBoostingRegressor(max_iter=140, learning_rate=.06, max_leaf_nodes=31,
                                             min_samples_leaf=20, early_stopping=False, random_state=SEED)
    if family == "lightgbm":
        return LGBMRegressor(n_estimators=140, learning_rate=.06, num_leaves=31, min_child_samples=20,
                             objective="regression", verbosity=-1, deterministic=True, force_col_wise=True,
                             n_jobs=THREADS, random_state=SEED)
    if family == "catboost":
        return CatBoostRegressor(iterations=140, learning_rate=.06, depth=6, loss_function="RMSE",
                                 verbose=False, allow_writing_files=False, has_time=True,
                                 thread_count=THREADS, random_seed=SEED)
    raise ValueError(f"Unknown tree family {family}")


def predict(x, y, plan_x, family, target):
    # A common positive global rescaling preserves the original conditional-mean objective.
    unit = float(np.mean(np.abs(y))) or 1.
    with threadpool_limits(limits=THREADS):
        model = estimator(family).fit(x, y / unit)
        # The native predictor uses the same numeric column order as the fitted LightGBM estimator.
        pred = (model.booster_.predict(plan_x, num_threads=THREADS) if family == "lightgbm"
                else model.predict(plan_x)) * unit
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite tree forecasts")
    return np.maximum(0., pred) if target == "units" else pred
