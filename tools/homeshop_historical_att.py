"""Replay historical group effects on disjoint, subsequently observed matched cells."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import polars as pl

from homeshop_candidate_study import save_json
from homeshop_content_att_results import DATA, SOURCE, TV_KEYS, ONLINE_KEYS, contrasts
from homeshop_content_online import build_panel, GRAIN
from homeshop_content_tv import eligible_airings, with_net_units
from homeshop_control_definition import classify_controls
from homeshop_dose_regression import FINAL, END, split
from homeshop_tree_online import prepare, prepare_fold

C = pl.col
TARGETS = ("net_units", "profit")
GROUP = ["CHANNEL", "CATEGORY_NM"]


def factual_pairs(panel, online, treated, control):
    selected = panel.filter(treated | control).with_columns(trial=treated)
    if selected.filter(treated & control).height:
        raise ValueError("Overlapping assigned arms")
    keys = ONLINE_KEYS if online else TV_KEYS
    trial = C("trial")
    identifier = (pl.concat_str("CHANNEL", C("DATE").cast(pl.String), "MGROUP", separator="/") if online else
                  C("BD_PRGM_ID").cast(pl.String))
    sides = selected.group_by(keys).agg(
        trial.sum().alias("n_treated"), (~trial).sum().alias("n_control"),
        identifier.filter(trial).sort().alias("treated_ids"), identifier.filter(~trial).sort().alias("control_ids"),
        *[(C(y).filter(trial).mean() - C(y).filter(~trial).mean()).alias(y) for y in TARGETS],
    ).filter((C("n_treated") > 0) & (C("n_control") > 0))
    return selected, sides


def fit(train, online, treated, control):
    eligible, cells = factual_pairs(train, online, treated, control)
    coeffs = cells.group_by(GROUP).agg(
        pl.len().alias("fit_blocks"), C("n_treated").sum().alias("fit_treated"),
        C("n_control").sum().alias("fit_control"),
        *[((C(y) * C("n_treated")).sum() / C("n_treated").sum()).alias(f"pred_{y}") for y in TARGETS],
    )
    # Freeze scales with the training data, before any holdout differences are observed.
    magnitudes = eligible.group_by(GROUP).agg(*[C(y).abs().mean().alias(f"scale_{y}") for y in TARGETS])
    return coeffs.join(magnitudes, on=GROUP, how="inner", validate="1:1"), cells


def counts(cells, prefix):
    return {prefix + "_blocks": len(cells), prefix + "_control": int(cells["n_control"].sum()),
            prefix + "_treated": int(cells["n_treated"].sum())}


def example(r, keys):
    return dict(stratum={k: (v.isoformat() if hasattr(v, "isoformat") else v)
                        for k, v in r.items() if k in keys}, n_treated=r["n_treated"], n_control=r["n_control"],
                fit_blocks=r["fit_blocks"], fit_control=r["fit_control"], fit_treated=r["fit_treated"],
                control_ids=r["control_ids"], treated_ids=r["treated_ids"], score=r["score"],
                outcomes={y: dict(predicted=r["pred_" + y], observed=r[y], scale=r["scale_" + y]) for y in TARGETS})


def replay(train, test, code, treated, control, online):
    coefficients, past = fit(train, online, treated, control)
    _, future = factual_pairs(test, online, treated, control)
    # Both quantity and profit transfer together, or the group has no historical estimate.
    linked = future.join(coefficients, on=GROUP, how="inner", validate="m:1")
    if len(linked) and not linked.select(pl.all_horizontal(*[(C("scale_" + y) > 0) for y in TARGETS]).all()).item():
        raise ValueError("A covered category has an undefined training scale")
    keys = ONLINE_KEYS if online else TV_KEYS
    result = dict(channel=train["CHANNEL"][0], contrast=code, **counts(past, "train"), **counts(future, "test"),
                  **counts(linked, "scored"), outcomes={}, best=None, median=None, score_distribution=None)
    for y in TARGETS:
        pred, observed = C("pred_" + y), C(y)
        error = pred - observed
        scale = C("scale_" + y)
        def avg(values):
            return (values * C("n_treated")).sum() / C("n_treated").sum()
        metrics = linked.select(avg(pred).alias("predicted"), avg(observed).alias("observed"),
                                avg(error.abs()).alias("mae"), avg(error).alias("bias"),
                                (100 * avg(observed.abs() / scale)).alias("zero_nmae_pct"),
                                (100 * avg(error.abs() / scale)).alias("nmae_pct"))
        result["outcomes"][y] = (metrics.row(0, named=True) if len(linked)
                                 else {k: None for k in metrics.columns})
    if len(linked):
        errors = [(C("pred_" + y) - C(y)).abs() / C("scale_" + y) for y in TARGETS]
        ranked = linked.with_columns((100 * pl.mean_horizontal(errors)).alias("score")).sort("score", *keys)
        v = ranked["score"].to_numpy()
        median = np.median(v)
        result.update(best=example(ranked.row(0, named=True), keys),
                      median=example(ranked.row(int(np.argmin(abs(v - median))), named=True), keys),
                      score_distribution=dict(min=float(v.min()), p50=float(median),
                                              p90=float(np.quantile(v, .9)), max=float(v.max())))
    return result


def run(directory=DATA, source=SOURCE):
    web = prepare(build_panel(source), source).with_columns(
        net_units=C("sample_net_units"), profit=C("sample_profit_krw"))
    tv = classify_controls(with_net_units(eligible_airings(pl.read_parquet(directory / "stage2_broadcast_panel.parquet"))))
    tv = tv.with_columns(quarter=C("BD_START_DT").dt.truncate("1q"),
                         net_units=C("net_units_derived"), profit=C("CONTB_PRFT_AMT"))
    rows = []
    cutoffs = {}
    for online, (tr, te) in [(False, split(tv, FINAL, END)), (True, prepare_fold(web, FINAL, END))]:
        keys = GRAIN if online else ["BD_PRGM_ID"]
        if tr.select(keys).n_unique() != tr.height or te.select(keys).n_unique() != te.height or tr.join(te, on=keys, how="semi").height:
            raise ValueError("Repeated record or overlapping historical replay IDs")
        if not set(tr["ELIGIBLE_PROMO_CODE"].drop_nulls()).isdisjoint(te["ELIGIBLE_PROMO_CODE"].drop_nulls()):
            raise ValueError("A registered campaign occurs in both the fit and replay period")
        train_date = tr["DATE"] if online else tr["BD_END_DT"].dt.date()
        test_date = te["DATE"] if online else te["BD_START_DT"].dt.date()
        cutoffs["online" if online else "TV"] = dict(last_training=train_date.max().isoformat(),
             first_forecast_plan=(te["history_asof"].min() if online else FINAL.date()).isoformat(),
             test_first=test_date.min().isoformat(), test_last=test_date.max().isoformat(), train_n=len(tr), test_n=len(te))
        for ch in (("EC", "ETV") if online else ("LIVE", "ONETV")):
            train = tr.filter(C("CHANNEL") == ch)
            test = te.filter(C("CHANNEL") == ch)
            for code, _, treated, control in contrasts(online):
                if code in ("coupon5", "promo"):
                    rows.append(replay(train, test, code, treated, control, online))
    return dict(summaries=rows, cutoffs=cutoffs, method=dict(
        target="공통 셀의 처치군·대조군 실측 평균차. 동일한 콘텐츠 개체의 반사실은 관측되지 않음.",
        estimator="과거 공통 셀의 처치 행 수 가중 평균차를 채널·중분류별로 고정해 후속 기간의 같은 채널·중분류에 적용. 학습 겹침이 없는 품목은 보류.",
        aggregation="평가 셀의 처치 행 수로 가중한 순수량·공헌이익의 예측치, 관측차, 셀별 평균절대오차, 편향(예측−관측).",
        normalization="각 셀의 증분 절대오차를 학습기간 같은 채널·중분류의 해당 비교 적격 행에서 구한 실적 절댓값 평균으로 나눈다. 처치 행 수 가중평균에 100을 곱한다. 같은 셀·분모·가중치로 증분 0 예측과 과거 증분 예측을 비교한다.",
        selection="셀별 순수량·공헌이익 각 절대오차를 과거 같은 채널·중분류 적격 두 군 행의 실적 절댓값 평균으로 각각 나눈 뒤 둘을 단순평균×100. 셀을 동등 취급해 최솟값·중앙값 인접 사례를 고름.",
        contrast="TV 운영 O/X에는 구매 후 실현 카드할인이 들어간다. 해당 비교는 기술적 참고. 5% 쿠폰 등록과 미등록 모두 카드 실현 허용."))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    path = args.data / "stage2_historical_att.json"
    save_json(run(args.data, args.source), path)
    print(path)
