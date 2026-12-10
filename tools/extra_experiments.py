"""Follow-up experiments G1~G3, D1~D4 (docs/추가_실험계획.md). Nothing in the pipeline reads their output.

G1  Influence: leave one item out of each benefit's lift, of the within-SKU contrasts (W1) and of the A4 policy gaps.
G3  One meaning for "units": paid units (free units taken out of pre-settled gift events) and received units
    (free units put back into post-settled gift events), next to the recorded POS quantity. Effects by benefit and
    the 08 rolling validation with each as the label.
D1  Benefit depth and format: lift by depth band × gift/discount, same-depth contrast, within-item depth slope.
D2  Purchase hurdles: how the units-per-receipt distribution moves to the hurdle (2 for 2+1, n for n+1 and "n for X won").
G2  Settlement assumptions: the A4 policy gaps over the supplier share and the post-settlement reimbursement.
D3  Deadline and length: last week against the middle weeks, 7~14-day events against the first week of month-long
    ones, and the after-promotion effect net of the drift a fake onset shows at the same horizon.
D4  Decisions from early sales: spotting an under-performing event on day 1 · 3 · 7 and re-setting the stock.
G5  Cannibalisation closer in: promotion-free items of the same small category and of the same brand, with the
    R07-7 design (ratio scale, promotion-free items only).
G4  The benefit contrasts on units (W1 same item, V1c adjacent switches, X1 same-item gift − combo) in paid units,
    next to the recorded quantity the W · V · X scripts keep.

The counterfactual of an event does not change with the unit basis (free units exist only while the benefit runs),
so G3 and D1 reuse the stored 08 event table and change the treated outcome only.

Run: .venv/Scripts/python.exe tools/extra_experiments.py [g1] [g2] [g3] [g4] [g5] [d1] [d2] [d3] [d4]   (all when none is named)
     writes data/processed/extra_experiments/*.parquet
"""

from datetime import timedelta
from pathlib import Path
import json
import sys

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src.causal_experiment import OUTCOMES, START  # noqa: E402
from src.causal_model import DASHBOARD_ARMS, NUMERIC, month_start, rolling_validation, wape_table  # noqa: E402
from src.causal_pos_panel import build_pos_panel  # noqa: E402
from src.profit import supplier_shares  # noqa: E402
from src.promo_types import load_promos  # noqa: E402
from src.proxy_experiments import ARM_NAMES, PROXY_ARMS, build_design, proxy_promos  # noqa: E402
from src.unit_basis import recorded_basis  # noqa: E402

OUT = ROOT / "data/processed/extra_experiments"
DATA = ROOT / "data/processed/causal_model"
PRE, POST = "사전정산", "사후정산(원가)"
DURING, BEFORE = "행사 중", "행사 전"
FLOORS = tuple(range(2, 12))
QTY_CAP = 12
GIFT_TERMS = {"gift_1p1": (1, 1), "gift_2p1": (2, 1)}
BANDS = [(.15, "1) 15% 이하"), (.28, "2) 15~28%"), (.40, "3) 28~40%"), (9.9, "4) 40% 이상")]
SEED = 20261123
RNG = np.random.default_rng(SEED)


def reseed():
    """Each experiment starts from the same random state, so its intervals do not depend on which others ran."""
    global RNG
    RNG = np.random.default_rng(SEED)


def show(title, frame, name=None, rows=60):
    if name:
        OUT.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(OUT / f"{name}.parquet")
    with pl.Config(tbl_rows=rows, tbl_cols=20, tbl_width_chars=240, float_precision=2, fmt_str_lengths=44):
        print(f"\n## {title}\n{frame}")
    sys.stdout.flush()


def load_events():
    attrs = pl.read_parquet(ROOT / "data/processed/proxy_experiments/event_attributes.parquet").select("id", "settle", "sub")
    """The 08 event table on the recorded POS quantity: G3 · D1 · D2 build the other bases from it."""
    return (recorded_basis(pl.read_parquet(DATA / "events.parquet")).join(attrs, on="id", how="left")
            .with_columns(price=pl.col("log_price").exp()))


def load_design():
    paths, _ = build_pos_panel(ROOT)
    config = json.loads((ROOT / "config/promo_control_categories.json").read_text(encoding="utf-8"))
    _, _, design, _ = build_design(ROOT, paths, config)
    return design


def item_names():
    return dict(pl.read_csv(ROOT / "data/raw_convenience/B4_ITEM_DV_INFO.csv", infer_schema_length=0)
                .select(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6), name=pl.col("ITEM_NM"))
                .group_by("item").agg(pl.col("name").drop_nulls().sort().first()).iter_rows())


# ---------------------------------------------------------------- B5 terms and receipts

def promo_terms(events):
    """(n, m) of N+M events and the purchase quantity of bundle discounts ("4캔 7,000원"), from the B5 rows in force."""
    promo = proxy_promos(load_promos(ROOT / "data/processed/b5_raw.parquet", include_event_code=True))
    by_item = {k[0]: g for k, g in promo.filter(pl.col("arm").is_in(["gift_nm", "disc_cond"])).group_by("item")}
    rows = []
    for r in events.filter(pl.col("arm").is_in(["gift_nm", "disc_cond"])).iter_rows(named=True):
        start = START + timedelta(days=r["day"])
        g = by_item.get(r["item"])
        if g is None:
            continue
        g = g.filter(pl.col("arm") == r["arm"], pl.col("start") <= start, pl.col("end") >= start)
        if not g.height:
            continue
        if r["arm"] == "gift_nm":
            nm = g["nm"].drop_nulls().mode().sort().first()
            if nm and "+" in nm:
                n, m = (int(v) for v in nm.split("+"))
                rows.append({"id": r["id"], "n": n, "m": m})
        else:
            n = g.select(pl.col("name").str.extract(r"(\d+)\s*(?:개|캔|병|입|봉|팩)", 1).cast(pl.Int64, strict=False))["name"].drop_nulls()
            n = n.filter(n.is_between(2, 11))
            if n.len():
                rows.append({"id": r["id"], "n": int(n.mode().sort().first()), "m": 0})
    return pl.DataFrame(rows, schema={"id": events.schema["id"], "n": pl.Int64, "m": pl.Int64})


def scan(keys):
    """Per (id, phase): totals, floor sums Σ⌊q/k⌋ over paying receipts, and the receipt histogram by quantity."""
    raw, = (ROOT / "data/raw_convenience").glob("pos_data*.parquet")
    assert keys.select("item", "day").is_unique().all(), "an item-day belongs to two windows"
    per = (pl.scan_parquet(raw)
           .select(day=pl.col("영업일자").cast(pl.Int64), item=pl.col("상품코드").str.strip_chars().str.zfill(6),
                   receipt=pl.col("거래_고유키"), units=pl.col("매출수량").cast(pl.Float64),
                   revenue=pl.col("매출금액").cast(pl.Float64))
           .join(keys.lazy(), on=["item", "day"], how="inner")
           .group_by("id", "phase", "receipt").agg(q=pl.col("units").sum(), revenue=pl.col("revenue").sum())
           .collect(engine="streaming"))
    paying = per.filter(pl.col("q") > 0)
    totals = (per.group_by("id", "phase").agg(units_all=pl.col("q").sum(), revenue_all=pl.col("revenue").sum())
              .join(paying.group_by("id", "phase").agg(receipts=pl.len(), units_pos=pl.col("q").sum(),
                                                         *[(pl.col("q") // k).sum().alias(f"s{k}") for k in FLOORS]),
                    on=["id", "phase"], how="left"))
    hist = (paying.with_columns(qty=pl.col("q").clip(upper_bound=QTY_CAP).cast(pl.Int64))
            .group_by("id", "phase", "qty").agg(receipts=pl.len(), units=pl.col("q").sum(), revenue=pl.col("revenue").sum()))
    return totals, hist


def window_keys(rows):
    """rows: (id, item, onset day). 28 days before and 28 days from the onset."""
    out = [(item, int((START + timedelta(days=day + k)).strftime("%Y%m%d")), key, DURING if k >= 0 else BEFORE)
           for key, item, day in rows for k in range(-28, 28)]
    return pl.DataFrame(out, schema={"item": pl.String, "day": pl.Int64, "id": pl.String, "phase": pl.String}, orient="row")


def receipts(events, refresh=False):
    paths = [OUT / "receipt_totals.parquet", OUT / "receipt_hist.parquet"]
    if not refresh and all(p.exists() for p in paths):
        return [pl.read_parquet(p) for p in paths]
    OUT.mkdir(parents=True, exist_ok=True)
    totals, hist = scan(window_keys(zip(events["id"], events["item"], events["day"])))
    totals.write_parquet(paths[0])
    hist.write_parquet(paths[1])
    return totals, hist


def unit_bases(events, totals, terms):
    """recorded = POS quantity; paid = without the free units it contains; received = with the free units it lacks."""
    e = (events.join(totals.filter(pl.col("phase") == DURING).drop("phase"), on="id", how="left")
         .join(terms, on="id", how="left"))
    n = pl.when(pl.col("arm") == "gift_1p1").then(1).when(pl.col("arm") == "gift_2p1").then(2).when(pl.col("arm") == "gift_nm").then(pl.col("n"))
    m = pl.when(pl.col("arm").is_in(["gift_1p1", "gift_2p1"])).then(1).when(pl.col("arm") == "gift_nm").then(pl.col("m"))
    e = e.with_columns(gn=n, gm=m)

    def floor_sum(k):                        # Σ⌊q/k⌋ for a per-row k
        expr = pl.when(k == 1).then(pl.col("units_pos"))
        for v in FLOORS:
            expr = expr.when(k == v).then(pl.col(f"s{v}"))
        return expr.otherwise(0.0)

    gift = pl.col("gn").is_not_null() & pl.col("gm").is_not_null()
    e = e.with_columns(
        free_recorded=pl.when(gift & (pl.col("settle") == PRE)).then(floor_sum(pl.col("gn") + pl.col("gm")) * pl.col("gm")).otherwise(0.0),
        free_missing=pl.when(gift & (pl.col("settle") == POST)).then(floor_sum(pl.col("gn")) * pl.col("gm")).otherwise(0.0))
    ratio = (e["units_all"] / e["actual_units"]).drop_nulls().drop_nans()
    print(f"영수증 수량 합 ÷ 행사표 수량: 중앙 {ratio.median():.4f}, 1~99% [{ratio.quantile(.01):.4f}, {ratio.quantile(.99):.4f}], "
          f"영수증이 잡힌 행사 {e['units_all'].is_not_null().sum()}/{e.height}")
    return e.with_columns(recorded=pl.col("actual_units"),
                          paid=pl.col("actual_units") - pl.col("free_recorded").fill_null(0.0),
                          received=pl.col("actual_units") + pl.col("free_missing").fill_null(0.0))


def boot_lift(frame, num, den, draws=2000):
    """Ratio-of-sums lift with an item-cluster bootstrap interval."""
    _, g = np.unique(frame["item"].to_numpy(), return_inverse=True)
    a, c = np.bincount(g, frame[num].to_numpy()), np.bincount(g, frame[den].to_numpy())
    idx = RNG.integers(0, len(a), size=(draws, len(a)))
    lo, hi = np.percentile(a[idx].sum(axis=1) / c[idx].sum(axis=1) - 1, [2.5, 97.5])
    return 100 * (a.sum() / c.sum() - 1), 100 * lo, 100 * hi


# ---------------------------------------------------------------- G3

def g3(bases, design):
    rows = []
    for (arm,), g in sorted(bases.group_by("arm"), key=lambda t: t[0]):
        row = {"arm": ARM_NAMES[arm], "events": g.height, "items": g["item"].n_unique(),
               "free_in_quantity_pct": 100 * g["free_recorded"].sum() / g["recorded"].sum(),
               "free_left_out_pct": 100 * g["free_missing"].sum() / g["recorded"].sum()}
        for basis in ("recorded", "paid", "received"):
            row[basis], row[f"{basis}_low"], row[f"{basis}_high"] = boot_lift(g, basis, "cf_units")
        row["revenue"], row["revenue_low"], row["revenue_high"] = boot_lift(g, "actual_revenue", "cf_revenue")
        rows.append(row)
    show("G3 수량 기준별 증가율(%), 구간은 상품 군집 재표본", pl.DataFrame(rows).sort("recorded", descending=True), "g3_lift_by_basis")

    settle = []
    for (arm, s), g in sorted(bases.filter(pl.col("arm").is_in(list(GIFT_TERMS))).group_by("arm", "settle"), key=lambda t: t[0]):
        if g.height >= 5:
            settle.append({"arm": ARM_NAMES[arm], "settle": s, "events": g.height,
                           **{b: boot_lift(g, b, "cf_units")[0] for b in ("recorded", "paid", "received")},
                           "revenue": boot_lift(g, "actual_revenue", "cf_revenue")[0]})
    show("G3 1+1·2+1의 정산방식별 증가율(%)", pl.DataFrame(settle), "g3_lift_by_settle")

    # 08 rolling validation with each basis as the label and the target
    events = recorded_basis(pl.read_parquet(DATA / "events.parquet"))
    lookup = bases.select("id", "paid", "received")
    no_cost = [c for c in NUMERIC if c != "cost_ratio"]
    out = []
    for basis in ("recorded", "paid", "received"):
        ev = events if basis == "recorded" else (
            events.join(lookup, on="id", how="left").with_columns(actual_units=pl.col(basis).fill_null(pl.col("actual_units")))
            .drop("paid", "received"))
        _, preds = rolling_validation(design, ev, feature_sets={"": list(NUMERIC), " − 원가 비율": no_cost})
        table = wape_table(preds.filter(pl.col("baseline_model") == "직전 28일",
                                        pl.col("effect_model").is_in(["유형 평균", "GBM 축소", "GBM 축소 − 원가 비율"])))
        out.append(table.select(basis=pl.lit(basis), effect_model="effect_model", events="events",
                                wape_units="wape_units", effect_mae="effect_mae"))
        by_arm = wape_table(preds.filter(pl.col("baseline_model") == "직전 28일", pl.col("effect_model") == "GBM 축소"), by=["arm"])
        out.append(by_arm.filter(pl.col("arm").is_in(list(GIFT_TERMS)))
                   .select(basis=pl.lit(basis), effect_model=pl.lit("GBM 축소: ") + pl.col("arm").replace_strict(ARM_NAMES),
                           events="events", wape_units="wape_units", effect_mae="effect_mae"))
    show("G3 08 롤링 검증: 라벨과 평가 대상을 각 수량 기준으로", pl.concat(out), "g3_rolling_by_basis")


# ---------------------------------------------------------------- D1

def d1(bases):
    sys.path.insert(0, str(ROOT / "tools"))
    from within_sku_checks import dummies, fit

    ev = bases.filter(pl.col("arm").is_in(["gift_1p1", "gift_2p1", "gift_nm", "disc_uncond", "disc_cond"]),
                      pl.col("depth").is_not_null())
    band = pl.lit(BANDS[-1][1])
    for cut, label in reversed(BANDS[:-1]):
        band = pl.when(pl.col("depth") <= cut).then(pl.lit(label)).otherwise(band)
    ev = ev.with_columns(band=band, fmt=pl.when(pl.col("arm").str.starts_with("gift")).then(pl.lit("증정")).otherwise(pl.lit("할인")))
    share = supplier_shares(ev["arm"].to_list())
    benefit = np.maximum(ev["actual_units"].to_numpy() * ev["price"].to_numpy() - ev["actual_revenue"].to_numpy(), 0)
    profit0 = ((ev["actual_revenue"] - ev["cf_revenue"]).to_numpy()
               - (ev["actual_units"] - ev["cf_units"]).to_numpy() * ev["regular_cost"].fill_null(np.nan).to_numpy())
    ev = ev.with_columns(profit0=profit0, benefit=benefit, profit=profit0 + share * benefit)

    rows = []
    for (b, f), g in sorted(ev.group_by("band", "fmt"), key=lambda t: t[0]):
        row = {"band": b, "format": f, "events": g.height, "items": g["item"].n_unique(),
               "depth_median": g["depth"].median(), "supported": g["item"].n_unique() >= 5}
        if row["supported"]:
            for basis in ("paid", "received"):
                row[basis], row[f"{basis}_low"], row[f"{basis}_high"] = boot_lift(g, basis, "cf_units")
            row["revenue"], row["revenue_low"], row["revenue_high"] = boot_lift(g, "actual_revenue", "cf_revenue")
            cost = g.filter(pl.col("profit0").is_not_nan())
            row["profit_10k"] = cost["profit"].mean() / 1e4
            row["profit_no_share_10k"] = cost["profit0"].mean() / 1e4
            row["breakeven_share_pct"] = (100 * -cost["profit0"].mean() / cost["benefit"].mean()
                                          if cost["benefit"].mean() > 0 else None)
        rows.append(row)
    show("D1 깊이 구간 × 형식별 증가율(%)과 이익(만 원)", pl.DataFrame(rows), "d1_depth_format")

    # same-depth contrast: gift − discount, log of the ratio of lifts, item-cluster bootstrap over both groups
    contrast = []
    for (b,), g in sorted(ev.group_by("band"), key=lambda t: t[0]):
        gift, disc = g.filter(pl.col("fmt") == "증정"), g.filter(pl.col("fmt") == "할인")
        if min(gift["item"].n_unique(), disc["item"].n_unique()) < 5:
            continue
        for basis, den in (("paid", "cf_units"), ("received", "cf_units"), ("actual_revenue", "cf_revenue")):
            def draw(frame):
                _, k = np.unique(frame["item"].to_numpy(), return_inverse=True)
                a, c = np.bincount(k, frame[basis].to_numpy()), np.bincount(k, frame[den].to_numpy())
                idx = RNG.integers(0, len(a), size=(2000, len(a)))
                return a.sum() / c.sum(), a[idx].sum(axis=1) / c[idx].sum(axis=1)
            (pg, dg), (pd_, dd) = draw(gift), draw(disc)
            lo, hi = np.percentile(dg / dd - 1, [2.5, 97.5])
            contrast.append({"band": b, "outcome": {"paid": "돈 낸 수량", "received": "받은 수량"}.get(basis, "순매출"),
                             "gift_events": gift.height, "discount_events": disc.height,
                             "gift_lift_pct": 100 * (pg - 1), "discount_lift_pct": 100 * (pd_ - 1),
                             "gift_vs_discount_pct": 100 * (pg / pd_ - 1), "low": 100 * lo, "high": 100 * hi})
    show("D1 같은 깊이에서 증정 대 할인(증정 ÷ 할인 − 1, %)", pl.DataFrame(contrast), "d1_same_depth_contrast")

    # slope of the log effect in depth: across items with controls, and within items that saw two depths
    reg = []
    for basis, den in (("paid", "cf_units"), ("received", "cf_units"), ("actual_revenue", "cf_revenue")):
        frame = ev.with_columns(y=((pl.col(basis).clip(0) + 1) / (pl.col(den).clip(0) + 1)).log()).filter(pl.col("y").is_finite())
        lo, hi = frame["y"].quantile(.01), frame["y"].quantile(.99)
        frame = frame.with_columns(y=pl.col("y").clip(lo, hi)).sort("item", "day")
        month_x, months = dummies(frame["month"].to_list(), 7)
        large_x, larges = dummies(frame["large"].to_list(), frame["large"].mode().sort().first())
        gift_x = (frame["fmt"] == "증정").to_numpy().astype(float)[:, None]
        depth_x = frame["depth"].to_numpy()[:, None] * 10          # per 10 percentage points of depth
        extra = frame.select(pl.col("log_price", "log_base").fill_nan(None)).fill_null(strategy="mean").to_numpy()
        specs = [("상품 간(대분류·정상가·사전 판매·월 통제)", False,
                  [("depth", depth_x, ["per10pp"]), ("gift", gift_x, ["증정"]), ("large", large_x, larges),
                   ("month", month_x, months), ("x", extra, ["log_price", "log_base"])]),
                 ("같은 상품(고정효과)", True, [("depth", depth_x, ["per10pp"]), ("gift", gift_x, ["증정"]), ("month", month_x, months)])]
        for label, fe, terms in specs:
            res = fit(frame, "y", terms, fe)
            for term in ("depth:per10pp", "gift:증정"):
                if term in res:
                    c, s = res[term]
                    reg.append({"outcome": {"paid": "돈 낸 수량", "received": "받은 수량"}.get(basis, "순매출"), "model": label,
                                "term": "깊이 10%p당" if term.startswith("depth") else "증정(할인 대비, 깊이 통제)",
                                "pct": 100 * np.expm1(c), "low": 100 * np.expm1(c - 1.96 * s), "high": 100 * np.expm1(c + 1.96 * s),
                                "events": frame.height, "items": frame["item"].n_unique()})
    multi = ev.group_by("item").agg(d=pl.col("depth").round(2).n_unique(), f=pl.col("fmt").n_unique())
    print(f"서로 다른 깊이를 겪은 상품 {multi.filter(pl.col('d') >= 2).height}개, 증정과 할인을 모두 겪은 상품 {multi.filter(pl.col('f') >= 2).height}개")
    show("D1 깊이 기울기와 형식 계수(로그 효과 회귀, 상품 군집 오차)", pl.DataFrame(reg), "d1_depth_slope")


# ---------------------------------------------------------------- D2

def hurdle_groups(bases):
    """(group label, hurdle in recorded units, events)."""
    e = bases
    groups = []

    def add(label, hurdle, frame):
        if frame.height >= 5:
            groups.append((label, hurdle, frame))
    add("1+1 사후정산 (허들 없음: 1개 사면 1개 증정)", 2, e.filter(pl.col("arm") == "gift_1p1", pl.col("settle") == POST))
    add("1+1 사전정산 (2개가 찍혀야 증정)", 2, e.filter(pl.col("arm") == "gift_1p1", pl.col("settle") == PRE))
    add("2+1 사후정산 (돈 낸 2개)", 2, e.filter(pl.col("arm") == "gift_2p1", pl.col("settle") == POST))
    add("2+1 사전정산 (3개가 찍혀야 증정)", 3, e.filter(pl.col("arm") == "gift_2p1", pl.col("settle") == PRE))
    nm = e.filter(pl.col("arm") == "gift_nm", pl.col("settle") == POST, pl.col("gn").is_not_null())
    for (n,), g in sorted(nm.group_by("gn"), key=lambda t: t[0]):
        add(f"{n}+1 사후정산 (돈 낸 {n}개)", int(n), g)
    bundle = e.filter(pl.col("arm") == "disc_cond", pl.col("sub") == "bundle", pl.col("n").is_not_null())
    for (n,), g in sorted(bundle.group_by("n"), key=lambda t: t[0]):
        add(f"번들 할인 {n}개", int(n), g)
    return groups


def d2(bases, hist, design):
    groups = hurdle_groups(bases)
    ids = pl.concat([g.select("id") for _, _, g in groups]).unique()
    # one control per event: the highest-weight matched control, same 56 days
    matches, _ = design.matches(arm_set=PROXY_ARMS, control_scope="other_category", profile_matching=True)
    codes = design.items["item"].to_list()
    wanted = set(ids["id"])
    rows = [(f"c:{r['id']}", codes[int(r["controls"][int(np.argmax(r["weights"]))])], r["day"]) for r in matches if r["id"] in wanted]
    keys = window_keys(rows).unique(["item", "day"], keep="first", maintain_order=True)
    path = OUT / "control_hist.parquet"
    if path.exists():
        chist = pl.read_parquet(path)
    else:
        _, chist = scan(keys)
        chist.write_parquet(path)
    chist = chist.with_columns(id=pl.col("id").str.replace("^c:", ""))

    def metrics(h, frame, hurdle):
        """receipts, share at/over the hurdle and units per receipt, before and during."""
        t = h.join(frame.select("id", "item"), on="id")
        out = {}
        for phase in (BEFORE, DURING):
            p = t.filter(pl.col("phase") == phase)
            n = p["receipts"].sum()
            out[phase] = {"receipts": n, "reach": p.filter(pl.col("qty") >= hurdle)["receipts"].sum() / n if n else np.nan,
                          "exact": p.filter(pl.col("qty") == hurdle)["receipts"].sum() / n if n else np.nan,
                          "upt": p["units"].sum() / n if n else np.nan}
        return out, t

    def reach_interval(t, hurdle, draws=1000):
        """Item-cluster bootstrap of the change in the share of receipts at or over the hurdle."""
        per = (t.with_columns(over=pl.col("qty") >= hurdle).group_by("item", "phase")
               .agg(n=pl.col("receipts").sum(), k=pl.col("receipts").filter(pl.col("over")).sum())
               .pivot("phase", index="item", values=["n", "k"]).fill_null(0))
        cols = [per[f"{v}_{p}"].to_numpy().astype(float) for v in ("n", "k") for p in (BEFORE, DURING)]
        idx = RNG.integers(0, per.height, size=(draws, per.height))
        nb, nd, kb, kd = (c[idx].sum(axis=1) for c in cols)
        return np.percentile(100 * (kd / nd - kb / nb), [2.5, 97.5])

    out = []
    for label, hurdle, frame in groups:
        m, t = metrics(hist, frame, hurdle)
        c, _ = metrics(chist, frame, hurdle)
        b, d = m[BEFORE], m[DURING]
        lo, hi = reach_interval(t, hurdle)
        d_units = d["receipts"] * d["upt"] - b["receipts"] * b["upt"]
        more_receipts = (d["receipts"] - b["receipts"]) * b["upt"]
        out.append({"group": label, "hurdle": hurdle, "events": frame.height, "items": frame["item"].n_unique(),
                    "reach_before_pct": 100 * b["reach"], "reach_during_pct": 100 * d["reach"],
                    "reach_change_pp": 100 * (d["reach"] - b["reach"]), "low_pp": lo, "high_pp": hi,
                    "control_reach_change_pp": 100 * (c[DURING]["reach"] - c[BEFORE]["reach"]),
                    "exact_before_pct": 100 * b["exact"], "exact_during_pct": 100 * d["exact"],
                    "upt_before": b["upt"], "upt_during": d["upt"], "control_upt_change": c[DURING]["upt"] - c[BEFORE]["upt"],
                    "receipts_change_pct": 100 * (d["receipts"] / b["receipts"] - 1),
                    "control_receipts_change_pct": 100 * (c[DURING]["receipts"] / c[BEFORE]["receipts"] - 1) if c[BEFORE]["receipts"] else None,
                    "share_from_more_receipts_pct": 100 * more_receipts / d_units if d_units else None,
                    "share_from_more_per_receipt_pct": 100 * (1 - more_receipts / d_units) if d_units else None})
    show("D2 허들 도달: 허들 수량 이상 영수증의 비중과 영수증당 수량(기록 수량 기준, 행사 전 28일 대 행사 중 28일)",
         pl.DataFrame(out), "d2_hurdle_reach")

    dist = []
    for label, hurdle, frame in groups:
        t = hist.join(frame.select("id"), on="id").group_by("phase", "qty").agg(receipts=pl.col("receipts").sum())
        t = t.with_columns(share=100 * pl.col("receipts") / pl.col("receipts").sum().over("phase"))
        row = {"group": label}
        for phase, tag in ((BEFORE, "전"), (DURING, "중")):
            p = dict(t.filter(pl.col("phase") == phase).select("qty", "share").iter_rows())
            row |= {f"{q}개_{tag}": p.get(q, 0.0) for q in (1, 2, 3, 4)} | {f"5개이상_{tag}": sum(v for q, v in p.items() if q >= 5)}
        dist.append(row)
    show("D2 영수증당 수량 분포(%)", pl.DataFrame(dist), "d2_quantity_distribution")


# ---------------------------------------------------------------- G1

def g1(events, design):
    import decision_checks as dc
    from within_sku_checks import prepare, w1

    names = item_names()
    rows = []
    for (arm,), g in sorted(events.group_by("arm"), key=lambda t: t[0]):
        per = g.group_by("item").agg(a=pl.col("actual_units").sum(), c=pl.col("cf_units").sum(), n=pl.len(),
                                     ar=pl.col("actual_revenue").sum(), cr=pl.col("cf_revenue").sum())
        a, c = per["a"].to_numpy(), per["c"].to_numpy()
        base = a.sum() / c.sum() - 1
        loo = (a.sum() - a) / (c.sum() - c) - 1
        incr = np.sort(a - c)[::-1]
        k = int(np.argmax(np.abs(loo - base)))
        full = boot_lift(g, "actual_units", "cf_units")
        without = boot_lift(g.filter(pl.col("item") != per["item"][k]), "actual_units", "cf_units")
        rev_base = per["ar"].sum() / per["cr"].sum() - 1
        rev_loo = (per["ar"].sum() - per["ar"].to_numpy()) / (per["cr"].sum() - per["cr"].to_numpy()) - 1
        rows.append({"arm": ARM_NAMES[arm], "events": g.height, "items": per.height, "lift_pct": 100 * base,
                     "loo_min_pct": 100 * loo.min(), "loo_max_pct": 100 * loo.max(),
                     "max_relative_change_pct": 100 * np.abs(loo - base).max() / abs(base),
                     "top5_share_of_increment_pct": 100 * incr[:5].sum() / incr.sum() if incr.sum() else None,
                     "most_influential": (names.get(per["item"][k]) or per["item"][k])[:24], "its_events": int(per["n"][k]),
                     "ci_low": full[1], "ci_high": full[2], "ci_low_without": without[1], "ci_high_without": without[2],
                     "revenue_lift_pct": 100 * rev_base, "revenue_loo_min_pct": 100 * rev_loo.min(), "revenue_loo_max_pct": 100 * rev_loo.max(),
                     "sensitive": bool(np.abs(loo - base).max() / abs(base) > .2 or (full[1] > 0) != (without[1] > 0))})
    show("G1 유형별 수량 증가율: 상품을 하나씩 뺐을 때", pl.DataFrame(rows).sort("max_relative_change_pct", descending=True), "g1_arm_influence")

    # within-SKU contrasts against 2+1 (W1): leave one switching item out
    plain = pl.read_parquet(DATA / "events.parquet")          # paid units + goods_units, as the pipeline uses it
    ev = prepare(recorded_basis(plain), design)
    fe = "같은 SKU 비교(고정효과)"
    base = w1(ev).filter(pl.col("model") == fe, pl.col("outcome") == "units")
    multi = ev.group_by("item").agg(arms=pl.col("arm").n_unique()).filter(pl.col("arms") >= 2)["item"]
    out = []
    for arm in ("gift_1p1", "gift_combo", "disc_cond", "disc_uncond", "gift_nm"):
        b = base.filter(pl.col("arm") == ARM_NAMES[arm]).row(0, named=True)
        items = ev.filter(pl.col("item").is_in(multi.implode()), pl.col("arm") == arm)["item"].unique().to_list()
        loo = []
        for item in items:
            r = w1(ev.filter(pl.col("item") != item)).filter(pl.col("model") == fe, pl.col("outcome") == "units",
                                                             pl.col("arm") == ARM_NAMES[arm])
            if r.height:
                loo.append((item, *r.select("pct", "low_pct", "high_pct").row(0)))
        pct = np.array([v[1] for v in loo])
        worst = loo[int(np.argmax(np.abs(pct - b["pct"])))]
        excl = lambda lo, hi: lo > 0 or hi < 0
        out.append({"contrast": f"{ARM_NAMES[arm]} − 2+1", "switching_items": len(items), "pct": b["pct"],
                    "low": b["low_pct"], "high": b["high_pct"], "loo_min_pct": pct.min(), "loo_max_pct": pct.max(),
                    "most_influential": (names.get(worst[0]) or worst[0])[:24], "pct_without": worst[1],
                    "low_without": worst[2], "high_without": worst[3],
                    "verdict_holds_in_all": all(excl(v[2], v[3]) == excl(b["low_pct"], b["high_pct"]) for v in loo)})
    show("G1 같은 상품 안 대비(W1): 변동 상품을 하나씩 뺐을 때", pl.DataFrame(out), "g1_within_sku_influence")

    # A4 policy gaps: leave one item out of the evaluation events
    scen = pl.read_parquet(DATA / "scenario.parquet")
    _, _, prop = dc.a3(plain, scen)
    test, lift, _ = dc.policy_frame(plain, prop)
    arms = sorted(DASHBOARD_ARMS)
    a = np.array([arms.index(v) for v in test["arm"]])
    n = len(a)
    p_all = test.select([f"p_{x}" for x in arms]).to_numpy()
    p = np.clip(p_all[np.arange(n), a], dc.SUPPORT_MIN, 1)
    in_sup = p_all >= dc.SUPPORT_MIN
    item = test["item"].to_numpy()
    uniq = np.unique(item)
    every = np.arange(n)
    res = []
    for share, basis in ((None, "유형별"), (0.0, "일괄 0%"), (0.5, "일괄 50%")):
        mhat, y, _, _ = dc.policy_arrays(test, lift, share=share)
        policies = {"전부 2+1 − MD": np.full(n, arms.index("gift_2p1")),
                    "모델(범위 안) − MD": np.where(in_sup, mhat, -np.inf).argmax(axis=1)}

        def gap(choice, idx):
            hit = choice[idx] == a[idx]
            return np.mean(mhat[idx, choice[idx]] + hit / p[idx] * (y[idx] - mhat[idx, a[idx]])) - y[idx].mean()

        def interval(choice, idx):
            draws = [gap(choice, idx[RNG.integers(0, len(idx), len(idx))]) for _ in range(2000)]
            return np.percentile(draws, [2.5, 97.5]) / 1e4

        for label, choice in policies.items():
            base_gap = gap(choice, every)
            loo = np.array([gap(choice, every[item != u]) for u in uniq])
            k = int(np.argmax(np.abs(loo - base_gap)))
            lo, hi = interval(choice, every)
            lo2, hi2 = interval(choice, every[item != uniq[k]])
            rows_k = every[item == uniq[k]]
            res.append({"share": basis, "gap": label, "events": n, "items": len(uniq), "value_10k": base_gap / 1e4,
                        "low": lo, "high": hi, "loo_min_10k": loo.min() / 1e4, "loo_max_10k": loo.max() / 1e4,
                        "most_influential": (names.get(uniq[k]) or uniq[k])[:24], "its_events": len(rows_k),
                        "its_arm": ARM_NAMES[arms[a[rows_k[0]]]], "its_profit_10k": float(y[rows_k].mean() / 1e4),
                        "value_without_10k": loo[k] / 1e4, "low_without": lo2, "high_without": hi2})
    show("G1 정책 평가(A4): 상품을 하나씩 뺐을 때(만 원)", pl.DataFrame(res), "g1_policy_influence")


# ---------------------------------------------------------------- G2

def verdict(low, high):
    return "정책 우위" if low > 0 else "MD 우위" if high < 0 else "구분 안 됨"


def g2():
    """Where the settlement assumptions change the A4 verdicts. The monthly models are fitted once; only the profit
    is recomputed.

    Supplier share s of the benefit value: one value for every benefit (0~1.2), or each benefit moved to the
    quartiles of its event-level ratios. Reimbursement r of the free units a post-settled gift hands out without
    recording them (the pipeline assumes 100%): the retailer pays (1 − r) × regular cost for each."""
    import decision_checks as dc
    from supplier_share import MIN_EVENTS, measure

    events = pl.read_parquet(DATA / "events.parquet")          # paid units + goods_units + missing_units
    scen = pl.read_parquet(DATA / "scenario.parquet")
    _, _, prop = dc.a3(events, scen)
    test, lift, _ = dc.policy_frame(events, prop)
    arms = sorted(DASHBOARD_ARMS)
    n = test.height
    rows = np.arange(n)
    a = np.array([arms.index(v) for v in test["arm"]])
    p_all = test.select([f"p_{x}" for x in arms]).to_numpy()
    p = np.clip(p_all[rows, a], dc.SUPPORT_MIN, 1)
    in_sup = p_all >= dc.SUPPORT_MIN
    base_hat, y_base, spend_a, spend_obs = dc.policy_arrays(test, lift, share=0.0)
    cost = test["regular_cost"].to_numpy()
    paid_hat = test["pre28_units"].to_numpy()[:, None] * (1 + lift[:, :, 0])
    per_paid = dict(events.group_by("arm").agg(pl.col("missing_units").sum() / pl.col("actual_units").sum()).iter_rows())
    miss_hat = paid_hat * np.array([per_paid.get(x, 0.0) for x in arms])[None, :]
    miss_obs = test["missing_units"].to_numpy()
    _, item = np.unique(test["item"].to_numpy(), return_inverse=True)
    item_n = np.bincount(item)
    # 10,000 draws: the interval ends of the heavy-tailed policies (전부 1+1) move by several 만 원 between seeds at 2,000,
    # and the boundaries below are read off where an end crosses zero.
    boots = RNG.integers(0, n, size=(10000, n), dtype=np.int32)
    default = {x: float(supplier_shares([x])[0]) for x in arms}
    show("G2 사후정산 증정분: 돈 낸 수량 1개당 POS에 없는 증정 수량(전 행사)과 평가 행사의 합",
         pl.DataFrame([{"arm": ARM_NAMES[x], "missing_per_paid": per_paid.get(x, 0.0), "events": int((a == k).sum()),
                        "missing_units_mean": float(miss_obs[a == k].mean()) if (a == k).any() else 0.0,
                        "cost_at_0pct_10k": float((cost * miss_obs)[a == k].mean() / 1e4) if (a == k).any() else 0.0}
                       for k, x in enumerate(arms)]))

    def evaluate(shares, reimburse=1.0):
        s = np.array([shares[x] for x in arms])
        mhat = base_hat + s[None, :] * spend_a - (1 - reimburse) * cost[:, None] * miss_hat
        y = y_base + s[a] * spend_obs - (1 - reimburse) * cost * miss_obs
        policies = {"전부 2+1 − MD": np.full(n, arms.index("gift_2p1")),
                    "전부 1+1 − MD": np.full(n, arms.index("gift_1p1")),
                    "모델(범위 안) − MD": np.where(in_sup, mhat, -np.inf).argmax(axis=1)}
        out = {"md_10k": float(y.mean() / 1e4)}
        for name, choice in policies.items():
            d = mhat[rows, choice] + (choice == a) / p * (y - mhat[rows, a]) - y
            low, high = np.percentile(d[boots].mean(axis=1), [2.5, 97.5]) / 1e4
            loo = (d.sum() - np.bincount(item, d)) / (n - item_n) / 1e4          # one item left out
            out[name] = {"gap_10k": float(d.mean() / 1e4), "low": float(low), "high": float(high),
                         "loo_min": float(loo.min()), "loo_max": float(loo.max()), "verdict": verdict(low, high)}
        return out

    def flat(label, res):
        return [{"assumption": label, "md_10k": res["md_10k"], "gap": k, **v} for k, v in res.items() if k != "md_10k"]

    grid = []
    for s in np.round(np.arange(0, 1.01, .1), 2):
        grid += flat(f"일괄 {s:.0%}", evaluate(dict.fromkeys(arms, float(s))))
    show("G2-1 모든 혜택에 같은 분담률(보전율 100%): 정책 − MD(만 원)", pl.DataFrame(grid), "g2_uniform_share")

    quart = {r["arm"]: (r["ratio_q25"], r["ratio_q75"]) for r in measure().iter_rows(named=True)
             if r["arm"] in arms and r["events"] >= MIN_EVENTS}
    per = flat("유형별 기본값", evaluate(default))
    for x, pair in quart.items():
        for tag, v in zip(("하위 사분위", "상위 사분위"), pair):
            per += flat(f"{ARM_NAMES[x]} {tag} {v:.2f}", evaluate({**default, x: v}))
    for j, tag in enumerate(("모두 하위 사분위", "모두 상위 사분위")):
        per += flat(tag, evaluate({x: quart[x][j] if x in quart else default[x] for x in arms}))
    show("G2-2 유형별 분담률을 행사별 비율의 사분위로 옮겼을 때(보전율 100%)", pl.DataFrame(per), "g2_share_quartiles")

    reimb = []
    for r in (1.0, .75, .5, .25, 0.0):
        reimb += flat(f"보전율 {r:.0%}", evaluate(default, r))
    show("G2-3 사후정산 증정분의 보전율(유형별 분담률)", pl.DataFrame(reimb), "g2_reimbursement")

    def spans(values, labels):
        """Runs of the same verdict along a grid, as text."""
        out, start = [], 0
        for j in range(1, len(values) + 1):
            if j == len(values) or labels[j] != labels[start]:
                out.append(f"{values[start]:.2f}~{values[j - 1]:.2f} {labels[start]}")
                start = j
        return " / ".join(out)

    fine_s = np.round(np.arange(0, 1.201, .02), 2)
    fine_r = np.round(np.arange(0, 1.001, .02), 2)
    by_s = [evaluate(dict.fromkeys(arms, float(s))) for s in fine_s]
    by_r = [evaluate(default, float(r)) for r in fine_r]
    edges = []
    for gap in ("전부 2+1 − MD", "전부 1+1 − MD", "모델(범위 안) − MD"):
        edges.append({"gap": gap, "axis": "일괄 분담률(보전율 100%)", "verdict_by_range": spans(fine_s, [v[gap]["verdict"] for v in by_s]),
                      "point_sign_by_range": spans(fine_s, ["+" if v[gap]["gap_10k"] > 0 else "−" for v in by_s])})
        edges.append({"gap": gap, "axis": "사후정산 보전율(유형별 분담률)", "verdict_by_range": spans(fine_r, [v[gap]["verdict"] for v in by_r]),
                      "point_sign_by_range": spans(fine_r, ["+" if v[gap]["gap_10k"] > 0 else "−" for v in by_r])})
    pl.DataFrame(edges).write_parquet(OUT / "g2_boundaries.parquet")
    print("\n## G2-4 판정이 바뀌는 경계")
    for e in edges:
        print(f"- {e['gap']} | {e['axis']}\n    판정: {e['verdict_by_range']}\n    점추정 부호: {e['point_sign_by_range']}")
    sys.stdout.flush()


# ---------------------------------------------------------------- D3

D3_ARMS = ["gift_1p1", "gift_2p1", "disc_cond", "disc_uncond", "gift_combo", "gift_nm"]
D3_MIN = 20          # events a row needs to be shown with an interval
D3_SHORT_MIN = 10    # the same for 7~14-day events: only 18 pass the eligibility rules, so the pooled row only


def d3_ranges(r, layer):
    """Bins for D3. Short events (true_end set): 4 pre weeks, first week, rest of the event, 2 weeks after.
    Month-long events (layer B): 4 pre weeks, week 1, week 2, (middle rest), week before last, last week, 4 weeks after."""
    day = r["day"]
    pre = [(day + e * 7, day + (e + 1) * 7) for e in range(-4, 0)]
    if "true_end" in r:
        stop = r["true_end"] + 1
        after = [(stop, stop), (stop, stop)] if r.get("in_event_only") else [(stop, stop + 7), (stop + 7, stop + 14)]
        return pre + [(day, day + 7), (day + 7, stop)] + after
    if layer == "A":
        return pre + [(day + e * 7, day + (e + 1) * 7) for e in range(4)]
    stop = r["end_day"] + 1
    return (pre + [(day, day + 7), (day + 7, day + 14), (day + 14, stop - 14), (stop - 14, stop - 7), (stop - 7, stop)]
            + [(stop + e * 7, stop + (e + 1) * 7) for e in range(4)])


def boot_parts(effects, idx):
    by_category = len({effects.events[k]["category"] for k in idx}) >= 10
    treated = np.array([effects.events[k]["i"] for k in idx])
    boot = (effects.boot_category if by_category else effects.boot_sku)[idx]
    return boot, (effects.draws_category if by_category else effects.draws_sku)[treated]


def combo(effects, idx, coef, base, m):
    """Σ_bin coef × effect per event, as % of `base` (same bootstrap as summarize). Returns (pct, draws in %)."""
    idx = np.asarray(idx)
    value = np.einsum("kj,kj->k", coef[idx], effects.point[idx, :, m])
    boot, w = boot_parts(effects, idx)
    draws = np.einsum("kj,kbj->b", coef[idx], boot[:, :, :, m]) / w.sum(axis=0)
    scale = 100 / base[idx].mean()
    return float(value.mean() * scale), draws * scale


def ci(draws):
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]


def control_values(cumulative, effects, layer):
    """Weighted control totals per bin (the raw values the DiD differences)."""
    out = []
    for k, r in enumerate(effects.events):
        c = effects.controls[k]
        w = r["weights"][np.isin(r["controls"], c)]
        left, right = np.asarray(d3_ranges(r, layer)).T
        out.append(np.einsum("c,cjm->jm", w / w.sum(), cumulative[c[:, None], right] - cumulative[c[:, None], left]))
    return np.asarray(out)


def ratio_boot(num, den, items, draws=2000):
    """Σ num ÷ Σ den − 1 in %, item-cluster bootstrap."""
    _, g = np.unique(items, return_inverse=True)
    a, c = np.bincount(g, num), np.bincount(g, den)
    idx = RNG.integers(0, len(a), size=(draws, len(a)))
    lo, hi = np.percentile(a[idx].sum(axis=1) / c[idx].sum(axis=1) - 1, [2.5, 97.5])
    return float(100 * (a.sum() / c.sum() - 1)), float(100 * lo), float(100 * hi)


def by_arm(events):
    groups = {"전체": list(range(len(events)))}
    for k, r in enumerate(events):
        groups.setdefault(r["arm"], []).append(k)
    return groups


def d3(design):
    import copy
    import dataclasses
    import src.causal_experiment as ce

    panel, programs = design.panel, design.programs
    rule = {"control_scope": "other_category", "profile_matching": True}
    cumulative = np.pad(np.nan_to_num(panel.values).cumsum(axis=1), ((0, 0), (1, 0), (0, 0)))
    original = ce._ranges
    ce._ranges = d3_ranges
    try:
        # ---- month-long events with a clean 28 days after the end (06 layer B), and the same events moved 8 weeks early
        real, audit_real = design.matches(layer="B", arm_set=D3_ARMS, **rule)
        fake_events = []
        for r in programs.events:
            day = r["day"]
            if r["arm"] not in D3_ARMS or not r["pure28"] or r["duration"] < 28 or day < 84:
                continue
            if programs.any_promo[r["i"], day - 84:day].any():
                continue
            fake_events.append({**r, "id": "F" + r["id"], "real_id": r["id"], "day": day - 56, "end_day": day - 29,
                                "start": r["start"] - timedelta(days=56), "end": r["start"] - timedelta(days=29),
                                "duration": 28, "gap_after": 28})
        shifted = copy.copy(design)
        shifted.programs = dataclasses.replace(programs, events=fake_events)
        fake, _ = shifted.matches(layer="B", arm_set=D3_ARMS, **rule)
        assert all(not programs.any_promo[r["i"], r["day"] - 28:r["day"] + 56].any() for r in fake)
        e_real = ce.estimate(panel, real, design.category, layer="B")
        e_fake = ce.estimate(panel, fake, design.category, layer="B")

        # ---- 7~14-day events: pure for the whole event, clean 28 days before, read inside the event only
        short_events = [{**r, "true_end": r["end_day"], "true_duration": r["duration"], "duration": 28}
                        for r in programs.events if r["arm"] in D3_ARMS and r["pure28"] and 7 <= r["duration"] <= 14]
        registered = pl.DataFrame([{"arm": r["arm"], "duration": r["duration"]} for r in programs.events if r["arm"] in D3_ARMS])
        shorter = copy.copy(design)
        shorter.programs = dataclasses.replace(programs, events=short_events)
        short, audit_short = shorter.matches(arm_set=D3_ARMS, **rule)
        e_short = ce.estimate(panel, short, design.category)
        # The same events with the clean window ending at the event's own end. The standard rule asks for 28 clean,
        # observed days from the onset, which drops December onsets and narrows the control pool. Passing the layer-B
        # checks with end_day − 28 makes the window [onset − 28, event end]; read inside the event only.
        wide_events = [{**r, "true_end": r["end_day"], "true_duration": r["duration"], "in_event_only": True,
                        "duration": 28, "gap_after": 28, "end_day": r["end_day"] - 28}
                       for r in programs.events if r["arm"] in D3_ARMS and r["pure28"] and 7 <= r["duration"] <= 14]
        wider = copy.copy(design)
        wider.programs = dataclasses.replace(programs, events=wide_events)
        wide, audit_wide = wider.matches(layer="B", arm_set=D3_ARMS, **rule)
        e_wide = ce.estimate(panel, wide, design.category)
        long, _ = design.matches(arm_set=D3_ARMS, **rule)
        e_long = ce.estimate(panel, long, design.category)
        c_real, c_fake = control_values(cumulative, e_real, "B"), control_values(cumulative, e_fake, "B")
    finally:
        ce._ranges = original

    flow = (registered.group_by("arm").agg(blocks=pl.len(), month_long=(pl.col("duration") >= 28).sum(),
                                           short_7_14=pl.col("duration").is_between(7, 14).sum(),
                                           under_7=(pl.col("duration") < 7).sum())
            .join(audit_short.filter(pl.col("reason") == "사용").group_by("arm").agg(short_used=pl.len()), on="arm", how="left")
            .join(audit_real.filter(pl.col("reason") == "사용").group_by("arm").agg(end_window_used=pl.len()), on="arm", how="left")
            .with_columns(pl.col("short_used", "end_window_used").fill_null(0), arm=pl.col("arm").replace(ARM_NAMES)).sort("blocks", descending=True))
    show("D3-0 표본: 단일 유형 행사 묶음의 길이와 쓰인 행사 수", flow, "d3_sample")
    show("D3-0 7~14일 행사의 탈락 사유", audit_short.group_by("reason").len().sort("len", descending=True))
    show("D3-0 7~14일 행사의 탈락 사유(무행사·관측 창을 행사 종료일까지로 줄였을 때)",
         audit_wide.group_by("reason").len().sort("len", descending=True))

    # ---- (a) last week against the middle weeks
    def profile(effects, controls, label):
        ev = effects.events
        n = len(ev)
        dur = np.array([r["end_day"] + 1 - r["day"] for r in ev], float)
        weeks_mid = (dur - 14) / 7
        coef_first, coef_mid, coef_last = np.zeros((n, 13)), np.zeros((n, 13)), np.zeros((n, 13))
        coef_first[:, 4] = 1
        coef_mid[:, 5:8] = 1 / weeks_mid[:, None]
        coef_last[:, 8] = 1
        items = np.array([r["i"] for r in ev])
        rows = []
        for m, outcome in enumerate(OUTCOMES):
            base = effects.counterfactual[:, 4:9, m].sum(axis=1) / (dur / 7)              # counterfactual per week
            t, c = effects.actual[:, :, m], controls[:, :, m]
            t_mid, c_mid = t[:, 5:8].sum(axis=1) / weeks_mid, c[:, 5:8].sum(axis=1) / weeks_mid
            for arm, idx in by_arm(ev).items():
                idx = np.asarray(idx)
                if len(idx) < D3_MIN:
                    continue
                first, d_first = combo(effects, idx, coef_first, base, m)
                mid, d_mid = combo(effects, idx, coef_mid, base, m)
                last, d_last = combo(effects, idx, coef_last, base, m)
                ok = idx[(c_mid[idx] > 0) & (t_mid[idx] > 0)]
                rel_last = ratio_boot(t[ok, 8], t_mid[ok] * c[ok, 8] / c_mid[ok], items[ok])
                rel_first = ratio_boot(t[ok, 4], t_mid[ok] * c[ok, 4] / c_mid[ok], items[ok])
                rows.append({"sample": label, "arm": ARM_NAMES.get(arm, arm), "outcome": outcome, "events": len(idx),
                             "first_week_pct": first, "middle_week_pct": mid, "last_week_pct": last,
                             "last_minus_middle_pp": last - mid, "low": ci(d_last - d_mid)[0], "high": ci(d_last - d_mid)[1],
                             "last_vs_middle_ratio_pct": rel_last[0], "ratio_low": rel_last[1], "ratio_high": rel_last[2],
                             "first_vs_middle_ratio_pct": rel_first[0], "first_ratio_low": rel_first[1], "first_ratio_high": rel_first[2]})
        return pl.DataFrame(rows)

    end = pl.concat([profile(e_real, c_real, "실제 행사"), profile(e_fake, c_fake, "가짜 개시(행사 없음)")])
    show("D3-1 한 달 행사의 주별 효과(주당 반사실 대비 %)와 마지막 주 − 중간 주", end.sort("outcome", "sample", "events", descending=[False, True, True]), "d3_last_week")

    # ---- (c) after the end, net of the drift at the same horizon
    fake_of = {r["real_id"]: k for k, r in enumerate(e_fake.events)}
    pairs = [(k, fake_of[r["id"]]) for k, r in enumerate(e_real.events) if r["id"] in fake_of]
    coef_real, coef_fake = np.zeros((len(e_real.events), 13)), np.zeros((len(e_fake.events), 13))
    coef_real[:, 9:13] = 1
    coef_fake[:, 9:13] = 1
    after = []
    for m, outcome in enumerate(OUTCOMES):
        base_real = e_real.counterfactual[:, 9:13, m].sum(axis=1)
        base_fake = e_fake.counterfactual[:, 9:13, m].sum(axis=1)
        groups = {"전체": pairs}
        for kr, kf in pairs:
            groups.setdefault(e_real.events[kr]["arm"], []).append((kr, kf))
        for arm, pp in groups.items():
            if len(pp) < D3_MIN:
                continue
            ir, jf = (np.array(v) for v in zip(*pp))
            real_pct, d_real = combo(e_real, ir, coef_real, base_real, m)
            fake_pct, d_fake = combo(e_fake, jf, coef_fake, base_fake, m)
            every = [k for k, r in enumerate(e_real.events) if arm in ("전체", r["arm"])]
            all_pct, d_all = combo(e_real, every, coef_real, base_real, m)
            after.append({"arm": ARM_NAMES.get(arm, arm), "outcome": outcome, "events_all": len(every), "after_all_pct": all_pct,
                          "all_low": ci(d_all)[0], "all_high": ci(d_all)[1], "events_paired": len(pp),
                          "after_pct": real_pct, "after_low": ci(d_real)[0], "after_high": ci(d_real)[1],
                          "fake_drift_pct": fake_pct, "fake_low": ci(d_fake)[0], "fake_high": ci(d_fake)[1],
                          "net_pp": real_pct - fake_pct, "net_low": ci(d_real - d_fake)[0], "net_high": ci(d_real - d_fake)[1]})
    show("D3-3 종료 뒤 4주 효과 − 같은 상품의 가짜 개시 5~8주 차이(반사실 대비 %)", pl.DataFrame(after).sort("outcome", "events_paired", descending=[False, True]),
         "d3_after_net")

    # ---- (b) short events against the first week(s) of month-long events of the same large categories
    large = design.large_category
    n_l = len(e_long.events)
    first_l, two_l = np.zeros((n_l, 8)), np.zeros((n_l, 8))
    first_l[:, 4] = 1
    two_l[:, 4:6] = .5

    def compare_short(e_s, title, name, after):
        n_s = len(e_s.events)
        dur_s = np.array([r["true_duration"] for r in e_s.events], float)
        onset = np.array([(START + timedelta(days=r["day"])).month for r in e_s.events])
        gap_after = np.array([r["gap_after"] for r in e_s.events])
        first_s, whole_s, post_s = np.zeros((n_s, 8)), np.zeros((n_s, 8)), np.zeros((n_s, 8))
        first_s[:, 4] = 1
        whole_s[:, 4:6] = 1 / (dur_s / 7)[:, None]
        post_s[:, 6:8] = .5
        rows = []
        for m, outcome in enumerate(OUTCOMES):
            base_s1 = e_s.counterfactual[:, 4, m]
            base_sw = e_s.counterfactual[:, 4:6, m].sum(axis=1) / (dur_s / 7)
            base_sp = e_s.counterfactual[:, 6:8, m].sum(axis=1) / 2
            base_l1 = e_long.counterfactual[:, 4, m]
            base_l2 = e_long.counterfactual[:, 4:6, m].sum(axis=1) / 2
            for arm, idx in by_arm(e_s.events).items():
                idx = np.asarray(idx)
                if len(idx) < D3_SHORT_MIN:
                    continue
                cats = {large[e_s.events[k]["i"]] for k in idx}
                same = np.array([k for k, r in enumerate(e_long.events) if arm in ("전체", r["arm"]) and large[r["i"]] in cats])
                s1, d_s1 = combo(e_s, idx, first_s, base_s1, m)
                sw, d_sw = combo(e_s, idx, whole_s, base_sw, m)
                row = {"arm": ARM_NAMES.get(arm, arm), "outcome": outcome, "short_events": len(idx),
                       "short_items": len({e_s.events[k]["i"] for k in idx}), "median_days": float(np.median(dur_s[idx])),
                       "december_onsets": int((onset[idx] == 12).sum()),
                       "short_first_week_pct": s1, "s1_low": ci(d_s1)[0], "s1_high": ci(d_s1)[1],
                       "short_per_week_pct": sw, "sw_low": ci(d_sw)[0], "sw_high": ci(d_sw)[1], "long_events": len(same)}
                if len(same) >= D3_MIN:
                    l1, d_l1 = combo(e_long, same, first_l, base_l1, m)
                    l2, d_l2 = combo(e_long, same, two_l, base_l2, m)
                    row.update(long_first_week_pct=l1, l1_low=ci(d_l1)[0], l1_high=ci(d_l1)[1], long_two_weeks_pct=l2,
                               first_week_gap_pp=s1 - l1, gap_low=ci(d_s1 - d_l1)[0], gap_high=ci(d_s1 - d_l1)[1],
                               per_week_gap_pp=sw - l2, pw_low=ci(d_sw - d_l2)[0], pw_high=ci(d_sw - d_l2)[1])
                if arm == "전체":
                    # month-long events re-weighted to the benefit mix of the short ones (by first-week baseline)
                    mix, total, parts = {}, base_s1[idx].sum(), []
                    for k in idx:
                        mix[e_s.events[k]["arm"]] = mix.get(e_s.events[k]["arm"], 0.0) + base_s1[k] / total
                    for a, w in mix.items():
                        pool = np.array([k for k, r in enumerate(e_long.events) if r["arm"] == a and large[r["i"]] in cats])
                        if len(pool) >= D3_MIN:
                            parts.append((w, *combo(e_long, pool, first_l, base_l1, m)))
                    covered = sum(p[0] for p in parts)
                    if covered > .8:
                        matched = sum(p[0] * p[1] for p in parts) / covered
                        d_matched = sum(p[0] * p[2] for p in parts) / covered
                        row.update(mix_matched_long_first_week_pct=matched, mix_covered_pct=100 * covered,
                                   mix_matched_gap_pp=s1 - matched, mm_low=ci(d_s1 - d_matched)[0], mm_high=ci(d_s1 - d_matched)[1])
                quiet = idx[gap_after[idx] >= 14]
                if after and len(quiet) >= D3_SHORT_MIN:
                    sp, d_sp = combo(e_s, quiet, post_s, base_sp, m)
                    row.update(after_events=len(quiet), after_two_weeks_pct=sp, after_low=ci(d_sp)[0], after_high=ci(d_sp)[1])
                rows.append(row)
        mix = pl.DataFrame([{"arm": ARM_NAMES[r["arm"]], "days": r["true_duration"], "gap_after": r["gap_after"],
                             "month": (START + timedelta(days=r["day"])).month} for r in e_s.events])
        show(title + ": 쓰인 행사의 구성", mix.group_by("arm").agg(events=pl.len(), median_days=pl.col("days").median(),
                                                            december=(pl.col("month") == 12).sum(),
                                                            quiet_14_after=(pl.col("gap_after") >= 14).sum()).sort("events", descending=True))
        if rows:
            show(title + ": 한 달 행사 첫 주(같은 대분류)와의 주당 효과 비교(%)",
                 pl.DataFrame(rows).sort("outcome", "short_events", descending=[False, True]), name)
        else:
            print()
            print(f"## {title}: 적격 {n_s}건이라 추정하지 않았다(기준 {D3_SHORT_MIN}건)")

    compare_short(e_short, "D3-2 7~14일 행사", "d3_short_events", after=True)
    compare_short(e_wide, "D3-2b 7~14일 행사(창을 행사 종료일까지로 줄임)", "d3_short_events_wide", after=False)


# ---------------------------------------------------------------- D4

def d4(design):
    """P4 as a decision: spot an event that ends under its pre-onset P10 from the first 1 · 3 · 7 days, and re-set the
    stock from the re-forecast. Recorded POS quantity (stock is goods); same events and forecasts as 07 P3 · P4."""
    from src.causal_experiment import HOLDOUT_STOP, MAIN_ARMS, TRAIN_STOP, estimate, grouped_indices, summarize
    from src.proxy_estimates import event_forecasts, horizon_experiment, wape

    rule = {"control_scope": "other_category", "profile_matching": True}
    matches, _ = design.matches(arm_set=PROXY_ARMS, **rule)
    _, models = horizon_experiment(design, horizons=(0,))
    train_matches, _ = design.matches(cutoff=TRAIN_STOP, arm_set=PROXY_ARMS, **rule)
    train_effects = estimate(design.panel, train_matches, design.category, n_boot=0)
    train_table = summarize(train_effects, grouped_indices(train_effects.events), period_names=["first_28"], arm_set=PROXY_ARMS)
    train = [r for r in train_matches if r["arm"] in MAIN_ARMS]
    test = [r for r in matches if TRAIN_STOP <= r["day"] < HOLDOUT_STOP and r["arm"] in MAIN_ARMS]
    _, p_tr, a_tr = event_forecasts(design, models[0], train_table, train)
    _, p_te, a_te = event_forecasts(design, models[0], train_table, test)
    p_tr, a_tr, p_te, a_te = p_tr[:, 0], a_tr[:, 0], p_te[:, 0], a_te[:, 0]

    def quantiles(pred, actual):
        ok = (pred > 0) & (actual > 0)
        resid = np.log(actual[ok] / pred[ok])
        return {q: float(np.exp(np.quantile(resid, q / 100))) for q in (10, 25, 50, 80, 90)}

    def cum(r, k):
        return float(np.nansum(design.panel.values[r["i"], r["day"]:r["day"] + k, 0]))

    def stock_row(label, day, stock):
        return {"plan": label, "day": day, "events": len(test),
                "over_pct": float(100 * np.maximum(stock - a_te, 0).sum() / a_te.sum()),
                "short_pct": float(100 * np.maximum(a_te - stock, 0).sum() / a_te.sum()),
                "short_events_pct": float(100 * np.mean(a_te > stock))}

    q0 = quantiles(p_tr, a_tr)
    under = a_te < p_te * q0[10]                      # ended below the pre-onset P10
    over = a_te > p_te * q0[90]
    print(f"학습 행사 {len(train)}건, 평가 행사 {len(test)}건. 사전 예측 P10 미달로 끝난 행사 {under.sum()}건({100 * under.mean():.1f}%), "
          f"P90 초과 {over.sum()}건({100 * over.mean():.1f}%)")
    detect, stock = [], [stock_row("개시 전 P80", 0, p_te * q0[80])]
    forecast = [{"forecast": "개시 전 예측", "day": 0, "wape_pct": wape(p_te, a_te), "realized_share_pct": 0.0}]
    for k in (1, 3, 7):
        share = {}
        for r in train:
            total = cum(r, 28)
            if total > 0:
                share.setdefault(r["arm"], []).append(cum(r, k) / total)
        pooled = float(np.median(np.concatenate(list(share.values()))))
        ratio = {arm: float(np.median(v)) if len(v) >= 20 else pooled for arm, v in share.items()}
        pace_tr = np.array([cum(r, k) / ratio.get(r["arm"], pooled) for r in train])
        pace_te = np.array([cum(r, k) / ratio.get(r["arm"], pooled) for r in test])
        qk = quantiles(pace_tr, a_tr)
        forecast.append({"forecast": f"개시 후 {k}일 속도", "day": k, "wape_pct": wape(pace_te, a_te), "realized_share_pct": 100 * pooled})
        for name, truth, line, flag in (("부진(P10 미달)", under, "P10", pace_te < p_te * q0[10]),
                                        ("부진(P10 미달)", under, "P25", pace_te < p_te * q0[25]),
                                        ("초과(P90 초과)", over, "P90", pace_te > p_te * q0[90])):
            hit = int((flag & truth).sum())
            detect.append({"day": k, "target": name, "alarm_line": f"재예측이 사전 {line} 밖", "true_events": int(truth.sum()),
                           "alarms": int(flag.sum()), "hits": hit,
                           "precision_pct": 100 * hit / flag.sum() if flag.sum() else None,
                           "recall_pct": 100 * hit / truth.sum() if truth.sum() else None,
                           "alarm_actual_to_forecast": float(np.median(a_te[flag] / p_te[flag])) if flag.any() else None})
        stock.append(stock_row(f"{k}일 뒤 재예측 P80", k, pace_te * qk[80]))
        stock.append(stock_row(f"{k}일 뒤 재예측 P90", k, pace_te * qk[90]))
        blend = np.sqrt(np.maximum(pace_te, 0) * p_te)                    # geometric mean of the two forecasts
        qb = quantiles(np.sqrt(np.maximum(pace_tr, 0) * p_tr), a_tr)
        forecast.append({"forecast": f"사전 × {k}일 속도(기하평균)", "day": k, "wape_pct": wape(blend, a_te), "realized_share_pct": 100 * pooled})
        stock.append(stock_row(f"{k}일 뒤 사전·속도 평균 P80", k, blend * qb[80]))
    show("D4-1 재예측 오차율(28일 판매)", pl.DataFrame(forecast), "d4_forecast")
    show("D4-2 부진·초과 행사 판별", pl.DataFrame(detect).sort("target", "alarm_line", "day"), "d4_detection")
    show("D4-3 준비 물량을 다시 잡았을 때(실제 판매 대비 %)", pl.DataFrame(stock), "d4_stock")


# ---------------------------------------------------------------- G4

def g4(design):
    """Do the unit contrasts between benefits hold in paid units? The W · V · X scripts keep the recorded quantity,
    where a pre-settled gift counts its free units and a post-settled one does not."""
    from interview_checks import x1_same_item_vs_combo
    from verify_findings import ARMS as OTHERS, REF, boot_mean
    from within_sku_checks import prepare, w1

    plain = pl.read_parquet(DATA / "events.parquet")
    rows = []
    for basis, events in (("기록 수량", recorded_basis(plain)), ("돈 낸 수량", plain)):
        ev = prepare(events, design)
        w = w1(ev).filter(pl.col("model") == "같은 SKU 비교(고정효과)", pl.col("outcome") == "units")
        for r in w.iter_rows(named=True):
            rows.append({"check": "W1 같은 상품 안", "contrast": f"{r['arm']} − 2+1", "basis": basis, "n": r["within_skus"],
                         "pct": r["pct"], "low": r["low_pct"], "high": r["high_pct"]})
        s = ev.sort("item", "day").with_columns(
            next_arm=pl.col("arm").shift(-1).over("item"), next_y=pl.col("y_units").shift(-1).over("item"),
            next_gap=(pl.col("day").shift(-1) - pl.col("day")).over("item"))
        pairs = s.filter(pl.col("next_gap") <= 120)
        for a in OTHERS:
            d = np.concatenate([
                pairs.filter(pl.col("arm") == REF, pl.col("next_arm") == a).select(d=pl.col("next_y") - pl.col("y_units"))["d"].to_numpy(),
                pairs.filter(pl.col("arm") == a, pl.col("next_arm") == REF).select(d=pl.col("y_units") - pl.col("next_y"))["d"].to_numpy()])
            if len(d) >= 5:
                m, lo, hi = boot_mean(d)
                rows.append({"check": "V1c 연속 행사 쌍", "contrast": f"{ARM_NAMES[a]} − 2+1", "basis": basis, "n": len(d),
                             "pct": 100 * np.expm1(m), "low": 100 * np.expm1(lo), "high": 100 * np.expm1(hi)})
        cuts = np.quantile(events["log_price"].drop_nans().to_numpy(), [1 / 3, 2 / 3])
        x1 = x1_same_item_vs_combo(events.with_columns(
            ptile=pl.Series(np.searchsorted(cuts, events["log_price"].to_numpy())).clip(0, 2)))
        for r in x1.filter(pl.col("outcome") == "units").iter_rows(named=True):
            rows.append({"check": "X1 대분류·가격대 맞춤(%p)", "contrast": r["comparison"], "basis": basis, "n": r["other_events"],
                         "pct": r["gap_pp"], "low": r["low_pp"], "high": r["high_pp"]})
    long = pl.DataFrame(rows)
    wide = (long.filter(pl.col("basis") == "기록 수량").drop("basis").rename({"pct": "recorded", "low": "recorded_low", "high": "recorded_high"})
            .join(long.filter(pl.col("basis") == "돈 낸 수량").select("check", "contrast", paid="pct", paid_low="low", paid_high="high"),
                  on=["check", "contrast"], how="left")
            .with_columns(excludes_zero_recorded=(pl.col("recorded_low") > 0) | (pl.col("recorded_high") < 0),
                          excludes_zero_paid=(pl.col("paid_low") > 0) | (pl.col("paid_high") < 0)))
    show("G4 유형 간 수량 대비: 기록 수량과 돈 낸 수량", wide, "g4_contrasts_by_basis")


# ---------------------------------------------------------------- G5

def g5(design):
    """Does a promotion take sales from close substitutes? log(first 28 days ÷ 28 days before) of promotion-free
    items inside a scope around the promoted item, minus the same for promotion-free items of the other middle
    categories of its large category (tools/review_checks_07b.py R07-7; the first scope reproduces it)."""
    b4 = (pl.read_csv(ROOT / "data/raw_convenience/B4_ITEM_DV_INFO.csv", infer_schema_length=0)
          .select(item=pl.col("ITEM_CD").str.strip_chars().str.zfill(6), name=pl.col("ITEM_NM"),
                  small=pl.col("ITEM_SMDV_NM").str.strip_chars())
          .group_by("item").agg(pl.col("name").drop_nulls().sort().first(), pl.col("small").drop_nulls().sort().first()))
    info = {r["item"]: r for r in b4.iter_rows(named=True)}
    codes = design.items["item"].to_list()
    small = np.array([(info.get(c) or {}).get("small") or "" for c in codes])
    names = [(info.get(c) or {}).get("name") or "" for c in codes]
    brand = np.array([n.split(")")[0].strip() if ")" in n[:14] else "" for n in names])     # "농심)신라면" → 농심
    matches, _ = design.matches(arm_set=PROXY_ARMS, control_scope="other_category", profile_matching=True)
    units = np.nan_to_num(design.panel.values[:, :, 0])
    cum = np.pad(units.cumsum(axis=1), ((0, 0), (1, 0)))
    promo = np.pad(design.programs.any_promo.cumsum(axis=1), ((0, 0), (1, 0)))
    missing = np.pad((~np.isfinite(design.panel.values).all(axis=2)).cumsum(axis=1), ((0, 0), (1, 0)))
    middle, large = design.category, design.large_category
    scopes = {"같은 중분류(R07-7)": lambda i: middle == middle[i],
              "같은 소분류": lambda i: (middle == middle[i]) & (small == small[i]) & (small[i] != ""),
              "같은 소분류, 다른 브랜드": lambda i: (middle == middle[i]) & (small == small[i]) & (small[i] != "") & (brand != brand[i]),
              "같은 중분류, 같은 브랜드": lambda i: (middle == middle[i]) & (brand == brand[i]) & (brand[i] != "")}
    by_day, rows = {}, []
    for r in matches:
        day, i = r["day"], r["i"]
        if day not in by_day:
            clean = ((promo[:, day + 28] - promo[:, day - 28]) == 0) & ((missing[:, day + 28] - missing[:, day - 28]) == 0)
            by_day[day] = (clean, cum[:, day] - cum[:, day - 28], cum[:, day + 28] - cum[:, day])
        clean, pre, post = by_day[day]
        other = (large == large[i]) & (middle != middle[i]) & clean
        if pre[other].sum() <= 0 or post[other].sum() <= 0:
            continue
        reference = np.log(post[other].sum() / pre[other].sum())
        for scope, mask in scopes.items():
            own = mask(i) & clean
            own[i] = False
            if pre[own].sum() <= 0 or post[own].sum() <= 0:
                continue
            rows.append({"scope": scope, "arm": r["arm"], "category": middle[i], "clean_items": int(own.sum()),
                         "effect": float(np.log(post[own].sum() / pre[own].sum()) - reference)})
    frame = pl.DataFrame(rows)
    out = []
    for (scope, arm), group in frame.group_by(["scope", "arm"], maintain_order=True):
        effect = group["effect"].to_numpy()
        cats, code = np.unique(group["category"].to_numpy(), return_inverse=True)
        draws = []
        for _ in range(999):                                   # resample middle categories
            w = np.bincount(RNG.integers(0, len(cats), len(cats)), minlength=len(cats))[code]
            if w.sum():
                draws.append(np.average(effect, weights=w))
        lo, hi = np.quantile(draws, [.025, .975])
        out.append({"scope": scope, "arm": ARM_NAMES[arm], "events": len(effect), "categories": len(cats),
                    "clean_items_median": float(group["clean_items"].median()),
                    "mean_pct": float(100 * np.expm1(effect.mean())), "low_pct": float(100 * np.expm1(lo)),
                    "high_pct": float(100 * np.expm1(hi)), "excludes_zero": bool(lo > 0 or hi < 0)})
    order = {s: k for k, s in enumerate(scopes)}
    table = pl.DataFrame(out).with_columns(o=pl.col("scope").replace_strict(order)).sort("o", "events", descending=[False, True]).drop("o")
    print(f"브랜드 표기(이름 앞 ')')가 있는 상품 {int((brand != '').sum()):,}/{len(codes):,}, 소분류가 있는 상품 {int((small != '').sum()):,}")
    show("G5 가까운 대체재의 판매 변화(무행사 상품만, 다른 중분류 무행사 상품 대비 %)", table, "g5_cannibalisation_scope", rows=80)


def main():
    known = ("g1", "g2", "g3", "g4", "g5", "d1", "d2", "d3", "d4")
    steps = [s for s in sys.argv[1:] if s in known] or list(known)
    events = load_events()
    design = load_design() if {"g1", "g3", "g4", "g5", "d2", "d3", "d4"} & set(steps) else None
    bases = hist = None
    if {"g3", "d1", "d2"} & set(steps):
        totals, hist = receipts(events, refresh="--refresh" in sys.argv)
        bases = unit_bases(events, totals, promo_terms(events))
        bases.select("id", "item", "arm", "settle", "recorded", "paid", "received", "free_recorded", "free_missing").write_parquet(
            OUT / "unit_bases.parquet")
    run = {"g1": lambda: g1(events, design), "g3": lambda: g3(bases, design), "d1": lambda: d1(bases),
           "d2": lambda: d2(bases, hist, design), "g2": g2, "g4": lambda: g4(design), "g5": lambda: g5(design),
           "d3": lambda: d3(design), "d4": lambda: d4(design)}
    for name, step in run.items():
        if name in steps:
            reseed()
            step()


if __name__ == "__main__":
    main()
