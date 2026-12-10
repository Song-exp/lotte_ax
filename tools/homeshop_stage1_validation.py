"""Compare representations on identical future broadcasts, using monthly expanding windows."""

from dataclasses import dataclass
from html import escape

import numpy as np
import polars as pl
from scipy import sparse
from scipy.linalg import solve
from threadpoolctl import threadpool_limits


FIRST_TEST = "2024-11"
FIRST_FINAL = "2026-08"
RIDGE = 20.0
MIN_GAIN_PP = 0.001
BASE = ("channel", "duration", "category", "contract")


@dataclass
class Fold:
    month: str
    gram: np.ndarray
    rhs: np.ndarray
    columns: dict
    test_x: sparse.csr_matrix
    viewers: np.ndarray
    orders: np.ndarray
    expected_viewers: np.ndarray
    baseline: np.ndarray
    group_baselines: dict
    ten: np.ndarray
    cold: np.ndarray

    def predict(self, names):
        cols = np.concatenate([self.columns[name] for name in ("constant", *names)])
        coef = solve(self.gram[np.ix_(cols, cols)], self.rhs[cols], assume_a="pos")
        return np.clip(self.test_x[:, cols] @ coef, 0.0, 1.0)


def categorical_block(values, train_end, stop):
    """Learn levels on earlier months. Unseen levels have a zero indicator vector."""
    values = values[:stop]
    levels = np.unique(values[:train_end])
    indices = np.searchsorted(levels, values)
    known = (indices < len(levels)) & (levels[np.minimum(indices, len(levels) - 1)] == values)
    rows = np.flatnonzero(known)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, indices[rows])), shape=(stop, len(levels)))


def numeric_block(values, train_end, stop):
    valid = np.isfinite(values[:train_end])
    fitted = values[:train_end][valid]
    center = np.mean(fitted) if fitted.size else 0.0
    scale = np.std(fitted) if fitted.size else 0.0
    missing = ~np.isfinite(values[:stop])
    z = np.where(missing, 0.0, (values[:stop] - center) / (scale or 1.0))
    return sparse.csr_matrix(np.column_stack([z, missing]))


def inputs(frame):
    c = pl.col
    frame = frame.sort("month", "BD_START_DT", "BD_PRGM_ID").with_columns(
        pl.concat_str("CHANNEL", "hour", separator="·").alias("channel_hour"),
        pl.concat_str("CHANNEL", "slot", separator="·").alias("channel_slot"),
        c("BASE_PRICE").log1p().alias("log_price"),
        c("sku_history").log1p().alias("log_history"),
        pl.when(c("registered_benefit") == "coupon").then(
            pl.min_horizontal(c("DC_SAVU_RATE") / 100, c("MAX_DC_SAVU_AMT") / c("BASE_PRICE"))
        ).otherwise(0.0).alias("effective_coupon"),
        pl.when(c("registered_benefit") == "points").then(c("DC_SAVU_RATE") / 100)
        .otherwise(0.0).alias("point_rate"),
    )
    categorical = {name: frame[col].to_numpy().astype(str) for name, col in {
        "channel": "CHANNEL", "duration": "EXPT_RUN_MTIME", "category": "CATEGORY_NM",
        "contract": "SPCOT_YN", "hour": "channel_hour", "slot": "channel_slot",
        "weekday": "weekday", "weekend": "weekend", "band": "price_band", "final_promo": "registered_benefit",
    }.items()}
    numeric_names = (
        "log_price", "relative_price", "log_history", "sku_last_cvr", "sku_last3_cvr",
        "sku_cum_cvr", "sku_28d_cvr", "sku_90d_cvr", "cat_channel_cvr",
        "fallback_cvr", "fine_fallback_cvr", "fallback_hour_cvr", "fine_fallback_hour_cvr",
        "supplier_cvr", "ec_interest", "etv_interest", "peer_category", "app_share",
        "recent_category_airings_7d", "recent_category_airings_28d", "effective_coupon", "point_rate",
    )
    numeric = {name: frame[name].cast(pl.Float64).to_numpy() for name in numeric_names}
    return frame, categorical, numeric


def make_fold(frame, categorical, numeric, month, start, stop):
    blocks = [sparse.csr_matrix(np.ones((stop, 1)))]
    columns = {"constant": np.array([0])}
    offset = 1
    for source, create in [(categorical, categorical_block), (numeric, numeric_block)]:
        for name, values in source.items():
            block = create(values, start, stop)
            columns[name] = np.arange(offset, offset + block.shape[1])
            blocks.append(block)
            offset += block.shape[1]
    matrix = sparse.hstack(blocks, format="csr")
    train_x = matrix[:start]
    viewers = frame["VIEWER_CNT"].to_numpy()
    orders = frame["ORDER_COUNT"].to_numpy()
    if (viewers[:stop] <= 0).any():
        raise ValueError("Conversion requires positive actual exposure")
    weights = viewers[:start] / np.mean(viewers[:start])
    gram = (train_x.T @ train_x.multiply(weights[:, None])).toarray()
    gram.flat[::len(gram) + 1] += RIDGE
    gram[0, 0] -= RIDGE
    rhs = train_x.T @ (weights * orders[:start] / viewers[:start])

    keys = ["CHANNEL", "hour", "EXPT_RUN_MTIME"]
    averages = frame[:start].group_by(keys).agg(pl.col("VIEWER_CNT").mean().alias("expected"))
    test = frame[start:stop]
    expected = (test.select(keys).join(averages, on=keys, how="left", maintain_order="left",
                                      validate="m:1")["expected"].fill_null(float(np.mean(viewers[:start]))).to_numpy())
    historical = test.select(pl.coalesce("sku_cum_cvr", "cat_channel_cvr", "global_cvr")).to_series().to_numpy()
    group_baselines = {granularity: test.select(pl.coalesce(feature, "cat_channel_cvr", "global_cvr")).to_series().to_numpy()
                       for granularity, feature in [("hour", "fallback_hour_cvr"), ("slot", "fallback_cvr")]}
    if not np.isfinite(historical).all():
        raise ValueError("Past average benchmark is missing")
    return Fold(month, gram, rhs, columns, matrix[start:], viewers[start:stop], orders[start:stop],
                expected, historical, group_baselines, np.isin(test["slot"].to_numpy(), ["10:00", "10:40"]),
                test["sku_history"].to_numpy() == 0)


def predict_folds(folds, features):
    return [fold.baseline if features is None else fold.predict(features) for fold in folds]


def score(folds, predictions, subset=None):
    count = 0
    views = orders = error_cvr = error_orders = 0.0
    monthly = {}
    for fold, prediction in zip(folds, predictions, strict=True):
        keep = getattr(fold, subset) if subset else slice(None)
        v, y, estimate = fold.viewers[keep], fold.orders[keep], prediction[keep]
        if not len(v):
            continue
        errors = np.abs(estimate * v - y).sum()
        monthly[fold.month] = 100 * errors / v.sum()
        error_cvr += errors
        error_orders += np.abs(estimate * fold.expected_viewers[keep] - y).sum()
        views += v.sum()
        orders += y.sum()
        count += len(v)
    return {"n": count, "mae": 100 * error_cvr / views if views else None,
            "wape": 100 * error_orders / orders if orders else None, "months": monthly}


def evaluate(frame):
    frame, cats, nums = inputs(frame)
    month_values, starts, counts = np.unique(frame["month"].to_numpy(), return_index=True, return_counts=True)
    ranges = [(str(month), int(start), int(start + count))
              for month, start, count in zip(month_values, starts, counts, strict=True) if month >= FIRST_TEST]
    with threadpool_limits(limits=1):
        validation = [make_fold(frame, cats, nums, month, start, stop)
                      for month, start, stop in ranges if month < FIRST_FINAL]
        if not validation or not any(month >= FIRST_FINAL for month, _, _ in ranges):
            raise ValueError("Both rolling validation and final evaluation months are required")
        selected = list(BASE)
        decisions = []

        def compare(title, options, inspect_ten=False):
            rows = []
            for label, additions in options:
                predictions = predict_folds(validation, (*selected, *additions))
                values = score(validation, predictions)
                local = score(validation, predictions, "ten") if inspect_ten else None
                rows.append({"name": label, "features": additions, "score": values, "local": local})
            base = rows[0]["score"]
            best = rows[0]
            for row in rows:
                trial = row["score"]
                row["wins"] = sum(trial["months"][month] < loss for month, loss in base["months"].items())
                if (base["mae"] - trial["mae"] >= MIN_GAIN_PP and row["wins"] > len(base["months"]) / 2
                        and trial["mae"] < best["score"]["mae"]):
                    best = row
            selected.extend(best["features"])
            decisions.append({"title": title, "winner": best["name"], "rows": rows})
            return best["features"]

        time = compare("편성 시간", [("1시간", ("hour",)), ("30분 · 실제 시작 시각", ("slot",))], True)
        compare("요일", [("요일 구분 없음", ()), ("평일·주말", ("weekend",)), ("월~일", ("weekday",))])
        compare("같은 상품의 이력", [("사용하지 않음", ()), ("직전 1회", ("log_history", "sku_last_cvr")),
                ("최근 최대 3회", ("log_history", "sku_last3_cvr")), ("최근 28일", ("log_history", "sku_28d_cvr")),
                ("최근 90일", ("log_history", "sku_90d_cvr")), ("누적 전체", ("log_history", "sku_cum_cvr"))])
        slot_fallback = "fallback_cvr" if time == ("slot",) else "fallback_hour_cvr"
        price_fallback = "fine_fallback_cvr" if time == ("slot",) else "fine_fallback_hour_cvr"
        compare("유사 편성의 과거 전환율", [("사용하지 않음", ()), ("품목·채널", ("cat_channel_cvr",)),
                ("품목·채널·시간대", (slot_fallback,)), ("품목·가격대·채널·시간대", (price_fallback,))])
        compare("가격 표현", [("가격 구분 없음", ()), ("실제 가격(로그)", ("log_price",)),
                ("공통 가격대", ("band",)), ("품목 안 상대가격", ("relative_price",))])
        signals = [("협력사 유사 상품", ("supplier_cvr",)), ("EC·ETV 관심도", ("ec_interest", "etv_interest")),
                   ("자사 동시 편성", ("peer_category",)), ("과거 앱 주문 비중", ("app_share",)),
                   ("최근 품목 편성 횟수", ("recent_category_airings_7d", "recent_category_airings_28d"))]
        compare("추가 신호", [("추가 없음", ()), *signals, ("다섯 묶음 함께", tuple(f for _, group in signals for f in group))])

        final = [make_fold(frame, cats, nums, month, start, stop)
                 for month, start, stop in ranges if month >= FIRST_FINAL]
        selected_test = predict_folds(final, selected)
        benchmark = predict_folds(final, None)
        coarse = predict_folds(final, (*BASE, "hour"))
        val_pred = predict_folds(validation, selected)
        promo_checks = [("선택한 입력만", score(validation, val_pred))]
        for label, extra in [("최종 등록 행사 종류 추가", ("final_promo",)),
                             ("행사 종류와 쿠폰 실효율·적립률 추가", ("final_promo", "effective_coupon", "point_rate"))]:
            promo_checks.append((label, score(validation, predict_folds(validation, (*selected, *extra)))))
        return {
            "decisions": decisions, "selected": [d["winner"] for d in decisions],
            "promo_checks": promo_checks,
            "validation": score(validation, val_pred), "val_base": score(validation, predict_folds(validation, None)),
            "final": score(final, selected_test), "baseline": score(final, benchmark), "coarse": score(final, coarse),
            "group_base": score(final, [fold.group_baselines[time[0]] for fold in final]),
            "cold_final": score(final, selected_test, "cold"), "cold_base": score(final, benchmark, "cold"),
            "ten_final": score(final, selected_test, "ten"), "ten_base": score(final, benchmark, "ten"),
        }


def render_validation(result, table):
    def metrics(value):
        if not value["n"]:
            return ["0", "—", "—"]
        return [f'{value["n"]:,}', f'{value["mae"]:.4f}', f'{value["wape"]:.2f}%']

    candidates = []
    for block in result["decisions"]:
        reference = block["rows"][0]["score"]["mae"]
        for index, row in enumerate(block["rows"]):
            change = row["score"]["mae"] - reference
            candidates.append([block["title"], row["name"], f'{row["score"]["mae"]:.4f}',
                               f"{change:+.4f}" if index else "기준", str(row["wins"]) if index else "—",
                               "선택" if row["name"] == block["winner"] else ""])
    trials = table(["무엇을 바꿨나", "사용한 값", "전환율 오차(%p)", "기준 대비 오차(%p)", "오차가 줄어든 달", "결과"],
                   candidates, "검증 기간에 입력을 하나씩 바꿔 본 결과")
    ten_rows = [[row["name"], *metrics(row["score"]), f'{row["local"]["n"]:,}', f'{row["local"]["mae"]:.4f}']
                for row in result["decisions"][0]["rows"]]
    time_table = table(["시간 구분", "전체 방송", "전체 오차(%p)", "주문 오차", "10시 대상 방송", "10시 대상 오차(%p)"],
                       ten_rows, "같은 10시 방송에서 1시간과 30분 예측 비교")
    final_rows = [[label, *metrics(result[key])] for label, key in [
        ("검증 · 상품 과거 평균", "val_base"), ("검증 · 선택한 입력", "validation"),
        ("마지막 3개월 · 상품 과거 평균", "baseline"), ("마지막 3개월 · 같은 품목·채널·시간의 과거 평균", "group_base"),
        ("마지막 3개월 · 1시간 단위 기본 회귀", "coarse"),
        ("마지막 3개월 · 선택한 입력", "final"), ("그중 상품·채널 첫 관측 · 과거 평균 대체", "cold_base"),
        ("그중 상품·채널 첫 관측 · 선택한 입력", "cold_final"), ("그중 10:00·10:40 · 상품 과거 평균", "ten_base"),
        ("그중 10:00·10:40 · 선택한 입력", "ten_final")]]
    comparison = table(["기간과 예측 방법", "평가 방송", "전환율 오차(%p)", "주문 오차(WAPE)"], final_rows,
                       "변수 선택에 사용하지 않은 마지막 석 달의 예측 결과")
    retained = [f'{escape(d["title"])}에서는 {escape(d["winner"])}' for d in result["decisions"][1:]
                if d["winner"] != d["rows"][0]["name"]]
    choices = (f'채널·예정 방송 길이·품목·일반/특약을 기본으로 사용하고, 시간은 '
               f'{escape(result["selected"][0])} 단위로 묶었습니다. ')
    choices += (", ".join(retained) + "를 추가했습니다." if retained
                else "요일·상품 이력·가격·추가 신호를 더해도 아래 선택 기준을 넘을 만큼 오차가 줄지 않았습니다.")
    supplements = table(["추가로 알려준 조건", "검증 방송", "전환율 오차(%p)", "주문 오차(WAPE)"],
                        [[label, *metrics(s)] for label, s in result["promo_checks"]],
                        "최종 등록 행사 정보가 모두 알려졌다고 가정한 검증 기간 참고 성적")
    before, after = result["baseline"]["mae"], result["final"]["mae"]
    direction = "줄었습니다" if before > after else "늘었습니다" if after > before else "같았습니다"
    final_months = result["final"]["months"]
    month_table = table(["평가 월", "상품 과거 평균 오차(%p)", "선택한 입력 오차(%p)"],
                        [[m, f'{result["baseline"]["months"][m]:.4f}', f"{err:.4f}"] for m, err in final_months.items()],
                        "마지막 석 달 월별 전환율 오차")
    series = [("같은 상품의 지난 방송", before),
              ("같은 품목·채널·시간 평균", result["group_base"]["mae"]), ("선택한 모델", after)]
    ceiling = max(0.1, np.ceil(max(value for _, value in series) * 10) / 10)
    bars = "".join(f'<li><span>{label}</span><div class="bar-track" aria-hidden="true">'
                   f'<i style="width:{100 * value / ceiling:.4f}%"></i></div><b>{value:.4f}%p</b></li>'
                   for label, value in series)
    return f"""<section id="validation"><h2>다음 달 방송을 예측하면 무엇이 달라지나?</h2>
<p>2023년 11월~2024년 10월로 첫 모델을 만들고, 2024년 11월부터 매달 전월까지의 자료를 모아 다음 달 방송을 예측했습니다.
2026년 7월까지 21개월에서 입력을 골랐습니다. 8~10월에는 고른 구성을 고정하고 매달 이전 방송으로 모델을 다시 학습했습니다.</p>
<p>전환율 오차는 방송별로 예측값과 실제값이 몇 %p 차이 났는지 보고, 시청 노출이 많은 방송에 더 큰 비중을 줘 계산합니다. 작을수록 정확합니다.</p>
<h3>시간을 나누면 10시 방송의 오차도 줄어드나?</h3>{time_table}
<p>검증 기간 전체와 실제로 구분이 달라지는 10:00·10:40 방송을 함께 비교했습니다.</p>
<h3>어떤 입력을 남겼나?</h3><p>{choices}</p>
<p>시간, 요일, 상품 이력, 유사 편성, 가격, 추가 신호 순으로 한 묶음씩 비교했습니다.
각 묶음의 첫 후보보다 전체 전환율 오차가 0.001%p 이상 작고, 검증 기간의 절반이 넘는 달에서 오차가 줄어든 후보 중 오차가 가장 작은 값을 골랐습니다. 이 기준을 넘는 값이 없으면 첫 후보를 유지했습니다.</p>
<details><summary>입력별 오차와 개선된 달 수 보기</summary>{trials}</details>
<details><summary>최종 행사 종류와 조건을 미리 안다고 가정하면 어떨까요?</summary>{supplements}
<p>같은 검증 방송에서 최종 등록 행사 종류와 기준가 한 개에 쿠폰 상한을 적용한 할인율, 등록 적립률을 차례로 알려주고 다시 예측했습니다.
그 조건이 실제 편성 검토일에 확정됐는지 알 수 없어 최종 모델 선택에서 제외했습니다.</p></details>
<h3>고른 입력으로 마지막 석 달을 예측한 결과</h3>
<p>최종 {result["final"]["n"]:,}회에서 전환율 오차는 상품 과거 평균 {before:.4f}%p에서 선택한 입력 {after:.4f}%p로 {direction}.</p>
<figure class="error-figure"><figcaption>마지막 3개월의 전환율 오차 · 막대 범위 0~{ceiling:.1f}%p</figcaption>
<ul>{bars}</ul></figure>
<p>같은 품목·채널·시간의 과거 평균과 선택한 모델의 오차 차이는 {abs(result["group_base"]["mae"] - after):.4f}%p입니다.
다음 달 주문까지 예측한 오차는 선택한 모델에서 {result["final"]["wape"]:.2f}%였습니다. 주문 수에는 전환율과 시청 노출 두 예측의 오차가 함께 들어갑니다.</p>
<details><summary>기간·대상별 전환율 오차와 주문 수 오차 보기</summary>{comparison}</details>
<details><summary>마지막 세 달을 각각 보기</summary>{month_table}</details>
<details><summary>모델과 오차는 어떻게 계산했나?</summary>
<p>상품 과거 평균은 같은 상품·채널의 지난 주문 합을 노출 합으로 나눴습니다. 이력이 없으면 품목·채널, 전체 순으로 넓혔습니다.
같은 품목·채널·시간의 과거 평균은 선택한 시간 단위의 방송만 모아 같은 방식으로 계산했습니다.
비교 모델은 채널·예정 길이·품목·일반/특약에 후보 입력을 추가한 릿지 회귀입니다. 채널별 시간의 차이를 허용했습니다.
수치 평균과 표준편차, 범주 목록은 매달 학습 기간에서 구했습니다. 수치 결측은 학습 평균으로 채우고 결측 표시도 넣었습니다.
노출에 비례한 학습 가중치의 평균은 1, 정규화 강도는 20으로 고정했습니다.
실제 당회 시청 노출·최종 등록 행사·당회 결제 실적은 예측 입력에서 제외했습니다.</p>
<p>전환율 오차는 방송별 예측률과 관측률의 차이를 절댓값으로 구해 실제 노출 수로 가중한 평균(%p)입니다.
주문 수는 예측 전환율에 과거 같은 채널·시작 시·예정 길이의 평균 노출을 곱해 계산했습니다. 과거에 없는 조합에서는 학습 기간 전체 평균을 썼습니다.
주문 오차(WAPE)는 주문 수 절대오차 합을 실제 주문 합으로 나눴습니다. 두 지표 모두 작을수록 잘 맞습니다.</p></details></section>"""
