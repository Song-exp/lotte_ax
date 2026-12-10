"""월초 당시 관측 가능한 대조 방송 이력으로 이후 대조 방송의 실적을 검증한다."""

from datetime import datetime, timedelta

import polars as pl


C = pl.col
FIRST_DEV = "2024-11"
FIRST_FINAL = "2026-08"
OUTCOMES = ("ORDER_COUNT", "orders_net", "CONTB_PRFT_AMT")
PRODUCT = ["GOODS_CODE", "CHANNEL", "EXPT_RUN_MTIME", "LIVE_YN"]
SLOT = ["CHANNEL", "EXPT_RUN_MTIME", "LIVE_YN", "hour"]
METHODS = {
    "category": "품목·가격대·편성 평균",
    "product": "동일 상품·채널·길이·생방송 여부 평균",
    "exact": "동일 상품·편성·시작 시 평균",
    "recent": "동일 상품·채널·길이·생방송 여부 최근 180일 평균",
}
POLICIES = {
    "category": ["category", "slot", "channel"],
    "product": ["product", "category", "slot", "channel"],
    "exact": ["exact", "product", "category", "slot", "channel"],
    "recent": ["recent", "product", "category", "slot", "channel"],
}


def score_months(panel):
    frame = panel.filter(C("is_control") & C("return_observed")).select(
        "BD_PRGM_ID", "BD_END_DT", "month", *PRODUCT, "hour", "price_band", "CATEGORY_NM", *OUTCOMES
    )
    if frame["BD_PRGM_ID"].n_unique() != frame.height or any(frame[name].null_count() for name in OUTCOMES):
        raise ValueError("대조 방송 키 또는 결과 지표가 누락·중복됐습니다.")
    folds = []
    for month in sorted(frame.filter(C("month") >= FIRST_DEV)["month"].unique()):
        first = datetime.strptime(month, "%Y-%m")
        prior = frame.filter(C("BD_END_DT") <= first - timedelta(days=21))
        current = frame.filter(C("month") == month)
        for name, keys in [
            ("channel", ["CHANNEL"]), ("slot", SLOT), ("category", ["CATEGORY_NM", "price_band", *SLOT]),
            ("product", PRODUCT), ("exact", [*PRODUCT, "hour"]), ("recent", PRODUCT),
        ]:
            history = prior
            if name == "recent":
                history = prior.filter(C("BD_END_DT") >= first - timedelta(days=180))
            means = history.group_by(keys).agg([C(y).mean().alias(f"{name}_{y}") for y in OUTCOMES])
            current = current.join(means, on=keys, how="left", validate="m:1")
        folds.append(current)
    if not folds:
        raise ValueError("시간순 검증에 필요한 대조 방송이 없습니다.")
    scored = pl.concat(folds).with_columns([
        pl.coalesce([C(f"{level}_{y}") for level in levels]).alias(f"policy_{method}_{y}")
        for method, levels in POLICIES.items() for y in OUTCOMES
    ])
    if any(scored[f"policy_{method}_{y}"].null_count() for method in METHODS for y in OUTCOMES):
        raise ValueError("해당 채널의 과거 대조 방송이 없어 전 회차를 평가할 수 없습니다.")
    return scored


def errors(frame, prefix):
    return frame.select([(C(f"{prefix}_{y}") - C(y)).abs().mean() for y in OUTCOMES]).row(0)


def format_metrics(values):
    return [f"{x:,.{digits}f}" if x is not None else "산출 불가" for x, digits in zip(values, (2, 2, 0))]


def render_backtest(panel, table):
    scored = score_months(panel)
    dev = scored.filter(C("month") < FIRST_FINAL)
    final = scored.filter(C("month") >= FIRST_FINAL)
    if dev.is_empty() or final.is_empty():
        raise ValueError("개발·최종 평가 대상 중 빈 기간이 있습니다.")
    common = dev.drop_nulls([f"{name}_{OUTCOMES[0]}" for name in METHODS])
    raw_rows, policy_rows, loss = [], [], {}
    for name, label in METHODS.items():
        support = dev[f"{name}_{OUTCOMES[0]}"].count()
        raw_rows.append((label, f"{support:,} ({support / dev.height:.1%})",
                         *format_metrics(errors(common, name))))
        dev_errors = errors(dev, f"policy_{name}")
        loss[name] = dev_errors[-1]
        policy_rows.append((label, *format_metrics(dev_errors)))
    winner = min(loss, key=loss.get)
    selected = METHODS[winner]
    validation_rows = []
    fallback_labels = {**METHODS, "slot": "채널·길이·생방송 여부·시작 시 평균", "channel": "채널 평균"}
    remaining = final
    sources = []
    for level in POLICIES[winner]:
        available = remaining[f"{level}_{OUTCOMES[0]}"].count()
        sources.append(f"{fallback_labels[level]} {available:,}회")
        remaining = remaining.filter(C(f"{level}_{OUTCOMES[0]}").is_null())
    if remaining.height:
        raise ValueError("이력 출처별 합계가 최종 검증 회차 수와 다릅니다.")
    for channel in ["전체", *sorted(final["CHANNEL"].unique())]:
        group = final if channel == "전체" else final.filter(C("CHANNEL") == channel)
        direct = group[f"{winner}_{OUTCOMES[0]}"].count()
        prefix = f"policy_{winner}"
        means = group.select([C(f"{prefix}_{y}").mean() for y in OUTCOMES]).row(0)
        actual = group.select([C(y).mean() for y in OUTCOMES]).row(0)
        comparisons = [f"{a} / {b}" for a, b in zip(format_metrics(means), format_metrics(actual))]
        validation_rows.append((channel, f"{group.height:,}", f"{direct / group.height:.1%}",
                                *comparisons, *format_metrics(errors(group, prefix))))
    error_headers = ["총주문 MAE(건)", "순주문 MAE(건)", "공헌이익 MAE(원)"]
    raw_table = table(["과거 대조 방송을 찾는 기준", "직접 적용 회차(비중)", *error_headers], raw_rows,
                      "개발기간 기준별 적용 범위와 공통 회차의 예측 오차")
    policy_table = table(["먼저 찾는 이력", *error_headers], policy_rows, "이력이 없는 경우까지 포함한 개발기간 오차")
    final_table = table(["채널", "검증 회차", "첫 기준 적용률", "총주문 예측 / 실제(건)", "순주문 예측 / 실제(건)",
                         "공헌이익 예측 / 실제(원)", *error_headers], validation_rows, "최종 기간의 채널별 대조 실적 예측")
    final_net_mae = errors(final, f"policy_{winner}")[1]
    finding = (f"개발 대조 방송 {dev.height:,}회의 공헌이익 오차가 가장 작았던 첫 기준은 ‘{selected}’입니다. "
               f"이 기준과 이력 대체 순서를 고정해 이후 {final.height:,}회에서 확인한 순주문 평균 절대오차는 "
               f"{final_net_mae:,.2f}건이었습니다.")
    return finding, f"""<section id="control-backtest"><h2>과거 대조 방송으로 다음 대조 방송의 실적을 얼마나 잘 예측했나</h2>
<p>각 월 1일에 다음 한 달의 방송을 예측했습니다. 계산 시점에 종료 후 21일이 지난 과거 대조 방송만 사용했습니다.
평가 대상도 최종 환불 기록까지 21일 이상 추적할 수 있는 대조 회차로 통일했습니다. 전수 자료에는 최종 집계가 저장되어 있어
21일 당시의 정확한 취소·반품 상태를 재현하는 데에는 한계가 있습니다. 결과는 회차당 총주문, 취소·반품을 차감한 순주문, 실현 공헌이익입니다.</p>
<h3>이력을 찾을 수 있는 비중과 같은 방송에서의 오차</h3>
<p>2024년 11월~2026년 7월 개발기간 {dev.height:,}회를 대상으로 각 기준의 이력 보유율을 셌습니다.
오른쪽 평균 절대오차(MAE)는 네 기준에서 모두 과거 회차를 찾은 {common.height:,}회에 한정해 비교했습니다.
품목·가격대 평균은 채널·방송 길이·생방송 여부·시작 시까지 맞춥니다. 최근 180일은 월초 전 180일 중 21일 추적 요건을 채운 방송입니다.</p>{raw_table}
<h3>이력이 없는 방송에도 적용할 기준 선택</h3>
<p>같은 상품에 시작 시 또는 최근 180일 조건을 더한 두 방법은 이력이 없으면 해당 조건을 풀어 같은 상품 이력을 봅니다.
상품 이력이 없으면 품목·가격대·편성 평균, 같은 편성 평균, 같은 채널 평균 순으로 찾습니다.
아래는 각 방법을 개발기간 {dev.height:,}회 전체에 적용한 결과입니다. 회차당 공헌이익 MAE가 가장 작은 <strong>{selected}</strong>을 기본 기준으로 선택했습니다.</p>{policy_table}
<h3>선택을 마친 뒤 2026년 8~10월에 확인한 결과</h3>
<p>선택한 기준과 대체 순서를 고정한 채 매월 과거 이력만 갱신했습니다. 최종 {final.height:,}회의 실제 적용 순서와 건수는
{' → '.join(sources)}입니다. 첫 기준 적용률은 가장 먼저 찾은 조건으로 예측한 비율입니다.
예측과 실제는 회차당 평균, MAE는 각 회차의 예측과 실제 차이의 절댓값 평균입니다.</p>{final_table}
<p>이 표는 사후에 카드 청구할인 실현액이 0원으로 확인된 미등록 방송의 재현 오차입니다. 방송 전에는 해당 회차에서 카드할인이 실제로
발생할지 알 수 없습니다. 이 기준을 행사 방송에 대입한 미시행 성과와 혜택의 순증분은 별도 검증이 필요합니다.</p></section>"""
