"""Select observed planning cases with the smallest factual forecast error among matched offers."""

from argparse import ArgumentParser
from collections import defaultdict
from html import escape
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

import polars as pl

from build_homeshop_stage1_eda import table
from homeshop_candidate_study import save_json


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/homeshop"
SOURCE = ROOT / "data/raw/홈쇼핑_AX_Challenge_데이터"
REPLAY = "stage2_multi_offer_replay.json"
OUTPUT = "stage2_planning_cards.json"
CHANNELS = ("LIVE", "ONETV", "EC", "ETV")
LABELS = {"coupon": "즉시할인 쿠폰", "points": "구매적립", "gift": "구매 사은품"}
TARGETS = ("units", "profit")


def plan_id(channel, row):
    if row.get("BD_PRGM_ID") is not None:
        return f"{channel}/{row['BD_PRGM_ID']}"
    return f"{channel}/{row['MGROUP']}/{row['DATE']}"


def normalized_level_error(row):
    return 100 * mean(abs(row[f"pred_{t}"] - row[f"obs_{t}"]) / row[f"scale_{t}"] for t in TARGETS)


def catalogs(source):
    data = source / "data"
    products = dict(pl.read_parquet(data / "products.parquet", columns=["GOODS_CODE", "GOODS_NAME"]).iter_rows())
    gifts = pl.read_parquet(data / "promotion_gifts.parquet", columns=["PROMO_CODE", "GIFT_CODE", "PUAMT"]).join(
        pl.read_parquet(data / "gifts.parquet", columns=["PROL_GIFT_CODE", "MODEL_NM", "OPRI"]),
        left_on="GIFT_CODE", right_on="PROL_GIFT_CODE", validate="m:1")
    return products, {r["PROMO_CODE"]: r for r in gifts.to_dicts()}


def selected_card(channel, benefit, candidate, products, gifts):
    score, _, _, key, contrast, row, cell = candidate
    tv = channel in ("LIVE", "ONETV")
    gift = gifts[row["ELIGIBLE_PROMO_CODE"]] if benefit == "gift" else {}
    for field in ("OPRI", "PUAMT", "GIFT_CODE"):
        if benefit == "gift" and row.get(field) is not None and row[field] != gift[field]:
            raise ValueError(f"Registered gift terms disagree for {key}: {field}")
    strata = cell["stratum"]
    plan = dict(plan_id=key, channel=channel, date=row["DATE"], planning_asof=row["planning_asof"],
                category_code=row["MGROUP"], category=row["CATEGORY_NM"])
    if tv:
        plan.update(broadcast_id=row["BD_PRGM_ID"], starts_at=row["BD_START_DT"],
                    sku=row["GOODS_CODE"], product=products[row["GOODS_CODE"]], live=strata["LIVE_YN"],
                    minutes=strata["EXPT_RUN_MTIME"], price_krw=row["BASE_PRICE"], planned_units=row["SALE_EXPT_CQTY"])
    offer = dict(type=benefit, campaign=row["ELIGIBLE_PROMO_CODE"],
                 rate_pct=None if gift else row["DC_SAVU_RATE"], cap_krw=None if gift else row["MAX_DC_SAVU_AMT"],
                 coupon_class=row["COUPON_DIV_CODE"])
    if gift:
        offer.update(gift_code=gift["GIFT_CODE"], gift_name=gift["MODEL_NM"], gift_offer_value_krw=gift["OPRI"],
                     gift_purchase_cost_krw=gift["PUAMT"])
    metrics, cell_metrics = {}, {}
    for t in TARGETS:
        on, off, actual, scale = (row[f"{prefix}_{t}"] for prefix in ("pred", "no_offer", "obs", "scale"))
        metrics[t] = dict(predicted_on=on, observed_on=actual, predicted_off=off, predicted_increment=on-off,
                          scale=scale, factual_absolute_error=abs(on-actual), factual_error_pct=100*abs(on-actual)/scale)
        group = cell[t]
        if not isclose(group["actual_delta"], group["treated_actual"]-group["control_actual"], abs_tol=1e-7):
            raise ValueError(f"Observed arm contrast differs for {key}: {t}")
        cell_metrics[t] = dict(observed_on_mean=group["treated_actual"], observed_off_mean=group["control_actual"],
                               predicted_increment=group["scenario_delta"], observed_difference=group["actual_delta"],
                               scale=group["scale"], increment_absolute_error=group["scenario_abs_error"],
                               increment_error_pct=100*group["scenario_abs_error"]/group["scale"])
    def evidence(r):
        result = dict(plan_id=plan_id(channel, r), date=r["DATE"], observed_units=r["obs_units"],
                      observed_profit_krw=r["obs_profit"])
        if tv:
            result["planned_units"] = r["SALE_EXPT_CQTY"]
        return result
    return dict(channel=channel, benefit=benefit, contrast=contrast, plan=plan, offer=offer,
                outputs=metrics, factual_joint_error_pct=score,
                match=dict(keys=strata, n_treated=cell["n_treated"], n_control=cell["n_control"],
                           treated=[evidence(r) for r in cell["treated_rows"]],
                           controls=[evidence(r) for r in cell["control_rows"]], outcomes=cell_metrics,
                           increment_joint_error_pct=cell["scenario_joint_error"]))


def build(directory=DATA, source=SOURCE):
    replay = json.loads((directory/REPLAY).read_text(encoding="utf-8"))
    products, gifts = catalogs(source)
    candidates, counts = defaultdict(list), defaultdict(list)
    seen = set()
    for result in replay["channels"]:
        channel, contrast = result["channel"], result["contrast"]
        benefit = contrast.rstrip("0123456789")
        counts[channel, benefit].append({"contrast": contrast, "eligible_treated": result["eligible_treated"],
                                        "matched_treated": result["matched_treated"], "matched_cells": result["cells"]})
        cell_count = 0
        for cell in result["all_cells"]:
            if (len(cell["control_rows"]) != cell["n_control"] or len(cell["treated_rows"]) != cell["n_treated"]
                    or not cell["control_rows"] or not cell["treated_rows"]):
                raise ValueError(f"Incomplete arms in {channel}/{contrast}")
            for row in cell["treated_rows"]:
                key = plan_id(channel, row)
                if key in seen or row["registered_benefit"] != benefit or any(row[f"scale_{t}"] <= 0 for t in TARGETS):
                    raise ValueError(f"Repeated or invalid treated plan {key}")
                seen.add(key)
                score = normalized_level_error(row)
                candidates[channel, benefit].append(
                    (score, cell["scenario_joint_error"], row["DATE"], key, contrast, row, cell))
                cell_count += 1
        if cell_count != result["matched_treated"]:
            raise ValueError(f"Matched plan counts disagree for {channel}/{contrast}")
    cards, coverage = [], []
    for channel in CHANNELS:
        for benefit in LABELS:
            group = candidates[channel, benefit]
            details = dict(channel=channel, benefit=benefit, matched_plans=len(group), contrasts=counts[channel, benefit])
            if group:
                best = min(group, key=lambda c: c[:4])
                scores = [item[0] for item in group]
                details.update(best_factual_error_pct=best[0], median_factual_error_pct=median(scores))
                card = selected_card(channel, benefit, best, products, gifts)
                card["matched_plan_count"] = len(group)
                cards.append(card)
            coverage.append(details)
    result = dict(source=REPLAY, model="stage1_adopted_model.json", period=replay["period"],
                  selection="후속 기간 미등록 대조군과 매칭된 집행안 중 채널×혜택 유형별 개별 실적 종합오차가 가장 작은 1건. "
                            "개별 수량·이익 절대오차를 각각 해당 행의 학습기간 실적 규모로 나눈 두 비율의 산술평균(%). "
                            "동점은 매칭 조합의 정규화 증분오차, 판매일, 식별자 순서.",
                  outcomes="TV 총주문수량·공헌이익, 온라인 표본 순상품수량·표본 공헌이익(원).",
                  interpretation="outputs는 선택 기획안 한 건의 예측 및 실제 집행 실적. 해당 건의 미등록 결과는 미관측. "
                                 "match는 같은 매칭 조합의 전체 적용/미등록 행에 대한 실측 평균과 적용행 평균 예측 증분. "
                                 "실현 카드할인은 양쪽에 허용. 실제 사은품 제안가 및 매입가는 등록 기획안의 메타데이터이고 "
                                 "TV 모형에서 사은품 입력은 유형, 온라인 모형에서는 제안가도 반영.",
                  coverage=coverage, cards=cards)
    save_json(result, directory/OUTPUT)
    return result


def number(value, decimals=0, signed=False):
    return format(value, f"{'+' if signed else ''},.{decimals}f")


def offer_label(offer):
    parts = [LABELS[offer["type"]]]
    if offer["rate_pct"] is not None:
        parts.append(f'{offer["rate_pct"]}%')
    return " ".join(parts)


def planning_cards_html(directory):
    data = json.loads((directory/OUTPUT).read_text(encoding="utf-8"))
    overview, detail_html = [], []
    for card in data["cards"]:
        p, offer = card["plan"], card["offer"]
        group, actual = card["match"], card["outputs"]
        tv = p.get("broadcast_id") is not None
        identity = f'{p["date"]} · {p["category"]}'
        if tv:
            identity = f'{p["starts_at"][:16].replace("T", " ")} · {p["product"]}'
        def level(t, d):
            return f'{number(actual[t]["predicted_on"],d)} / {number(actual[t]["observed_on"],d)}'
        overview.append([p["channel"], offer_label(offer), card["matched_plan_count"], identity, level("units",2),
                         level("profit",0), f'{number(card["factual_joint_error_pct"],2)}%'])
        conditions = [identity, f'기획 기준일 {p["planning_asof"][:10]}', f'행사 {offer["campaign"]}']
        if tv:
            conditions += [f'방송 {p["broadcast_id"]}', f'SKU {p["sku"]}', f'{p["minutes"]}분',
                           "생방송" if p["live"]=="Y" else "비생방송", f'기준가 {p["price_krw"]:,}원',
                           f'판매예상수량 {p["planned_units"]:,}개']
        else:
            conditions.append(f'상품 중분류 {p["category_code"]}')
        if offer["cap_krw"] is not None:
            conditions.append(f'혜택 상한 {offer["cap_krw"]:,}원')
        if offer["coupon_class"]:
            conditions.append(f'쿠폰 구분 {offer["coupon_class"]}')
        if offer["type"] == "gift":
            conditions += [f'사은품 {offer["gift_name"]} ({offer["gift_code"]})', f'제안가 {offer["gift_offer_value_krw"]:,}원',
                           f'매입가 {offer["gift_purchase_cost_krw"]:,}원']
        levels, effects = [], []
        for t, name, digits in (("units","수량(개)",2), ("profit","공헌이익(원)",0)):
            row, obj = actual[t], group["outcomes"][t]
            levels.append([name, *[number(row[k],digits) for k in ("predicted_on", "observed_on", "factual_absolute_error",
                           "predicted_off")], number(row["predicted_increment"],digits,True)])
            effects.append([name, number(obj["observed_on_mean"],digits), number(obj["observed_off_mean"],digits),
                            number(obj["observed_difference"],digits,True), number(obj["predicted_increment"],digits,True),
                            number(obj["increment_absolute_error"],digits)])
        level_table = table(["선택 기획안", "적용 예측", "적용 실측", "절대오차", "미등록 가정 예측", "예측 증분"],
                            levels, "선택한 실제 행의 기획안 복원")
        effect_table = table(["매칭 조합", "적용군 실측", "대조군 실측", "실측 차이", "평균 예측 증분", "증분 절대오차"],
                             effects, "선택된 기획안이 속한 조합의 증분 복원")
        control_ids = [f'{r["plan_id"]} ({r["date"]}, 사전 {r["planned_units"]}개)' if tv else r["plan_id"]
                       for r in group["controls"]]
        detail_html.append(f'<details><summary>{escape(p["channel"])} · {escape(offer_label(offer))} · {escape(identity)}</summary>'
                           f'<p>{" · ".join(escape(v) for v in conditions)}</p>{level_table}'
                           f'<p>같은 매칭 조건의 적용 {group["n_treated"]}건, 미등록 {group["n_control"]}건 평균</p>{effect_table}'
                           f'<p>미등록 대조 기록 · {escape(", ".join(control_ids))}</p></details>')
    summary = table(["채널", "혜택", "후보 기획안 수", "선정 기획안", "수량 예측 / 실측(개)",
                     "공헌이익 예측 / 실측(원)", "기획안 종합오차"], overview, "채널·유형별 실적 오차가 가장 작은 기획안")
    missing = [f'{r["channel"]} {LABELS[r["benefit"]]}' for r in data["coverage"] if not r["matched_plans"]]
    unsupported = f'<p>후속 기간에 미등록 대조군을 찾을 수 없었던 채널·유형은 {escape(", ".join(missing))}이다.</p>' if missing else ""
    return f"""<section id="planning-cards"><h2>5. 실제 기획안 중 예측이 가장 잘 맞은 사례</h2>
<p>같은 조건의 미등록 대조군을 찾은 과거 기획안에서 채널·혜택 유형별로 한 건씩 골랐다. 선택 기준은 개별 기획안의 수량과 공헌이익 절대오차를 각각 학습기간 실적 규모로 나누고,
두 비율을 같은 비중으로 평균한 값이다. 두 안의 증분 오차는 아래 상세에서 별도로 확인할 수 있다. 정산 결과를 보고 고른 사례이므로 전체 정확도는 전체 매칭 조합의 오차표로 판단한다.</p>
{summary}{unsupported}
<p>상세에는 선택 건의 고정 입력·변경할 혜택과 같은 매칭 조합의 실측을 담았다. 선택 건에서 미등록안을 실제 집행했을 때의 값은 관측할 수 없다.
온라인 실적은 채널×중분류×판매일 주문 표본이다. TV 사은품은 유형을 바꿔 예측하며 온라인은 제안가도 반영한다.</p>
{''.join(detail_html)}<p><a href="{OUTPUT}">대시보드용 기획안 JSON · 기획 조건, 양쪽 예측, 실적과 대조 기록</a></p></section>"""


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    output = build(args.data, args.source)
    print(f'{len(output["cards"])} cards selected across {len(output["coverage"])} channel/benefit groups.')
