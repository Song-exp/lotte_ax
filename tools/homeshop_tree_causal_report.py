"""Render the observed matched Phase 2 estimates alongside the Phase 1 comparison."""

import json
from math import isclose
from pathlib import Path

import polars as pl

from homeshop_observed_increment import run as observed_coupon


DATA = Path(__file__).resolve().parents[1] / "data/processed/homeshop"
FULL_REPORT = "홈쇼핑_1단계_전환율_EDA.html"


def render(table, directory=None):
    """Use the same observed cohorts, estimands and sample sizes as the main EDA."""
    directory = DATA if directory is None else Path(directory)
    candidates = json.loads((directory / "stage1_candidate_study.json").read_text(encoding="utf-8"))
    rows = []
    examples = {}
    for key in ("contrasts", "promo_contrasts"):
        baseline = {r["scope"]: r for r in candidates[key] if r["variant"] == "baseline"}
        for scope in ("TV", "EC", "ETV"):
            r = baseline[scope]
            examples[key, scope] = r
            comparison = "5% 쿠폰 등록 − 미등록" if key == "contrasts" else (
                "운영상 혜택 O − X" if scope == "TV" else "전체 행사 등록 − 미등록")
            rows.append([scope, comparison, f'{r["blocks"]:,}', f'{r["n_control"]:,}',
                         f'{r["n_treated"]:,}', f'{r["delta_net_units"]:+,.2f}', f'{r["delta_profit"]:+,.0f}'])
    support = table(["콘텐츠", "질문", "공통 조합", "대조 행", "처치 행", "순상품수량 차이(개)", "공헌이익 차이(원)"],
                    rows, "실제 지원안·비교안이 모두 관측된 조합의 처리군 가중 차이")

    fields = ["BD_PRGM_ID", "BD_START_DT", "BD_END_DT", "GOODS_CODE", "CATEGORY_NM", "CHANNEL",
              "start_hour", "EXPT_RUN_MTIME", "LIVE_YN", "return_observed", "registered_benefit",
              "DC_SAVU_RATE", "orders_net", "CONTB_PRFT_AMT"]
    coupon = observed_coupon(pl.read_parquet(directory / "stage2_broadcast_panel.parquet", columns=fields))
    full, scored = coupon["all_observed"], coupon["scored_observed"]
    audit = examples["contrasts", "TV"]
    if ((full["base_episodes"], full["trial_episodes"], full["cells"]) !=
            (audit["n_control"], audit["n_treated"], audit["blocks"]) or not isclose(
                full["outcomes"]["CONTB_PRFT_AMT"]["difference"], audit["delta_profit"], abs_tol=.01)):
        raise ValueError("The TV coupon comparison and the saved matched contrasts refer to different cohorts")
    full_profit = full["outcomes"]["CONTB_PRFT_AMT"]
    before = scored["outcomes"]["CONTB_PRFT_AMT"]["difference"]
    adjusted = scored["outcomes"]["residual_CONTB_PRFT_AMT"]
    return f"""<section id="stage2-matched"><h2>2단계 · 프로모션이 만든 수량과 이익 차이를 어떻게 추정하는가</h2>
<p><strong>주 모형은 정확 매칭 후 처치 건수로 가중한 평균차 추정이다.</strong> 기본안과 제안안을 둘 다 관측한 조합만 고른다.
각 조합에서 실측 Y의 제안안 평균에서 기본안 평균을 빼고, 해당 조합의 제안안 회차·판매일 수로 가중해 전체 평균을 구한다.
대상은 비교안을 관측할 수 있는 실제 처치군이다(공통 지지영역의 ATT). 같은 조건 안에서 지원 배정과 잠재 실적이 비교 가능하고 다른 행사의 이월·동시 영향이 통제될 때 인과 증분으로 해석한다.</p>
<ul><li><strong>TV.</strong> 21일 추적을 마친 40·60분 방송에서 동일 SKU·채널·시작 시·예정 길이·생재방 여부·연도분기를 맞춘다. 등록 쿠폰·적립은 실측 요율별, 사은품은 등록 여부별로 미등록과 비교하며 양쪽에서 카드 사용을 허용한다.</li>
<li><strong>EC·ETV.</strong> 21일 추적이 끝난 동일 채널·상품 중분류·요일·연도분기의 판매일을 맞춘다. 구매가 없던 판매일도 원천 방문 자료에 있으면 포함한다. 결과는 중분류·일당 표본 순상품수량과 표본 공헌이익이다.</li>
<li><strong>카드.</strong> TV 운영 O/X에서는 등록 행사가 있거나 전수 청구할인액이 양수면 처치군, 미등록·청구할인 0원이면 대조군이다. 무이자 수수료만 발생한 방송은 대조군에 남는다. 구매 이후 관측한 카드 사용에는 선택이 개입한다. 카드 7%와 10% 제공의 인과 비교에는 각 방송에서 구매 전 제시한 메뉴와 미제공 기준이 필요하다. 온라인 O/X는 등록 여부를 사용한다.</li></ul>
{support}
<p>수치는 콘텐츠당 처치−대조 실측 차이다. TV 순상품수량은 고정 단가와 완료 실적에서 복원한다. 온라인은 완료 주문 표본의 수량을 합산한다.
같은 방송이나 판매일은 질문에 따라 다시 쓰이므로 두 비교의 행 수는 합산하지 않는다.</p>
<p><strong>불확실성.</strong> 5% 등록 TV 비교의 {full["cells"]:,}쌍·{full["skus"]:,} SKU에서 회차당 공헌이익 차이는
{full_profit["difference"]:+,.0f}원이다(SKU 단위 3,000회 재표집 95% 구간 {full_profit["ci95"][0]:+,.0f}~{full_profit["ci95"][1]:+,.0f}원).
과거 미등록 실적 이력이 있는 {scored["cells"]:,}쌍·{scored["skus"]:,} SKU만 남겨 같은 회차에서 비교하면 보정 전 {before:+,.0f}원,
양쪽 실적에서 월초 당시 사용 가능한 기본 실적 예측을 차감하면 {adjusted["difference"]:+,.0f}원(95% 구간 {adjusted["ci95"][0]:+,.0f}~{adjusted["ci95"][1]:+,.0f}원)이다.
별도 구성별 표는 TV의 SKU 하나, 온라인의 연도분기 하나를 차례로 제외한 민감도 범위도 제시한다.</p>
<p><strong>1단계와의 연결.</strong> 미관측 요율을 시뮬레이션한 행의 수는 2단계 실측 표본에 더하지 않는다. 1단계의 확정 모델을 보정용으로 검증할 때는 과거 데이터만으로 예측한 기본안 실적을 양 군에 같은 규칙으로 붙이고, 원래 매칭 차이와 잔차 매칭 차이를 같은 표본에서 비교한다.
추후 공통 지지와 독립적인 행사 수가 충분한 비교에는 처치 확률과 결과 모형을 따로 학습하는 교차적합 이중강건 추정을 추가 검증할 수 있다. 현재 보고한 효과는 위의 정확 매칭 추정값이다.
<a href="{FULL_REPORT}#content-effects">콘텐츠·혜택·관측 요율별 실측 차이</a> · <a href="{FULL_REPORT}#domain-design">TV 사전 수요 보정과 불확실성</a></p></section>"""
