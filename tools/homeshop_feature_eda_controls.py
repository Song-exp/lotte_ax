"""Summarize pre-decision covariates and matched broadcast support for the feature EDA."""

import polars as pl
from homeshop_feature_eda_offers import OFFERS, registered_offer


C = pl.col
SLOT = ["GOODS_CODE", "CHANNEL", "start_hour", "EXPT_RUN_MTIME", "LIVE_YN"]
QUARTER_SLOT = [*SLOT, "quarter"]
HISTORY = ["GOODS_CODE", "CHANNEL", "EXPT_RUN_MTIME"]


def with_previous_month_history(panel):
    broadcasts = panel.select(
        "BD_PRGM_ID", "BD_START_DT", "BD_END_DT", *SLOT, "BASE_PRICE",
        "ORDER_COUNT", "registered_benefit", "DC_SAVU_RATE", "return_observed",
    ).with_columns(
        month=C("BD_START_DT").dt.truncate("1mo"),
        quarter=C("BD_START_DT").dt.truncate("1q"),
        minute=C("BD_START_DT").dt.minute().cast(pl.Float64),
        arm=registered_offer(),
    )
    batches = []
    for cutoff in sorted(broadcasts["month"].unique()):
        prior = (broadcasts.filter(C("BD_END_DT") <= cutoff).group_by(HISTORY)
                 .agg(C("ORDER_COUNT").mean().alias("prior_orders"),
                      C("BD_END_DT").max().alias("prior_end")))
        current = broadcasts.filter((C("month") == cutoff) & C("arm").is_not_null())
        batches.append(current.join(prior, on=HISTORY, how="left", validate="m:1"))
    return pl.concat(batches).with_columns(
        gap_days=(C("BD_START_DT") - C("prior_end")).dt.total_seconds() / 86400,
        history_present=100 * C("prior_orders").is_not_null().cast(pl.Float64),
    )


def paired_sample(frame, keys):
    shared = frame.group_by(keys).agg(C("arm").n_unique().alias("arms")).filter(C("arms") == 2)
    return frame.join(shared.select(keys), on=keys, how="semi")


def balanced_values(frame, keys, variable, base, alternative):
    # Within a shared slot each arm gets one mean. Use only slots observed on both sides.
    groups = frame.group_by(keys).agg(
        C(variable).filter(C("arm") == base).mean().alias("base"),
        C(variable).filter(C("arm") == alternative).mean().alias("alternative"),
    ).drop_nulls()
    return groups.height, groups["base"].mean(), groups["alternative"].mean()


def display_pair(reference, alternative, precision):
    if reference is None or alternative is None:
        return "산출 불가"
    return f"{reference:,.{precision}f} / {alternative:,.{precision}f}"


def render_controls(panel, table):
    frame = with_previous_month_history(panel)
    overlap_rows, balance_rows = [], []
    measures = [("BASE_PRICE", "상품 기준가(원)", 0),
                ("history_present", "월초에 상품 이력이 있는 회차(%)", 1),
                ("prior_orders", "같은 상품의 과거 평균 주문(건)", 1),
                ("gap_days", "과거 방송 종료 후 경과일(일)", 1),
                ("minute", "같은 시 안의 평균 시작 분(분)", 1)]
    base = "none"
    for alternative, name_of_offer in OFFERS.items():
        label = "등록 행사 없음 → " + name_of_offer
        all_pair = frame.filter(C("arm").is_in([base, alternative]))
        matched = paired_sample(all_pair, SLOT)
        in_quarter = paired_sample(all_pair, QUARTER_SLOT)
        mature = paired_sample(all_pair.filter(C("return_observed")), QUARTER_SLOT)
        for tier, sample, keys in [
            ("전체", all_pair, None), ("같은 상품·편성", matched, SLOT),
            ("같은 상품·편성·분기", in_quarter, QUARTER_SLOT),
            ("같은 상품·편성·분기, 21일 추적", mature, QUARTER_SLOT),
        ]:
            overlap_rows.append([
                label, tier, f'{sample["arm"].eq(base).sum():,}',
                f'{sample["arm"].eq(alternative).sum():,}', f'{sample["GOODS_CODE"].n_unique():,}',
                "—" if keys is None else f"{sample.select(keys).n_unique():,}",
            ])
        for column, name, precision in measures:
            raw = [all_pair.filter(C("arm") == arm)[column].mean() for arm in (base, alternative)]
            count, left, right = balanced_values(mature, QUARTER_SLOT, column, base, alternative)
            balance_rows.append([label, name, display_pair(*raw, precision),
                                 display_pair(left, right, precision), str(count)])
    return f"""<section id="controls"><h2>Phase 1 · 어떤 방송을 대조군으로 쓸까요?</h2>
<p>기존 전환율 EDA는 채널·예정 길이·품목·일반/특약과 1시간 단위 시작 시각을 선택했습니다.
요일·가격 표현·상품 전환율 이력·온라인 관심도를 추가한 후보는 당시의 예측 개선 기준을 넘지 못했습니다.
이번 질문에서는 같은 상품의 기준가가 할인 상한에 걸리는지, 과거 수요가 높은 방송에 혜택이 몰렸는지도 봅니다.
따라서 상품 코드·기준가와 결정 전 주문 이력을 남기고, 시간은 1시간 단위로 맞추되 실제 시작 분을 함께 확인합니다.
<a href="홈쇼핑_1단계_전환율_EDA.html#validation">기존 전환율 피처 검증</a></p>
<h3>상품과 편성을 맞춘 뒤 양쪽 방송이 얼마나 남나요?</h3>
<p>표의 앞쪽 조건을 기준안, 뒤쪽을 후보안으로 읽습니다. ‘행사 없음’은 등록 행사가 없는 방송입니다.
양쪽이 모두 관측된 상품 코드·채널·시작 시(0~23)·예정 방송 길이·생방송 여부 조합만 남기고,
그다음 연도·분기와 21일 환불 추적 요건을 차례로 적용했습니다. 각 단계에서 양쪽이 있는지 다시 확인했습니다.</p>
{table(["비교", "범위", "기준안 방송(회)", "후보안 방송(회)", "상품(종)", "공유 조합(개)"],
       overlap_rows, "전체와 편성·시기·추적기간을 맞춘 뒤 남는 실제 회차")}
<h3>남은 대조군의 원래 수요도 비슷한가요?</h3>
<p>상품·채널·예정 길이가 같은 40·60분 방송 중 해당 월 1일 0시까지 끝난 이력만 모았습니다.
과거 평균 주문과 가장 최근 종료일부터 현재 편성까지의 경과일을 계산했습니다. 재편성 이력이 없을 때는 결측으로 두고 그 비중을 따로 표시합니다.</p>
{table(["비교", "편성 전 특성", "전체 기준안 / 후보안", "같은 편성·분기·21일 기준안 / 후보안", "양쪽 값이 있는 조합"],
       balance_rows, "같은 상품과 편성을 맞추기 전과 후의 평균")}
<p>전체는 각 회차에 같은 비중을 줬습니다. 오른쪽은 같은 상품·편성·분기 안에서 각 안의 평균을 구하고
양쪽 값이 모두 있는 조합에 같은 비중을 줬습니다. 이력 없는 방송도 이력 보유율의 분모에는 포함합니다.
가격·시작 분의 평균은 구성 차이를 점검하는 값입니다.</p>
<p><strong>피처 판단.</strong> 행사별로 원본과 상품 이력 유무·과거 평균 주문·재편성 간격의 균형을 확인합니다.
기획 당시 카드 조건, 쇼호스트·재고·MD의 배정 이유는 미확인이므로
여기서 확인한 균형은 기록된 편성 특성에 한정됩니다.</p></section>"""
