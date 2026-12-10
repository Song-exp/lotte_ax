"""Count broadcast-level comparison support after including realized card discounts."""

from datetime import datetime
import json

import polars as pl


C = pl.col
SLOT = ["GOODS_CODE", "CHANNEL", "start_hour", "EXPT_RUN_MTIME", "LIVE_YN"]
SLOT_QUARTER = [*SLOT, "quarter"]


def interaction_support_rows(directory):
    """Count distinct treated broadcasts with observed comparators, and complete four-arm strata."""
    panel = (
        pl.scan_parquet(directory / "stage2_broadcast_panel.parquet")
        .filter(C("return_observed") & C("EXPT_RUN_MTIME").is_in([40, 60]))
        .select("BD_PRGM_ID", "BD_END_DT", *SLOT, "CATEGORY_NM", C("BD_START_DT").dt.truncate("1q").alias("quarter"),
                (C("registered_benefit") != "none").alias("registered"), C("realized_card_discount").alias("card"))
        .collect()
    )
    evaluation_ids = (
        pl.scan_parquet(directory / "stage1_adopted_forecasts.parquet").filter(C("scope") == "TV")
        .select("BD_PRGM_ID").unique().collect()
    )
    replay = json.loads((directory / "stage2_multi_offer_replay.json").read_text(encoding="utf-8"))
    train_end = datetime.fromisoformat(replay["training"]["TV"]["latest_outcome_end"])
    periods = {
        "full": panel,
        "training": panel.filter(C("BD_END_DT") <= train_end),
        "evaluation": panel.join(evaluation_ids, on="BD_PRGM_ID", how="semi"),
    }
    registered, card = C("registered"), C("card")
    rows = {}
    for label, frame in periods.items():
        # Pool registration types. Four-arm coverage for one specific type cannot exceed this count.
        cells = frame.group_by(*SLOT_QUARTER, "CATEGORY_NM").agg(
            (~registered & ~card).sum().alias("clean"),
            (~registered & card).sum().alias("card_only"),
            (registered & ~card).sum().alias("registered_only"),
            (registered & card).sum().alias("both"),
        )
        rows[label] = {
            "total": frame.height,
            "total_cells": cells.height,
            "combined": cells["both"].sum(),
            "matched_registered_none": cells.filter((C("clean") + C("card_only")) > 0)["both"].sum(),
            "matched_clean": cells.filter(C("clean") > 0)["both"].sum(),
            "four_arm_cells": cells.filter(pl.min_horizontal("clean", "card_only", "registered_only", "both") > 0).height,
        }
    return rows


def common_airings(broadcasts, keys):
    common = broadcasts.group_by(keys).agg(C("reference").n_unique().alias("sides"))
    return broadcasts.join(common.filter(C("sides") == 2).select(keys), on=keys, how="semi")


def size_values(frame):
    reference_count = int(frame["reference"].sum())
    return [f"{reference_count:,}", f"{frame.height - reference_count:,}",
            f'{frame["GOODS_CODE"].n_unique():,}']


def distance_rows(matched):
    reference = matched.filter(C("reference")).select(
        *SLOT_QUARTER, C("BD_START_DT").alias("reference_start")
    )
    nearby = (
        matched.filter(~C("reference"))
        .join(reference, on=SLOT_QUARTER, how="inner")
        .with_columns(delta=(C("BD_START_DT") - C("reference_start")).dt.total_seconds())
        .group_by("BD_PRGM_ID")
        .agg(C("delta").filter(C("delta") > 0).min().alias("prior"), C("delta").abs().min().alias("either"))
    )
    rows = []
    for days in (7, 14, 28):
        counts = [(nearby[col] <= days * 86400).sum() for col in ("prior", "either")]
        rows.append([f"{days}일", *(f"{n:,}" for n in counts), f"{nearby.height:,}"])
    return rows


def render_overlap(panel, table):
    frame = panel.with_columns(quarter=C("BD_START_DT").dt.truncate("1q"), reference=C("is_control"))
    mature = frame.filter(C("return_observed"))
    same_slot = common_airings(mature, SLOT)
    matched = common_airings(mature, SLOT_QUARTER)
    stages = [
        ["전체 40·60분", *size_values(frame), "—"],
        ["21일 이상 추적", *size_values(mature), "—"],
        ["21일 · 동일 상품·편성", *size_values(same_slot), f"{same_slot.select(SLOT).n_unique():,}"],
        ["21일 · 동일 상품·편성·분기", *size_values(matched), f"{matched.select(SLOT_QUARTER).n_unique():,}"],
    ]
    by_group = []
    for field, kind in (("CHANNEL", "채널"), ("CATEGORY_NM", "상품군")):
        for label in mature[field].unique().sort():
            before = mature.filter(C(field) == label)
            after = matched.filter(C(field) == label)
            by_group.append([kind, label, *size_values(before)[:2], *size_values(after)])

    card = C("realized_card_discount")
    basic = C("is_control")
    reg = C("registered_benefit")
    coupon5 = (reg == "coupon") & (C("DC_SAVU_RATE") == 5)
    card_only = (reg == "none") & card
    arms = [
        ("전체 프로모션", basic, ~basic),
        ("카드청구할인", basic, card_only),
        ("쿠폰 전체 · 청구할인 0원", basic, (reg == "coupon") & ~card),
        ("쿠폰 전체 + 청구할인", basic, (reg == "coupon") & card),
        ("5% 쿠폰 · 청구할인 0원", basic, coupon5 & ~card),
        ("5% 쿠폰 + 청구할인", basic, coupon5 & card),
        ("적립 · 청구할인 0원", basic, (reg == "points") & ~card),
        ("적립 + 청구할인", basic, (reg == "points") & card),
        ("사은품 · 청구할인 0원", basic, (reg == "gift") & ~card),
        ("사은품 + 청구할인", basic, (reg == "gift") & card),
        ("5% 쿠폰 + 청구할인 (기준은 카드청구할인만)", card_only, coupon5 & card),
    ]
    arms_rows = []
    for label, base, trial in arms:
        pool = mature.filter(base | trial).with_columns(reference=base)
        shared = common_airings(pool, SLOT_QUARTER)
        arms_rows.append([label, *size_values(pool)[:2], *size_values(shared)])

    volume = (
        frame.filter(reg == "none")
        .with_columns(order_band=pl.when(C("ORDER_COUNT") < 10).then(pl.lit("0~9"))
                      .when(C("ORDER_COUNT") < 25).then(pl.lit("10~24"))
                      .when(C("ORDER_COUNT") < 50).then(pl.lit("25~49")).otherwise(pl.lit("50 이상")))
        .group_by("order_band").agg(pl.len().alias("n"), card.sum().alias("discounted"))
        .sort("order_band")
    )
    volume_rows = [[band, f"{n:,}", f"{positive:,}", f"{positive / n:.1%}"]
                   for band, n, positive in volume.iter_rows()]
    return f"""<section id="control-overlap"><h2>같은 조건에서 프로모션 방송을 비교할 대조군이 얼마나 남나요?</h2>
<p>기준은 등록 행사 없음과 전수 카드청구할인액 0원을 모두 만족한 방송입니다. 행사군에는 등록 쿠폰·적립·사은품 또는
카드청구할인 실현액이 양수인 방송을 포함합니다. 일반 카드결제와 무이자 수수료는 이 분류에서 별도로 다룹니다.
방송 ID당 한 행을 사용하며, 환불에 21일 이상의 추적 기간이 확보된 회차에서 양쪽 사례가 있는지 확인했습니다.</p>
{table(["범위", "대조군(회)", "행사군(회)", "상품(종)", "공유 조합(개)"], stages, "범위를 좁힐 때 남는 방송 수")}
<p>같은 편성은 상품 코드·채널·시작 시(0~23시)·예정 길이·생방송 여부가 모두 같은 조합입니다. 마지막 행은 연도와 분기까지
같아야 하며, 대조 방송 한 회를 여러 행사 방송이 공유할 수 있습니다. 각 열은 해당 조건에 해당하는 고유 회차 수입니다.</p>
<details><summary>채널·상품군별 비교 범위</summary>
{table(["구분", "값", "추적 가능 대조", "추적 가능 행사", "동일 편성·분기 대조", "동일 편성·분기 행사", "공유 상품(종)"],
       by_group, "채널 또는 상품군별 전체 추적 가능 회차와 동일 편성·분기의 겹침")}
<p>종류별로 나눈 각 표의 단위는 방송 회차입니다. 한 방송을 채널과 상품군에서 각각 세므로 두 구분을 더할 수 없습니다.</p></details>
<h3>혜택 조합별 비교 범위</h3>
{table(["비교할 행사", "추적 가능 기준", "추적 가능 행사", "동일 편성·분기 기준", "동일 편성·분기 행사", "공유 상품(종)"],
       arms_rows, "21일 이상 추적한 방송의 카드와 등록 행사 조합별 비교 규모")}
<p>각 행은 해당 기준과 행사만 남기고 일치 조합을 새로 찾았습니다. 마지막 행에서는 청구할인이 실현된 방송에서
5% 쿠폰 등록 유무를 비교합니다. 쿠폰 전체에는 5%가 포함되므로 행끼리 합산하지 않습니다. 혜택 실현 여부에 구매·환불의 영향이 있을 수 있습니다.</p>
<h3>비교 방송이 시간상 가까운가요?</h3>
{table(["시작 시각 간격", "이전에 대조군이 있는 행사(회)", "이전·이후 중 대조군이 있는 행사(회)", "동일 편성·분기 행사 전체(회)"],
       distance_rows(matched), "동일 편성·분기 행사에 시간 제한을 더했을 때의 후보 수")}
<p>대조군과 같은 편성·분기인 행사 회차마다 가장 가까운 대조 방송의 시작 시각을 찾았습니다.
7·14·28일은 경계 시각을 포함한 누적 범위이며 한 행사 회차는 열마다 한 번 셉니다. 이전·이후 열은
사후 분석 범위입니다. 예측에 과거 이익을 넣으려면 해당 이익의 환불 추적이 결정 시점에 끝났는지도 확인해야 합니다.</p>
<h3>주문이 많은 방송에서 카드할인이 더 자주 관측되나요?</h3>
{table(["방송 총주문(건)", "등록 행사 없는 방송(회)", "청구할인 양수(회)", "양수 비율"],
       volume_rows, "40·60분 등록 행사 없는 방송의 주문 규모별 카드할인 실현")}
<p>이 표의 분모는 추적 기간을 제한하기 전 등록 행사가 없는 40·60분 방송입니다. 한 건이라도 할인이 적용되면 회차의
실현 표지가 켜지므로, 주문 기회가 많을 때 그 가능성도 커집니다. 실현 금액은 사후 방송 분류에 쓰고
제공 조건의 효과를 평가할 때는 편성 전 카드사·요율·대상 약정을 확보해야 합니다.</p></section>"""
