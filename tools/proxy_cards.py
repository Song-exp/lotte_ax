"""Turn notebook-07 result tables into dashboard cards (one per experiment ID in config/homeshop_proxy_map.json)."""

import json
from pathlib import Path

import polars as pl

from src.profit import SHARES, share_label

ARM = {"gift_1p1": "1+1", "gift_2p1": "2+1", "disc_uncond": "단품할인", "disc_cond": "조건부할인", "pay": "결제할인 추가",
       "gift_combo": "콤보증정", "gift_nm": "기타 N+M", "subscription": "구독행사"}
ORDER = list(ARM)


def _n(v, digits=0):
    return "—" if v is None else f"{v:+,.{digits}f}" if digits >= 0 else f"{v:,.0f}"


def _won(v):
    return "—" if v is None else f"{v / 10_000:+,.1f}만 원"


def _ci(r, fmt=_n):
    return "—" if r.get("low") is None else f"{fmt(r['low'])} ~ {fmt(r['high'])}"


def _status(r):
    if not r.get("supported", True):
        return "표본 부족"
    if r.get("low") is not None and r["low"] <= 0 <= r["high"]:
        return "구간에 0 포함"
    return "근거 충분" if r.get("joint_pretrend_p") is None or r["joint_pretrend_p"] >= .05 else "사전추세 보류"


def _sort(frame):
    return frame.with_columns(o=pl.col("arm").replace_strict({a: i for i, a in enumerate(ORDER)}, default=99)).sort("o", "context")


FEW = "소수 상품에 민감"


def _effect_rows(frame, value=_n, sensitive=()):
    """`sensitive`: benefits whose overall lift one item moves by more than a fifth; marked on their overall row."""
    def status(r):
        return _status(r) + (f" · {FEW}" if r["arm"] in sensitive and r["axis"] == "전체" else "")
    return [[ARM.get(r["arm"], r["arm"]), r["context"] if r["context"] != "전체" else r["axis"], f"{r['events']:,}",
             value(r["effect"]), _ci(r, value), f"{r['lift_pct']:+.1f}%" if r["lift_pct"] is not None else "—", status(r)]
            for r in _sort(frame).iter_rows(named=True)]


EFFECT_HEAD = ["혜택", "조건", "행사", "행사당 증분", "95% 구간", "증가율", "판정"]


def build(root):
    root = Path(root)
    d = root / "data/processed/proxy_experiments"
    spec = {e["id"]: e for e in json.loads((root / "config/homeshop_proxy_map.json").read_text(encoding="utf-8"))["experiments"]}
    e = pl.read_parquet(d / "effects.parquet")
    units = e.filter(pl.col("outcome") == "units")
    t = {n: pl.read_parquet(d / f"{n}.parquet") for n in
         ["profit", "per_receipt", "online_share", "horizon", "interval", "pace", "decomposition", "new_items", "new_item_launch"]}
    cards = {}

    def card(key, headline, head, rows, note=""):
        cards[key] = {**spec[key], "headline": headline, "head": head, "rows": rows, "note": note}

    p1 = {r["model"]: r for r in t["new_items"].iter_rows(named=True)}
    launch = {r["promo_at_launch"]: r for r in t["new_item_launch"].iter_rows(named=True)}
    card("P1", f"9~10월 신상품 {p1['A7 피처 모형']['test_items']}개의 첫 28일 판매 오차율은 최선 {min(r['wape_pct'] for r in p1.values()):.0f}%로 높다. 첫 방송은 단일 예측보다 범위로 제시해야 한다.",
         ["예측 방법", "WAPE", "오차 중앙값(개)"],
         [[m, f"{r['wape_pct']:.1f}%", f"{r['median_abs_error']:,.0f}"] for m, r in p1.items()],
         f"출시 ±7일 출시행사 상품 {launch[True]['items']}개의 첫 28일 판매 중앙값은 {launch[True]['median_first28']:,.0f}개, 없는 상품은 {launch[False]['median_first28']:,.0f}개(기술 비교).")
    h = t["horizon"].filter(pl.col("outcome") == "units")
    hv = {(r["model"], r["horizon"]): r["wape_pct"] for r in h.iter_rows(named=True)}
    card("P2", f"무행사 28일 판매 오차율은 개시 직전 {hv[('직전 28일', 0)]:.1f}%에서 21일 전 {hv[('직전 28일', 21)]:.1f}%로 커진다. 직전 28일 판매가 예측모형보다 계속 낮은 오차를 보였다.",
         ["예측 시점", "직전 28일 WAPE", "예측모형 WAPE", "평가 창"],
         [[f"{k}일 전", f"{hv[('직전 28일', k)]:.1f}%", f"{hv[('무행사 예측모형', k)]:.1f}%",
           f"{h.filter(pl.col('horizon') == k)['windows'][0]:,}"] for k in (0, 7, 14, 21)], "순판매수량 기준. 10~11월 무행사 창.")
    iv = {r["metric"]: r["value"] for r in t["interval"].iter_rows(named=True)}
    card("P3", f"P80으로 준비하면 부족 행사는 {iv['P80 준비 시 부족 발생 행사(%)']:.0f}%로 줄지만 과잉 물량이 실제 판매의 {iv['P80 준비 시 과잉(실제 대비 %)']:.0f}%다. P10–P90 구간 포함률은 {iv['P10–P90 포함률(%)']:.0f}%.",
         ["준비 기준", "과잉(실제 대비)", "부족(실제 대비)", "부족 발생 행사"],
         [[f"P{p}", f"{iv[f'P{p} 준비 시 과잉(실제 대비 %)']:.1f}%", f"{iv[f'P{p} 준비 시 부족(실제 대비 %)']:.1f}%",
           f"{iv[f'P{p} 준비 시 부족 발생 행사(%)']:.1f}%"] for p in (50, 80, 90)], "10~11월 행사 320건, 순판매수량.")
    pc = list(t["pace"].iter_rows(named=True))
    card("P4", f"개시 후 3일 판매로 다시 예측하면 28일 판매 오차율이 {pc[0]['wape_pct']:.1f}%에서 {pc[2]['wape_pct']:.1f}%로 줄어든다.",
         ["예측 근거", "WAPE"], [[r["model"], f"{r['wape_pct']:.1f}%"] for r in pc], "10~11월 행사 320건.")
    recorded = units.filter(pl.col("experiment") == "E1–E3")          # POS quantity: E9 splits it by receipts
    # Overall effects by benefit are shown in paid units (free units of pre-settled gifts taken out; 07 section 2).
    paid = pl.read_parquet(d / "paid_units.parquet").select("arm", p_effect="effect", p_low="low", p_high="high", p_lift="lift_pct")
    base = (recorded.join(paid, on="arm", how="left")
            .with_columns(effect=pl.coalesce("p_effect", "effect"), low=pl.coalesce("p_low", "low"),
                          high=pl.coalesce("p_high", "high"), lift_pct=pl.coalesce("p_lift", "lift_pct"))
            .drop("p_effect", "p_low", "p_high", "p_lift"))
    lift_of = {r["arm"]: r for r in base.iter_rows(named=True)}
    few = {r["arm"]: r for r in pl.read_parquet(d / "influence.parquet").filter("sensitive").iter_rows(named=True)}
    def few_text(arm):
        return f" 상위 5개 상품이 증분의 {few[arm]['top5_share_pct']:.0f}%를 만들어 {FEW}하다." if arm in few else ""
    card("E1", f"콤보증정(다른 상품 증정)의 구매 상품은 수량이 {lift_of['gift_combo']['lift_pct']:+.0f}% 늘었다({_status(lift_of['gift_combo'])}).{few_text('gift_combo')} "
               f"같은 상품을 더 주는 2+1({lift_of['gift_2p1']['lift_pct']:+.0f}%)·1+1({lift_of['gift_1p1']['lift_pct']:+.0f}%)보다 작다. 증정품으로 나간 상품은 처치에서 뺐다.",
         EFFECT_HEAD, _effect_rows(base.filter(pl.col("arm").is_in(["gift_combo", "gift_1p1", "gift_2p1"])), sensitive=few), "돈 낸 수량(증정분 제외), 첫 28일 행사당 평균.")
    card("E2", f"기타 N+M은 행사 {lift_of['gift_nm']['events']}건이고 대부분 3+1이다. 구간이 넓지만 수량 증가가 확인된다.{few_text('gift_nm')}",
         EFFECT_HEAD, _effect_rows(base.filter(pl.col("arm").is_in(["gift_nm", "gift_2p1", "gift_1p1"])), sensitive=few), "돈 낸 수량(증정분 제외).")
    card("E3", "구독행사는 판매 변화가 작다. 조건부할인의 구간 할인은 전부 아이스크림이라, 번들 할인과의 차이를 조건 유형의 효과로 읽을 수 없다.",
         EFFECT_HEAD, _effect_rows(pl.concat([base.filter(pl.col("arm") == "subscription"),
                                              units.filter(pl.col("experiment") == "E3", pl.col("supported"))])), "순판매수량.")
    pr_all = t["profit"].filter(pl.col("axis") == "전체")
    by_share = {(r["arm"], r["share_basis"]): r for r in pr_all.iter_rows(named=True)}
    pr = pr_all.filter(pl.col("share_basis") == share_label(None)).sort("gross_profit_effect", descending=True)
    card("E4", "평소 원가 기준의 증분 매출총이익이다. 협력사 분담률은 사전정산 행사에서 잰 유형별 값을 쓴다. 분담률에 따라 금액과 순위가 달라진다(표의 구간은 유형별 분담률 기준).",
         ["혜택", "행사", "증분 순매출", "유형별 분담률", *[f"증분 매출총이익(분담 {share_label(s)})" for s in SHARES], "95% 구간", "평소 원가 중앙값"],
         [[ARM[r["arm"]], f"{r['events']:,}", _won(r["revenue_effect"]), f"{r['supplier_share']:.0%}",
           *[_won(by_share[(r["arm"], share_label(s))]["gross_profit_effect"]) for s in SHARES], _ci(r, _won),
           f"{r['median_cost']:,.0f}원"] for r in pr.iter_rows(named=True)],
         "증분 매출총이익 = 증분 순매출 − 증분 수량 × 평소 원가 + 협력사 분담률 × 혜택액. 평소 원가는 기록된 최고 원가이고, 사전정산 등록만 있는 상품은 기록된 원가가 이미 인하된 값이라 정상가 × 같은 중분류의 원가율로 채운다. "
         "혜택액은 수량 × 정상가 − 순매출이다. 유형별 분담률은 사전정산 행사의 원가 인하액 ÷ 혜택액이고, 사전정산 행사가 적은 혜택은 50%로 둔다. "
         "사후정산 행사는 혜택이 POS 수량·매출에 없어 혜택액이 0에 가깝게 계산되고 분담률이 작용하지 않는다(보전액은 자료에 없다).")
    card("E5", "정산방식별 수량 증가율의 차이는 기록 방식의 차이다. 사전정산 증정 행사는 증정분이 수량에 들어가고 사후정산은 들어가지 않는다. 순매출 증가율로 비교해야 한다.",
         EFFECT_HEAD, _effect_rows(units.filter(pl.col("experiment") == "E5", pl.col("supported"))),
         "기술 분석. 순판매수량(POS 매출수량). 정산방식은 행사 설계와 함께 정해져 원인으로 해석하지 않는다.")
    on = t["online_share"]
    card("E6", "온라인 연결 판매는 전체의 0.2%다. 1+1·2+1 행사 중 온라인 비중이 0.2~0.3%p 늘었다(기술).",
         ["혜택", "행사", "실험군 비중 전→중", "대조군 비중 전→중", "이중차분(%p)"],
         [[ARM[r["arm"]], f"{r['events']:,}", f"{r['treated_pre_pct']:.2f}% → {r['treated_during_pct']:.2f}%",
           f"{r['control_pre_pct']:.2f}% → {r['control_during_pct']:.2f}%", f"{r['did_pp']:+.2f}"] for r in _sort(on.with_columns(context=pl.lit(""))).iter_rows(named=True)],
         "B3 점포 8,418개 중 POS와 겹치는 점포는 316개다.")
    card("E7", "결제할인 추가를 제외한 모든 유형에서 주중 증가율이 주말보다 높았다.",
         EFFECT_HEAD, _effect_rows(units.filter(pl.col("experiment") == "E7").with_columns(context=pl.col("axis"))), "순판매수량.")
    e8 = (units.filter(pl.col("experiment") == "E8", pl.col("supported"), pl.col("arm") == "gift_2p1")
          .with_columns(slot=pl.col("axis").str.replace("중분류 × ", "")).pivot(on="slot", index="context", values="lift_pct").drop_nulls())
    slots = ["06–10시", "11–15시", "16–21시", "22–05시"]
    e8 = e8.with_columns(spread=pl.max_horizontal(slots) - pl.min_horizontal(slots)).sort("spread", descending=True).head(8)
    card("E8", "2+1 효과는 같은 중분류 안에서도 시간대별 증가율이 다르다. 차이가 큰 중분류 8개(탐색).",
         ["중분류 (2+1)", *slots], [[r["context"], *[f"{r[s]:+.0f}%" for s in slots]] for r in e8.iter_rows(named=True)],
         "시간대별 순판매수량 증가율. 하위 셀이 많아 다중비교 위험이 있다.")
    e9 = {r["arm"]: r for r in units.filter(pl.col("experiment") == "E9").iter_rows(named=True)}
    tot = {r["arm"]: r for r in recorded.iter_rows(named=True)}
    card("E9", f"2+1은 판매수량이 {tot['gift_2p1']['lift_pct']:.0f}% 늘 때 구매 영수증은 {e9['gift_2p1']['lift_pct']:.0f}% 늘었다. 증분의 절반 이상이 영수증당 수량 증가에서 나온다. 1+1은 영수증 수도 크게 늘었다.",
         ["혜택", "판매수량 증가율(POS 기록)", "구매 영수증 증가율", "영수증 증분(95% 구간)"],
         [[ARM[a], f"{tot[a]['lift_pct']:+.1f}%", f"{e9[a]['lift_pct']:+.1f}%", f"{e9[a]['effect']:+,.0f} ({_ci(e9[a])})"] for a in ORDER if a in e9])
    pr10 = {r["arm"]: r for r in t["per_receipt"].iter_rows(named=True)}
    e10 = {r["arm"]: r for r in units.filter(pl.col("experiment") == "E10").iter_rows(named=True)}
    card("E10", f"행사 상품이 든 영수증의 다른 상품 매출 합이다. 영수증 수와 함께 늘어나는 값이라 증분 교차판매가 아니다. 영수증 1장당으로는 1+1 {pr10['gift_1p1']['change_pct']:+.0f}%, 단품할인 {pr10['disc_uncond']['change_pct']:+.0f}%였다.",
         ["혜택", "동반 매출 증분", "95% 구간", "영수증당 동반 매출 변화"],
         [[ARM[a], _won(e10[a]["effect"]), _ci(e10[a], _won), f"{pr10[a]['change_pct']:+.1f}%"] for a in ORDER if a in e10],
         "영수증당 변화는 실제/반사실 비율의 점추정이다.")
    card("E11", "같은 중분류의 동시 행사 수에 따라 효과가 일정하게 줄지는 않았다(탐색).",
         EFFECT_HEAD, _effect_rows(units.filter(pl.col("experiment") == "E11", pl.col("supported"))), "경쟁 강도: 같은 중분류 동시 행사 SKU 3분위.")
    card("E12", "명절이 포함된 행사의 2+1 증가율은 비명절과 비슷했다.",
         EFFECT_HEAD, _effect_rows(units.filter(pl.col("experiment") == "E12", pl.col("supported"))
                                   .with_columns(context=pl.col("context").replace({"true": "명절 포함", "false": "명절 없음"}))), "순판매수량.")
    dec = {r["outcome"]: r for r in t["decomposition"].iter_rows(named=True)}
    card("R1", f"10~11월 행사 예측 오차(WAPE {dec['units']['total_wape_pct']:.1f}%)는 효과 크기 오차({dec['units']['effect_part_pct']:.1f}%)가 기준수요 오차({dec['units']['baseline_part_pct']:.1f}%)보다 크다.",
         ["지표", "전체 WAPE", "기준수요 오차", "효과 오차", "기준수요 오차가 더 큰 행사"],
         [["순판매수량" if k == "units" else "순매출", f"{r['total_wape_pct']:.1f}%", f"{r['baseline_part_pct']:.1f}%",
           f"{r['effect_part_pct']:.1f}%", f"{r['baseline_larger_share_pct']:.0f}%"] for k, r in dec.items()],
         "두 부분은 서로 상쇄될 수 있어 합이 전체와 같지 않다.")
    card("R2", "같은 SKU의 행사 차수가 늘어도 2+1 효과는 비슷했다. 조건부할인은 세 번째 이상에서 증분이 작았다(탐색).",
         EFFECT_HEAD, _effect_rows(units.filter(pl.col("experiment") == "R2", pl.col("supported"))), "2025년 안의 차수. 1월 이전 행사는 보이지 않는다.")
    card("R3", "같은 중분류의 다른 상품 판매에서 뚜렷한 잠식은 보이지 않았다. 이 합계에는 같은 날 시작한 다른 행사 상품이 들어 있어 참고용이다.",
         EFFECT_HEAD, _effect_rows(units.filter(pl.col("experiment") == "R3")), "같은 중분류 합계에서 행사 상품을 뺀 판매수량.")
    # Multiple-testing verdicts (tools/advanced_checks.py e3_fdr, docs/실험결과_기록.md 13.2)
    fdr_path = root / "data/processed/advanced_checks/e3_fdr.parquet"
    if fdr_path.exists():
        fam = {r["family"].split()[0]: r for r in pl.read_parquet(fdr_path).iter_rows(named=True)}
        other, e8 = fam.get("나머지"), fam.get("E8")
        for key in ("E3", "E7", "E11", "E12", "R2"):
            if key in cards and other:
                hits = [h.split(" ", 1)[1] for h in other["examples"].split("; ") if h.startswith(key + " ")]
                head = (f"다중비교 보정(BH q=0.10): 요일·경쟁·명절·차수·조건 유형 {other['cells']}칸 중 "
                        f"{other['bh_q10_discoveries']}칸만 통과(우연히 기대되는 p<0.05 {other['expected_false_at_p05']}칸). ")
                head += f"이 카드에서 통과한 칸: {', '.join(hits)}. 나머지 차이는 확인 안 됨. " if hits else "이 카드의 차이는 확인 안 됨. "
                cards[key]["note"] = (head + cards[key]["note"]).strip()
                cards[key]["evidence"] = "탐색(일부 차이)" if hits else "탐색(차이 없음)"
        if "E8" in cards and e8:
            cards["E8"]["note"] = (f"다중비교 보정 후에도 차이 있음: {e8['cells']}칸 중 BH(q=0.10) 통과 {e8['bh_q10_discoveries']}칸. "
                                   + cards["E8"]["note"]).strip()
    return [cards[k] for k in spec if k in cards]
