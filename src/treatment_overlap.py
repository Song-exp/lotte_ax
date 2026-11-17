"""1단계 점검: 처치 커버리지 · 할인×증정 동시 적용 표본 · 실효할인율 분포."""
import polars as pl
from promo_types import load_promos

p = load_promos()
pos_items = pl.read_parquet("data/processed/pos_items.parquet")["상품코드"]

# 품목×일 처치 패널 (행사는 점포 구분이 없음 → 전 점포 공통 처치로 간주)
daily = (p.with_columns(date=pl.date_ranges("start", "end")).explode("date")
          .group_by("item", "date")
          .agg(disc=(pl.col("group") == "discount").any(),
               gift=(pl.col("group") == "gift").any(),
               pay=pl.col("pay_cond").any(),
               other=(pl.col("group") == "other").any(),
               n_promos=pl.len()))
daily.write_parquet("data/processed/item_day_treatment.parquet")

print("== POS 품목 중 2025 행사 경험 비율")
promo_items = p["item"].unique()
print(f"POS 품목 {pos_items.len():,} / 행사 품목(POS 내) {pos_items.is_in(promo_items.implode()).sum():,} / 행사만 있고 POS 없음 {(~promo_items.is_in(pos_items.implode())).sum():,}")

print("\n== 품목×일 처치 조합 (POS 품목 한정)")
d = daily.filter(pl.col("item").is_in(pos_items.implode()))
print(d.group_by("disc", "gift").agg(item_days=pl.len(), items=pl.col("item").n_unique()).sort("item_days", descending=True))
print("결제수단 조건부 할인 item-days:", d.filter("pay").height, " items:", d.filter("pay")["item"].n_unique())

print("\n== 처치군별 실효할인율 분포")
print(p.group_by("group", "sub", "eff_src").agg(n=pl.len(), q10=pl.col("eff_disc").quantile(.1), med=pl.col("eff_disc").median(),
      q90=pl.col("eff_disc").quantile(.9), null=pl.col("eff_disc").is_null().sum()).sort("group", "n", descending=[False, True]))
print("결제조건부 할인 eff_disc:", p.filter("pay_cond", pl.col("group") == "discount")["eff_disc"].describe())

print("\n== 품목별 2025 행사 경험 (staggered 설계 가능성)")
first = d.group_by("item").agg(first=pl.col("date").min(), days=pl.len())
never = pos_items.filter(~pos_items.is_in(d["item"].implode())).len()
print(f"never-treated 품목: {never:,}")
print(first.with_columns(m=pl.col("first").dt.month()).group_by("m").len().sort("m"))
print("품목당 연간 행사일수:", first["days"].describe())
