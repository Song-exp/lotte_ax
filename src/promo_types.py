"""B5 행사 마스터 → 정제된 행사 테이블 (처치 정의).

본선 데이터가 오면 COLS / TYPE_MAP만 바꾼다.
"""
import polars as pl

# 원본 컬럼 → 표준 컬럼
COLS = {"상품코드": "item", "행사개시일": "start", "행사종료일": "end", "행사유형": "type_raw",
        "행사형태": "form", "행사매가": "price", "할인매가": "disc_price", "행사원가": "promo_cost",
        "정산방식": "settle", "행사명": "name"}

# 행사유형 레이블 → (처치군, 세부)  — 처치군: gift(사은품 대응) / discount(카드할인 대응) / other
TYPE_MAP = {
    "번들증정": ("gift", "bundle_gift"),      # N+1
    "콤보증정": ("gift", "combo_gift"),       # A 사면 B 증정
    "단품할인": ("discount", "single"),       # 무조건 가격할인 — 카드할인에 가장 가까움
    "번들할인": ("discount", "bundle"),       # 수량 조건 할인
    "묶음할인(구간)": ("discount", "tiered"),
    "콤보할인": ("discount", "combo"),
    "장바구니할인": ("discount", "basket"),
    "구독행사": ("other", "subscription"),
}

PERIOD = ("2025-01-01", "2025-12-31")  # POS 커버리지

# ponytail: 행사명 키워드 매칭, 본선엔 결제수단 컬럼이 따로 있으면 그걸로 교체
PAY_PATTERN = r"카드|페이|머니|Pay|PAY|포인트|L\.?POINT|엘포인트"
# 결제수단 조건이 괄호로 붙은 증정 행사("빼빼로2+1 (삼성카드)"). 상품명 속 '카드'(원피스카드 1+1 등)는 괄호가 없어 걸리지 않는다.
PAY_GIFT_PATTERN = r"\([^)]*(?:카드|페이|머니)[^)]*\)"


def load_promos(path="data/processed/b5_raw.parquet", *, include_event_code=False) -> pl.DataFrame:
    columns = {**COLS, "행사코드": "event_code"} if include_event_code else COLS
    df = pl.read_parquet(path).rename(columns).select(columns.values())
    label = pl.col("type_raw").str.split(" : ").list.last().str.strip_chars()
    # N+M: 행사형태 우선, 없으면 행사명에서 (묶음할인(구간) 상당수가 실제로는 "2+1")
    nm = pl.coalesce(pl.col("form"), pl.col("name").str.extract(r"(\d+\+\d+)", 1))
    n_plus = nm.str.extract(r"(\d+)\+(\d+)", 1).cast(pl.Float64)
    n_free = nm.str.extract(r"(\d+)\+(\d+)", 2).cast(pl.Float64)
    pct = pl.col("name").str.extract(r"(\d{1,2})\s*%", 1).cast(pl.Float64) / 100
    dp = pl.col("disc_price")
    price_disc = pl.when((dp > 0) & (dp < pl.col("price"))).then(1 - dp / pl.col("price"))
    lo, hi = (pl.lit(d).str.to_date() for d in PERIOD)
    return (
        df.with_columns(
            item=pl.col("item").cast(pl.Utf8).str.zfill(6),
            label=label,
            start=pl.col("start").cast(pl.Date),
            # 9999-12-31 = 진행 중 → 관측 종료일로 절단
            end=pl.col("end").cast(pl.Date).clip(upper_bound=hi),
        )
        .with_columns(
            # 처치군은 코드가 아니라 '메커니즘' 기준: N+M이면 증정, 아니면 TYPE_MAP
            group=pl.when(n_plus.is_not_null() & (label != "구독행사")).then(pl.lit("gift"))
                    .otherwise(label.replace_strict({k: v[0] for k, v in TYPE_MAP.items()})),
            sub=label.replace_strict({k: v[1] for k, v in TYPE_MAP.items()}),
            # 비교 가능한 실효 할인율: N+M = 무료/(총수량) > 가격필드 > 행사명 % ; 못 구하면 null
            eff_disc=pl.when(n_plus.is_not_null()).then(n_free / (n_plus + n_free))
                       .otherwise(pl.coalesce(price_disc, pct)),
            eff_src=pl.when(n_plus.is_not_null()).then(pl.lit("n_plus"))
                      .when(price_disc.is_not_null()).then(pl.lit("price"))
                      .when(pct.is_not_null()).then(pl.lit("name_pct")).otherwise(None),
        )
        .with_columns(
            # 결제수단 조건부 행사 = 본선 '카드할인'의 직접 대응
            pay_cond=pl.col("name").str.contains(PAY_PATTERN) & ~pl.col("name").str.contains("교통카드"),  # 교통카드=상품명
            # 특정 결제수단으로 살 때만 주는 증정: 일반 1+1·2+1과 처치가 다르므로 arm을 주지 않는다
            pay_gift=(pl.col("name").str.contains(PAY_GIFT_PATTERN) & (pl.col("group") == "gift")).fill_null(False),
            nm=nm,
        )
        .with_columns(
            # S1b: 방법론 D6 arm. null = 분석 제외(콤보·구독·3+1 이상·결제 조건부 증정 등)
            arm=pl.when(pl.col("sub").is_in(["combo", "combo_gift", "subscription"])).then(None)
                  .when(pl.col("pay_cond") & (pl.col("group") == "discount")).then(pl.lit("pay"))
                  .when(pl.col("pay_gift")).then(None)
                  .when(pl.col("nm") == "1+1").then(pl.lit("gift_1p1"))
                  .when(pl.col("nm") == "2+1").then(pl.lit("gift_2p1"))
                  .when(pl.col("group") == "gift").then(None)
                  .when(pl.col("sub") == "single").then(pl.lit("disc_uncond"))
                  .when(pl.col("sub").is_in(["bundle", "tiered", "basket"])).then(pl.lit("disc_cond")),
        )
        # 원본에 개시일>종료일(취소/테스트로 추정) 존재 → 제거
        .filter(pl.col("start") <= pl.col("end"), ~pl.col("name").str.contains("테스트"))
        .filter(pl.col("end") >= lo, pl.col("start") <= hi)
        .with_columns(start=pl.col("start").clip(lower_bound=lo))
    )


if __name__ == "__main__":
    p = load_promos()
    assert p["group"].null_count() == 0, "TYPE_MAP에 없는 행사유형"
    assert (p["start"] <= p["end"]).all()
    b = p.filter(pl.col("form") == "1+1")["eff_disc"]
    assert b.len() == 0 or (b == 0.5).all()
    assert (p.filter(pl.col("arm") == "gift_1p1")["eff_disc"] == 0.5).all()
    assert p.filter(pl.col("arm").is_in(["disc_uncond", "disc_cond"]))["group"].eq("discount").all()
    print(p.group_by("group", "sub").len().sort("len", descending=True))
    print(p.group_by("arm").len().sort("len", descending=True))
