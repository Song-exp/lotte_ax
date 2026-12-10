"""Calendar covariates available before a Korean home-shopping sale (2023–26)."""

from datetime import date, timedelta
from math import tau

import polars as pl


# Seollal and Chuseok central dates. Substitute/public holidays are a separate calendar.
ALMANACS = {
    2023: "https://www.kasi.re.kr/publication/post/newsMaterial/29168",
    2024: "https://m.korea.kr/news/policyNewsView.do?newsId=148916689",
    2025: "https://www.kasa.go.kr/prog/bbsArticle/BBSMSTR_000000000010/view.do?bbsId=BBSMSTR_000000000010&nttId=B000000000633Wg5pO7",
    2026: "https://www.kasa.go.kr/prog/plcyBrf/brief/kor/sub01_01_04/view.do?plcyBrfNo=202",
}
FESTIVALS = {
    2023: (date(2023, 1, 22), date(2023, 9, 29)),
    2024: (date(2024, 2, 10), date(2024, 9, 17)),
    2025: (date(2025, 1, 29), date(2025, 10, 6)),
    2026: (date(2026, 2, 17), date(2026, 9, 25)),
}
CATEGORIES = ("BE", "EL", "FA", "FO", "HE", "HO", "KI")
SEASON_NUMERIC = [f"season_{axis}_{group}" for group in CATEGORIES for axis in ("sin", "cos")]
HOLIDAY_NUMERIC = [f"festival_{window}_{group}" for group in CATEGORIES for window in ("before", "after")]
CALENDAR_NUMERIC = SEASON_NUMERIC + HOLIDAY_NUMERIC


def festival_days():
    """Central day, relative day and model window for each of the two festivals per year."""
    return pl.DataFrame([
        {"festival_date": anchor + timedelta(days=offset), "festival_name": label,
         "festival_anchor": anchor, "festival_offset": offset,
         "festival_window": "before" if offset < 0 else "after"}
        for anchors in FESTIVALS.values()
        for label, anchor in zip(("seollal", "chuseok"), anchors, strict=True)
        for offset in range(-14, 8)
    ])


def add_calendar(frame, datecolumn):
    """Add 28 category-specific numeric Xs and diagnostic columns; preserve row order and count."""
    day = pl.col(datecolumn).cast(pl.Date)
    valid = (day.dt.year().is_in(list(FESTIVALS)) & pl.col("MGROUP").is_in(CATEGORIES)).fill_null(False)
    if not frame.select(valid.all()).item():
        raise ValueError("Retail calendar requires a dated 2023–2026 row and one of the seven MGROUP codes")
    dated = frame.with_columns(day.alias("festival_date")).join(
        festival_days(), on="festival_date", how="left", validate="m:1", maintain_order="left"
    ).with_columns(pl.col("festival_window").fill_null("ordinary"))
    days_in_year = pl.when(day.dt.is_leap_year()).then(366).otherwise(365)
    phase = (day.dt.ordinal_day() - 1) * tau / days_in_year
    features = []
    for group in CATEGORIES:
        member = pl.col("MGROUP") == group
        for axis, value in (("sin", phase.sin()), ("cos", phase.cos())):
            features.append((member.cast(pl.Float64) * value).alias(f"season_{axis}_{group}"))
        for window in ("before", "after"):
            features.append((member & (pl.col("festival_window") == window)).cast(pl.UInt8)
                            .alias(f"festival_{window}_{group}"))
    return dated.with_columns(features).drop("festival_date")


def calendar_support(frame, datecolumn, units=None):
    """Count sales units of observation, dates and independent festivals in each support cell.

    Pass one mature forecast split at a time. Counts and optional outcome medians describe
    overlap; dates and windows are fixed before inspecting sales.
    """
    dated = frame if "festival_window" in frame.columns else add_calendar(frame, datecolumn)
    day = pl.col(datecolumn).cast(pl.Date)
    measures = [pl.len().alias("rows"), day.n_unique().alias("days"),
                pl.col("festival_anchor").drop_nulls().n_unique().alias("festivals")]
    if units is not None:
        measures.append(pl.col(units).median().alias("median_units"))
    summary = (dated.group_by("CHANNEL", "festival_window").agg(measures)
               .sort("CHANNEL", "festival_window"))
    by_group = (dated.group_by("CHANNEL", "MGROUP", "festival_window").agg(measures)
                .sort("CHANNEL", "MGROUP", "festival_window"))
    season = (dated.with_columns(quarter=day.dt.quarter()).group_by("CHANNEL", "MGROUP", "quarter")
              .agg(pl.len().alias("rows"), day.dt.year().n_unique().alias("years"))
              .sort("CHANNEL", "MGROUP", "quarter"))
    return {"windows": summary.to_dicts(), "by_category": by_group.to_dicts(),
            "quarters": season.to_dicts()}
