"""Render a self-contained monthly broadcast order chart for the EDA report."""

import base64
from io import BytesIO

import polars as pl
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def render_trend(panel: pl.DataFrame) -> str:
    """Return an HTML figure for the full LIVE and ONETV broadcast panel."""
    monthly = (
        panel.group_by(pl.col("BD_DATE").dt.truncate("1mo").alias("month"), "CHANNEL")
        .agg(pl.col("ORDER_COUNT", "orders_net").cast(pl.Int64).sum())
        .sort("month", "CHANNEL")
    )
    if set(monthly["CHANNEL"]) != {"LIVE", "ONETV"}:
        raise ValueError("Expected both full broadcast channels, LIVE and ONETV")
    months = monthly["month"].unique().sort().to_list()
    calendar = pl.DataFrame({"month": months})
    tick_positions = list(range(0, len(months), max(1, len(months) // 5)))
    if tick_positions[-1] != len(months) - 1:
        if len(months) - 1 - tick_positions[-1] < 3:
            tick_positions[-1] = len(months) - 1
        else:
            tick_positions.append(len(months) - 1)

    installed = {font.name for font in font_manager.fontManager.ttflist}
    font = next((v for v in ("Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic")
                 if v in installed), None)
    labels = ("총주문", "순주문", "월 주문수 (천 건)") if font else ("Gross", "Net", "Monthly orders (thousands)")
    peaks = []
    with rc_context({"font.family": font or "DejaVu Sans", "axes.unicode_minus": False}):
        fig = Figure(figsize=(8, 3.6), dpi=165, facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        fig.subplots_adjust(left=.09, right=.98, top=.78, bottom=.16)
        for channel, color in (("LIVE", "#08796e"), ("ONETV", "#28455f")):
            observed = monthly.filter(pl.col("CHANNEL") == channel)
            series = calendar.join(observed, on="month", how="left")
            for column, style, label in (("ORDER_COUNT", "-", labels[0]), ("orders_net", "--", labels[1])):
                ax.plot(range(len(months)), series[column].cast(pl.Float64).to_numpy() / 1000,
                        color=color, linestyle=style, linewidth=2, label=f"{channel} {label}")
            peak = observed.sort(["ORDER_COUNT", "month"], descending=[True, False]).row(0, named=True)
            peaks.append(f"{channel} {peak['month']:%Y년 %m월} {peak['ORDER_COUNT']:,}건")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_ylim(bottom=0)
        ax.set_xlim(-.35, len(months) - .65)
        ax.set_xticks(tick_positions, [months[i].strftime("%y.%m") for i in tick_positions])
        ax.set_ylabel(labels[2], size=11)
        ax.grid(axis="y", color="#e0e7eb", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#c4cfd5")
        ax.tick_params(axis="both", length=0, colors="#314552", labelsize=11, pad=7)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncol=4, fontsize=10.5,
                  frameon=False, columnspacing=1.4, handlelength=2.2, borderaxespad=0)
        png = BytesIO()
        fig.savefig(png, format="png")
    encoded = base64.b64encode(png.getvalue()).decode("ascii")
    caption = (
        f"{months[0]:%Y년 %m월}~{months[-1]:%Y년 %m월} 방송 중 직접 귀속된 총주문은 "
        f"{monthly['ORDER_COUNT'].sum():,}건, 취소·반품 차감 순주문은 {monthly['orders_net'].sum():,}건이다. "
        f"채널별 월 총주문 최댓값은 {', '.join(peaks)}이다."
    )
    return (
        '<figure class="monthly-order-trend" data-anno-anchor="panel" data-anno-child="8" style="margin:1.2rem 0;max-width:56rem">'
        '<figcaption><strong>방송 채널별 월간 총주문과 순주문</strong></figcaption>'
        f'<img src="data:image/png;base64,{encoded}" width="1320" height="594" '
        'style="display:block;width:100%;height:auto" '
        f'alt="월별 방송 주문 추이. 실선은 총주문, 점선은 순주문. {caption}">'
        f'<p>{caption}</p></figure>'
    )
