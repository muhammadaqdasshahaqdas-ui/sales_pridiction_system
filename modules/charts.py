"""Plotly charts. Every chart is built from real application data -
no hardcoded values. All charts are interactive (hover, zoom, pan)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from modules.prediction import PredictionResult

INDIGO = "#2563EB"
VIOLET = "#7C3AED"
CYAN = "#06B6D4"
EMERALD = "#16A34A"
AMBER = "#D97706"
RED = "#DC2626"
GRID = "#E8EEF7"


def _base(title: str, height: int) -> dict:
    return dict(
        title=title, height=height,
        margin=dict(l=10, r=10, t=44, b=10),
        paper_bgcolor="white", plot_bgcolor="white",
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor=GRID),
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.16),
    )


def actual_vs_predicted_chart(result: PredictionResult) -> go.Figure:
    """Test period only: what really sold vs what the model predicted."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result.test.index, y=result.test["actual"],
        mode="lines+markers", name="Actual",
        line=dict(color=EMERALD, width=2.5), marker=dict(size=6),
        hovertemplate="%{x|%b %Y}<br>Actual: %{y:,.1f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=result.test.index, y=result.test["predicted"],
        mode="lines+markers", name="Predicted",
        line=dict(color=AMBER, width=2.5, dash="dash"), marker=dict(size=6),
        hovertemplate="%{x|%b %Y}<br>Predicted: %{y:,.1f}<extra></extra>",
    ))
    fig.update_layout(**_base("Actual vs predicted (test period)", 360))
    return fig


def forecast_chart(result: PredictionResult) -> go.Figure:
    """Full story: training history, test actual/predicted, forecast line
    and a shaded +/- RMSE band around the forecast."""
    series = result.series
    train = series.iloc[: result.n_train]
    test = series.iloc[result.n_train:]
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=train.index, y=train.values, mode="lines", name="Actual (training)",
        line=dict(color=INDIGO, width=2.5),
        hovertemplate="%{x|%b %Y}<br>%{y:,.1f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=test.index, y=test.values, mode="lines+markers", name="Actual (test)",
        line=dict(color=EMERALD, width=2.5), marker=dict(size=6),
        hovertemplate="%{x|%b %Y}<br>%{y:,.1f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=result.test.index, y=result.test["predicted"], mode="lines",
        name="Predicted (test)",
        line=dict(color=AMBER, width=2, dash="dash"),
        hovertemplate="%{x|%b %Y}<br>%{y:,.1f}<extra></extra>",
    ))
    fx = result.forecast.index
    fy = result.forecast["predicted"]
    fig.add_trace(go.Scatter(
        x=list(fx) + list(fx[::-1]),
        y=list(fy + result.rmse) + list((fy - result.rmse).clip(lower=0)[::-1]),
        fill="toself", fillcolor="rgba(220,38,38,0.12)", line=dict(width=0),
        name="± RMSE band", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=[series.index[-1], *fx], y=[series.iloc[-1], *fy],
        mode="lines+markers", name="Forecast",
        line=dict(color=RED, width=2.5, dash="dash"), marker=dict(size=7),
        hovertemplate="%{x|%b %Y}<br>%{y:,.1f}<extra></extra>",
    ))
    fig.update_layout(**_base(
        f"{result.product_name or result.product_id} — {result.target_label} "
        f"({result.granularity.lower()})", 430))
    return fig


def top_products_chart(stats: pd.DataFrame, value_col: str = "revenue",
                       title: str = "Top selling products") -> go.Figure:
    """Horizontal bar chart from the product statistics table."""
    top = stats.sort_values(value_col, ascending=True).tail(6)
    colors = [CYAN, "#60A5FA", "#818CF8", "#A78BFA", VIOLET, INDIGO]
    fig = go.Figure(go.Bar(
        x=top[value_col].values, y=top["product_name"].values, orientation="h",
        marker=dict(color=colors[-len(top):]),
        hovertemplate="%{y}<br>%{x:,.2f}<extra></extra>",
    ))
    fig.update_layout(**_base(title, 320))
    fig.update_layout(xaxis=dict(gridcolor=GRID), yaxis=dict(showgrid=False))
    return fig


def monthly_trend_chart(sales: pd.DataFrame, value_col: str = "amount",
                        title: str = "Monthly trend") -> go.Figure:
    """Area chart of one value (quantity or amount) summed per month."""
    monthly = sales.set_index("sale_date")[value_col].resample("MS").sum()
    fig = go.Figure(go.Scatter(
        x=monthly.index, y=monthly.values, mode="lines",
        fill="tozeroy", line=dict(color=INDIGO, width=2.5),
        fillcolor="rgba(37,99,235,0.15)",
        hovertemplate="%{x|%b %Y}<br>%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(**_base(title, 340))
    return fig


def product_revenue_share_chart(stats: pd.DataFrame) -> go.Figure:
    """Donut chart: each product's share of total revenue."""
    fig = go.Figure(go.Pie(
        labels=stats["product_name"], values=stats["revenue"],
        hole=0.45,
        marker=dict(colors=[INDIGO, VIOLET, CYAN, EMERALD, AMBER, "#EC4899"]),
        hovertemplate="%{label}<br>%{value:,.0f} (%{percent})<extra></extra>",
    ))
    fig.update_layout(**_base("Revenue share by product", 340))
    fig.update_layout(legend=dict(orientation="h", y=-0.08))
    return fig
