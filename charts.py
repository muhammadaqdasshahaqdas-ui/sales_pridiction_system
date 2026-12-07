"""Matplotlib charts."""
from __future__ import annotations

from matplotlib.figure import Figure

from model import PredictionResult


def make_forecast_chart(result: PredictionResult) -> Figure:
    fig = Figure(figsize=(10, 4.5))
    ax = fig.subplots()

    series = result.series
    train = series.iloc[: result.n_train]
    test = series.iloc[result.n_train:]

    ax.plot(train.index, train.to_numpy(), color="#1f77b4", linewidth=1.5, label="Actual (training)")
    ax.plot(test.index, test.to_numpy(), color="#2ca02c", linewidth=1.5, label="Actual (test)")
    ax.plot(result.test.index, result.test["predicted"].to_numpy(), color="#ff7f0e",
            linestyle="--", linewidth=1.5, label="Predicted (test)")

    fx = [series.index[-1], *result.forecast.index]
    fy = [series.iloc[-1], *result.forecast["predicted"].to_numpy()]
    ax.plot(fx, fy, color="#d62728", linestyle="--", linewidth=1.8,
            marker="o" if len(result.forecast) <= 24 else "", markersize=4, label="Forecast")

    ax.axvspan(test.index[0], test.index[-1], color="gray", alpha=0.08)
    name = result.product_name or result.product_id
    ax.set_title(f"{name} — {result.target_label} ({result.granularity.lower()})")
    ax.set_xlabel("Period start")
    ax.set_ylabel(result.target_label)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
