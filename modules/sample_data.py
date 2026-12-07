"""Sample data generator.

Creates a realistic demo dataset (5 products, daily sales from 2025-01-01
to 2026-10-31, about 3,300 rows) so the dashboard, charts and predictions
work immediately after the first run.

Run:  python -m modules.sample_data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PRODUCTS = [
    # id, name, category, unit price, base daily qty, yearly growth, seasonal amplitude
    ("P001", "Basmati Rice 5kg", "Grocery", 12.50, 18, 0.10, 0.05),
    ("P002", "Cooking Oil 1L", "Grocery", 4.20, 30, 0.05, 0.03),
    ("P003", "Notebook A4", "Stationery", 1.80, 25, 0.15, 0.25),
    ("P004", "Bottled Water 1.5L", "Beverages", 0.90, 60, 0.08, 0.35),
    ("P005", "Laundry Detergent 1kg", "Household", 6.50, 14, -0.04, 0.04),
]
WEEKDAY_FACTOR = np.array([0.90, 0.92, 0.95, 1.00, 1.10, 1.25, 1.15])  # Mon..Sun


def build_sample(seed: int = 42) -> pd.DataFrame:
    """Deterministic demo data: trend + yearly season + weekday pattern,
    with Poisson noise so it looks like real shop data."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", "2026-10-31", freq="D")
    rows = []
    for pid, name, category, price, base, growth, season in PRODUCTS:
        years = (dates - dates[0]).days.to_numpy() / 365.0
        trend = 1 + growth * years
        yearly = 1 + season * np.sin(2 * np.pi * (dates.day_of_year.to_numpy() - 100) / 365.25)
        expected = base * trend * yearly * WEEKDAY_FACTOR[dates.day_of_week.to_numpy()]
        qty = rng.poisson(expected)
        for d, q in zip(dates, qty):
            if q > 0:
                rows.append((d.strftime("%Y-%m-%d"), pid, name, category, int(q), round(float(q) * price, 2)))
    return pd.DataFrame(rows, columns=["date", "product_id", "product_name", "category", "quantity", "amount"])


def sample_csv_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"


def write_sample_csv() -> Path:
    path = sample_csv_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    df = build_sample()
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    path = write_sample_csv()
    print(f"Wrote {len(build_sample())} rows to {path}")
