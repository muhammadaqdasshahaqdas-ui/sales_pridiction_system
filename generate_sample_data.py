"""Creates the sample datasets in data/ (run: python generate_sample_data.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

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
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", "2026-10-31", freq="D")
    rows = []
    for pid, name, category, price, base, growth, season in PRODUCTS:
        years = (dates - dates[0]).days.to_numpy() / 365.0
        trend = 1 + growth * years
        yearly = 1 + season * np.sin(2 * np.pi * (dates.dayofyear.to_numpy() - 100) / 365.25)
        expected = base * trend * yearly * WEEKDAY_FACTOR[dates.dayofweek.to_numpy()]
        qty = rng.poisson(expected)
        for d, q in zip(dates, qty):
            if q > 0:
                rows.append((d.strftime("%Y-%m-%d"), pid, name, category, int(q), round(float(q) * price, 2)))
    return pd.DataFrame(rows, columns=["date", "product_id", "product_name", "category", "quantity", "amount"])


def build_dirty_sample() -> pd.DataFrame:
    """Small file with typical mistakes, to demonstrate validation and cleaning."""
    rows = [
        ("2026-01-05", "P101", "Green Tea", "Beverages", "10", "25.00"),
        ("2026-01-06", "P101", "Green Tea", "Beverages", "12", "30.00"),
        ("2026-01-06", "P101", "Green Tea", "Beverages", "12", "30.00"),   # duplicate
        ("2026-01-07", "P101", "Green Tea", "Beverages", "", "20.00"),     # missing quantity
        ("not a date", "P101", "Green Tea", "Beverages", "5", "12.50"),    # bad date
        ("2026-01-08", "P101", "Green Tea", "Beverages", "-3", "7.50"),    # negative quantity
        ("2026-01-09", "P101", "Green Tea", "Beverages", "2.5", "6.25"),   # fractional quantity
        ("2026-01-10", "P101", "Green Tea", "Beverages", "4", "-10"),      # negative amount
        ("2026-01-11", "P/102", "Coffee", "Beverages", "4", "16.00"),      # invalid product id
        ("2026-01-12", "p101", "Green Tea", "Beverages", "8", "1,200.50"), # lower-case id, thousands comma
        ("2026-01-13", "P102", "Coffee", "Beverages", "6", "24.00"),
    ]
    return pd.DataFrame(rows, columns=["date", "product_id", "product_name", "category", "quantity", "amount"])


if __name__ == "__main__":
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    sample = build_sample()
    sample.to_csv(config.SAMPLE_CSV, index=False)
    build_dirty_sample().to_csv(config.DIRTY_SAMPLE_CSV, index=False)
    print(f"Wrote {len(sample)} rows to {config.SAMPLE_CSV}")
    print(f"Wrote dirty demo file to {config.DIRTY_SAMPLE_CSV}")
