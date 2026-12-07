import numpy as np
import pandas as pd
import pytest

import config
from charts import make_forecast_chart
from data_processing import clean_sales_dataframe
from model import GRANULARITIES, ModelError, aggregate_series, run_forecast


def make_sales(start, days, fn):
    dates = pd.date_range(start, periods=days, freq="D")
    q = np.array([fn(i, d) for i, d in enumerate(dates)], dtype=float)
    return pd.DataFrame({"sale_date": dates, "quantity": q, "amount": q * 2.0})


def test_perfect_linear_daily_trend():
    sales = make_sales("2026-01-01", 100, lambda i, d: 10 + 0.5 * i)
    r = run_forecast(sales, "quantity", "Daily", horizon=7, use_weekday=False)
    assert r.r2 == pytest.approx(1.0, abs=1e-9) and r.mse == pytest.approx(0, abs=1e-9)
    assert r.trend_per_period == pytest.approx(0.5)
    assert r.forecast["predicted"].iloc[0] == pytest.approx(10 + 0.5 * 100)
    assert r.forecast.index[0] == pd.Timestamp("2026-04-11")
    assert r.n_train + r.n_test == 100 and len(r.forecast) == 7


def test_weekday_pattern_is_learned():
    sales = make_sales("2026-01-05", 120, lambda i, d: 20 + (15 if d.dayofweek == 5 else 0))  # Saturdays high
    r = run_forecast(sales, "quantity", "Daily", horizon=14, use_weekday=True)
    assert r.used_weekday and r.r2 > 0.99
    sat = r.forecast[r.forecast.index.dayofweek == 5]["predicted"]
    assert (sat > 30).all()


def test_amount_target_and_clipping_to_zero():
    sales = make_sales("2026-01-01", 60, lambda i, d: max(0, 60 - 2 * i) + 1)
    r = run_forecast(sales, "amount", "Daily", horizon=30, use_weekday=False)
    assert (r.forecast["predicted"] >= 0).all() and (r.test["predicted"] >= 0).all()


def test_weekly_and_monthly_drop_partial_periods():
    sales = make_sales("2026-01-01", 400, lambda i, d: 5 + i / 10)  # starts Thursday
    s, notes = aggregate_series(sales, "quantity", "Weekly")
    assert s.index[0].dayofweek == 0 and s.index[0] == pd.Timestamp("2026-01-05")
    assert len(notes) == 2
    m, _ = aggregate_series(sales, "quantity", "Monthly")
    assert m.index[0] == pd.Timestamp("2026-01-01")  # starts on the 1st -> January is complete
    assert m.index[-1] == pd.Timestamp("2027-01-01")  # data ends 2027-02-04 -> February is dropped
    r = run_forecast(sales, "quantity", "Weekly", horizon=4)
    assert r.forecast.index[0].dayofweek == 0 and len(r.forecast) == 4
    r = run_forecast(sales, "quantity", "Monthly", horizon=3)
    assert all(d.day == 1 for d in r.forecast.index) and r.forecast.index[0] == pd.Timestamp("2027-02-01")


def test_gaps_count_as_zero_sales():
    sales = make_sales("2026-01-01", 60, lambda i, d: 10)
    sales = sales.drop(index=[10, 11, 12])
    s, _ = aggregate_series(sales, "quantity", "Daily")
    assert len(s) == 60 and s.iloc[10] == 0


def test_not_enough_data_and_bad_options():
    sales = make_sales("2026-01-01", 10, lambda i, d: 5)
    with pytest.raises(ModelError):
        run_forecast(sales, "quantity", "Daily", horizon=3)
    with pytest.raises(ModelError):
        run_forecast(sales.iloc[0:0], "quantity", "Daily", horizon=3)
    big = make_sales("2026-01-01", 100, lambda i, d: 5 + i)
    for kwargs in [dict(horizon=0), dict(horizon=91), dict(horizon=3, test_fraction=0.9),
                   dict(horizon=3, test_fraction=0), dict(horizon=3, granularity="Hourly"),
                   dict(horizon=3, target="profit")]:
        args = dict(target="quantity", granularity="Daily") | kwargs
        with pytest.raises(ModelError):
            run_forecast(big, **args)


def test_constant_data_gives_no_r2():
    sales = make_sales("2026-01-01", 60, lambda i, d: 7)
    r = run_forecast(sales, "quantity", "Daily", horizon=3, use_weekday=False)
    assert r.r2 is None and any("R²" in n for n in r.notes)
    assert r.to_record()["r2"] is None


def test_sample_data_end_to_end_all_products_and_granularities():
    clean, _ = clean_sales_dataframe(pd.read_csv(config.SAMPLE_CSV, dtype=str))
    clean = clean.rename(columns={"date": "sale_date"})
    for pid, grp in clean.groupby("product_id"):
        for g, cfg in GRANULARITIES.items():
            for target in ("quantity", "amount"):
                r = run_forecast(grp, target, g, horizon=cfg["max_horizon"], product_id=pid)
                assert len(r.forecast) == cfg["max_horizon"]
                assert np.isfinite([r.mse, r.rmse, r.mae]).all()
                rec = r.to_record()
                assert len(rec["forecast"]) == cfg["max_horizon"]
        fig = make_forecast_chart(r)
        assert fig.axes
