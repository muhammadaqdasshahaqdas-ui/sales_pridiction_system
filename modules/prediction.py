"""Linear Regression sales forecasting (Scikit-learn).

How it works
------------
1. A product's daily sales are summed into one value per period
   (day / week / month).
2. The history is split in time order: the oldest part trains the model,
   the newest part tests it.
3. The model is ``sales = a + b x time`` (+ weekday bumps for daily data).
   ``b`` is the trend per period.
4. MSE / RMSE / MAE / R2 are measured on the test part.
5. The model is refitted on ALL data and the line is extended into the
   future. Forecasts are never below 0.

Nothing here is faked: every predicted number comes from the trained model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class ModelError(ValueError):
    """Raised when a prediction cannot be produced (not enough data, bad options...)."""


GRANULARITIES = {
    "Daily": {"freq": "D", "min_periods": 30, "max_horizon": 90, "unit": "day"},
    "Weekly": {"freq": "W-MON", "min_periods": 12, "max_horizon": 26, "unit": "week"},
    "Monthly": {"freq": "MS", "min_periods": 12, "max_horizon": 12, "unit": "month"},
}
TARGETS = {"quantity": "Quantity sold", "amount": "Sales amount (revenue)"}


@dataclass
class PredictionResult:
    product_id: str
    product_name: str
    target: str
    granularity: str
    horizon: int
    test_fraction: float
    series: pd.Series          # full historical series (one value per period)
    test: pd.DataFrame         # index=period; columns: actual, predicted
    forecast: pd.DataFrame     # index=period; column: predicted
    n_train: int
    n_test: int
    mse: float
    rmse: float
    mae: float
    r2: object                 # float or None when it cannot be computed
    trend_per_period: float
    used_weekday: bool
    avg_unit_price: float = 0.0   # revenue per unit, for revenue estimates
    notes: list = field(default_factory=list)

    @property
    def target_label(self) -> str:
        return TARGETS[self.target]

    @property
    def forecast_revenue(self) -> pd.DataFrame:
        """Forecast with an estimated revenue column (only meaningful when
        the target is quantity)."""
        out = self.forecast.copy()
        out["est_revenue"] = (out["predicted"] * self.avg_unit_price).round(2)
        return out

    def to_record(self) -> dict:
        """Dictionary accepted by Database.save_prediction."""
        return {
            "product_id": self.product_id,
            "granularity": self.granularity,
            "target": self.target,
            "horizon": self.horizon,
            "test_fraction": self.test_fraction,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "mse": self.mse,
            "rmse": self.rmse,
            "mae": self.mae,
            "r2": self.r2,
            "forecast": [
                {"period": idx.strftime("%Y-%m-%d"), "predicted": round(float(val), 2)}
                for idx, val in self.forecast["predicted"].items()
            ],
        }


def average_unit_price(sales_df: pd.DataFrame) -> float:
    """Average revenue per unit sold (0 when there is no usable data)."""
    if sales_df is None or sales_df.empty:
        return 0.0
    qty = float(sales_df["quantity"].sum())
    if qty <= 0:
        return 0.0
    return float(sales_df["amount"].sum()) / qty


def aggregate_series(sales_df: pd.DataFrame, target: str, granularity: str):
    """Sum a product's sales into one value per period. Returns (series, notes)."""
    if target not in TARGETS:
        raise ModelError(f"Unknown target '{target}'.")
    if granularity not in GRANULARITIES:
        raise ModelError(f"Unknown time period '{granularity}'.")
    if sales_df is None or len(sales_df) == 0:
        raise ModelError("There are no sales records for this product.")

    freq = GRANULARITIES[granularity]["freq"]
    df = sales_df[["sale_date", target]].copy()
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    series = (
        df.set_index("sale_date")[target].astype(float).sort_index()
        .resample(freq, label="left", closed="left").sum()
    )
    series.name = target

    notes = []
    if freq != "D":
        first_date, last_date = df["sale_date"].min(), df["sale_date"].max()
        if len(series) > 1 and first_date > series.index[0]:
            series = series.iloc[1:]
            notes.append(f"The first {GRANULARITIES[granularity]['unit']} was incomplete and was left out.")
        last_end = series.index[-1] + to_offset(freq) - pd.Timedelta(days=1)
        if len(series) > 1 and last_date < last_end:
            series = series.iloc[:-1]
            notes.append(f"The last {GRANULARITIES[granularity]['unit']} was incomplete and was left out.")
    # Drop trailing periods with no sales at all. A lone sale dated after a
    # gap would otherwise create empty months that drag the trend down and
    # wreck the test scores (e.g. one sale in December makes November a 0).
    if len(series) > 1:
        nonzero = series[series != 0]
        if not nonzero.empty and len(nonzero) < len(series):
            series = series.loc[: nonzero.index[-1]]
            notes.append("Trailing empty periods were left out.")
    return series, notes


def _features(positions: np.ndarray, index: pd.DatetimeIndex, use_weekday: bool) -> np.ndarray:
    cols = [positions.astype(float)]
    if use_weekday:
        dow = np.asarray(index.dayofweek)
        for k in range(1, 7):  # Monday is the baseline
            cols.append((dow == k).astype(float))
    return np.column_stack(cols)


def run_forecast(
    sales_df: pd.DataFrame,
    target: str = "quantity",
    granularity: str = "Monthly",
    horizon: int = 3,
    test_fraction: float = 0.2,
    use_weekday: bool = True,
    product_id: str = "",
    product_name: str = "",
) -> PredictionResult:
    """Train a Linear Regression model on past sales and forecast the next
    ``horizon`` periods. See the module docstring for the full method."""
    if granularity not in GRANULARITIES:
        raise ModelError(f"Unknown time period '{granularity}'.")
    cfg = GRANULARITIES[granularity]
    if not isinstance(horizon, (int, np.integer)) or not 1 <= horizon <= cfg["max_horizon"]:
        raise ModelError(f"Forecast length must be between 1 and {cfg['max_horizon']} {cfg['unit']}(s).")
    if not 0 < test_fraction <= 0.5:
        raise ModelError("Test share must be above 0% and at most 50%.")

    series, notes = aggregate_series(sales_df, target, granularity)
    n = len(series)
    if n < cfg["min_periods"]:
        raise ModelError(
            f"Not enough history: {n} {cfg['unit']}(s) of data, but at least "
            f"{cfg['min_periods']} are needed for {granularity.lower()} forecasting."
        )

    weekday = bool(use_weekday) and granularity == "Daily"
    n_test = max(2, int(round(n * test_fraction)))
    n_train = n - n_test
    n_features = 1 + (6 if weekday else 0)
    if n_train < n_features + 2:
        raise ModelError("Not enough training data after the train/test split. Use a smaller test share.")

    positions = np.arange(n)
    X = _features(positions, series.index, weekday)
    y = series.to_numpy(dtype=float)

    model = LinearRegression().fit(X[:n_train], y[:n_train])
    pred_test = np.clip(model.predict(X[n_train:]), 0, None)
    y_test = y[n_train:]

    mse = float(mean_squared_error(y_test, pred_test))
    rmse = math.sqrt(mse)
    mae = float(mean_absolute_error(y_test, pred_test))
    r2 = float(r2_score(y_test, pred_test)) if len(y_test) >= 2 and np.var(y_test) > 0 else None

    if r2 is None:
        notes.append("R² could not be computed because the test data do not vary.")
    elif r2 < 0:
        notes.append("R² is negative: on the test data this model is worse than simply predicting the average.")

    # Refit on all data for the actual forecast.
    final = LinearRegression().fit(X, y)
    future_index = pd.date_range(
        start=series.index[-1] + to_offset(cfg["freq"]), periods=horizon, freq=cfg["freq"]
    )
    X_future = _features(np.arange(n, n + horizon), future_index, weekday)
    pred_future = np.clip(final.predict(X_future), 0, None)

    test_df = pd.DataFrame(
        {"actual": y_test, "predicted": pred_test}, index=series.index[n_train:]
    )
    forecast_df = pd.DataFrame({"predicted": pred_future}, index=future_index)

    return PredictionResult(
        product_id=product_id, product_name=product_name, target=target,
        granularity=granularity, horizon=int(horizon),
        test_fraction=float(test_fraction), series=series,
        test=test_df, forecast=forecast_df, n_train=n_train, n_test=n_test,
        mse=mse, rmse=rmse, mae=mae, r2=r2,
        trend_per_period=float(final.coef_[0]),
        used_weekday=weekday,
        avg_unit_price=average_unit_price(sales_df),
        notes=notes,
    )


def forecast_next_month_total(db) -> PredictionResult | None:
    """Dashboard helper: forecast next month's TOTAL units sold (all
    products combined). Returns None when there is not enough history
    instead of raising, so the dashboard can show a friendly message."""
    try:
        sales = db.get_sales(None)
        if sales.empty:
            return None
        return run_forecast(
            sales, target="quantity", granularity="Monthly", horizon=1,
            test_fraction=0.2, use_weekday=False,
            product_id="ALL", product_name="All products",
        )
    except ModelError:
        return None
