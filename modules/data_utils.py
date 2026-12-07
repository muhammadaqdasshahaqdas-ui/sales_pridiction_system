"""Validation and cleaning of sales data with Pandas.

A CSV row is only accepted when it is complete and sensible:
date must parse, product_id must match the allowed pattern, quantity must be
a whole number above 0, amount must be 0 or more. Bad rows are dropped and
counted in the CleaningReport - never silently fixed.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["date", "product_id", "product_name", "quantity", "amount"]
OPTIONAL_COLUMNS = ["category"]

COLUMN_ALIASES = {
    "sale_date": "date",
    "qty": "quantity",
    "quantity_sold": "quantity",
    "sales_amount": "amount",
}

# Product IDs are also used as Firestore document IDs, so '/' is not allowed.
PRODUCT_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}"
_PRODUCT_ID_RE = re.compile(f"^{PRODUCT_ID_PATTERN}$")
PRODUCT_ID_HELP = (
    "Product ID may only contain letters, digits, '.', '_' and '-' "
    "(max 40 characters, must start with a letter or digit)."
)


class DataValidationError(ValueError):
    """Raised when uploaded data cannot be used at all (e.g. missing columns)."""


def normalize_product_id(value) -> str:
    """Return the canonical (stripped, upper-case) product ID or raise ValueError."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError("Product ID is required.")
    text = str(value).strip().upper()
    if not text:
        raise ValueError("Product ID is required.")
    if not _PRODUCT_ID_RE.match(text):
        raise ValueError(PRODUCT_ID_HELP)
    return text


@dataclass
class CleaningReport:
    rows_in: int = 0
    rows_out: int = 0
    dropped: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    @property
    def rows_dropped(self) -> int:
        return self.rows_in - self.rows_out

    def messages(self) -> list:
        out = []
        labels = {
            "missing_values": "row(s) with missing/unreadable date, product, quantity or amount",
            "invalid_product_id": "row(s) with an invalid product ID",
            "invalid_quantity": "row(s) with a quantity that is not a whole number greater than 0",
            "invalid_amount": "row(s) with a negative or invalid sales amount",
            "duplicates": "duplicate row(s)",
        }
        for key, label in labels.items():
            if self.dropped.get(key):
                out.append(f"Removed {self.dropped[key]} {label}.")
        out.extend(self.notes)
        return out


def _normalize_column_name(name) -> str:
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def _text_column(series: pd.Series) -> pd.Series:
    s = series.astype(object)
    s = s.where(s.notna(), "")
    return s.astype(str).str.strip()


def _numeric_column(series: pd.Series) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(series):
        s = series.astype(object)
        s = s.where(s.notna(), "")
        s = s.astype(str).str.replace(r"[,\s$]", "", regex=True)
        series = s
    return pd.to_numeric(series, errors="coerce").astype(float)


def _date_column(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = series
    else:
        try:
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(series, errors="coerce")
    if not pd.api.types.is_datetime64_any_dtype(parsed):
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed.dt.normalize()


def clean_sales_dataframe(raw: pd.DataFrame, drop_duplicates: bool = True):
    """Validate and clean raw sales data.

    Returns ``(clean_df, report)``. ``clean_df`` has the columns
    date, product_id, product_name, category, quantity, amount.
    Raises DataValidationError if the data cannot be used at all.
    """
    if raw is None or len(raw) == 0:
        raise DataValidationError("The file contains no rows.")

    df = raw.copy()
    df.columns = [_normalize_column_name(c) for c in df.columns]
    for old, new in COLUMN_ALIASES.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
            + ". Required columns: " + ", ".join(REQUIRED_COLUMNS)
            + " (optional: category)."
        )
    if "category" not in df.columns:
        df["category"] = ""

    df = df[REQUIRED_COLUMNS + OPTIONAL_COLUMNS].copy()
    report = CleaningReport(rows_in=len(df))

    out = pd.DataFrame(index=df.index)
    out["date"] = _date_column(df["date"])
    out["product_id"] = _text_column(df["product_id"]).str.upper()
    out["product_name"] = _text_column(df["product_name"])
    out["category"] = _text_column(df["category"])
    out["quantity"] = _numeric_column(df["quantity"])
    out["amount"] = _numeric_column(df["amount"])

    def drop(frame: pd.DataFrame, mask: pd.Series, reason: str) -> pd.DataFrame:
        n = int(mask.sum())
        if n:
            report.dropped[reason] = n
        return frame[~mask]

    missing = (
        out["date"].isna()
        | (out["product_id"] == "")
        | (out["product_name"] == "")
        | out["quantity"].isna()
        | out["amount"].isna()
    )
    out = drop(out, missing, "missing_values")

    bad_id = ~out["product_id"].str.fullmatch(PRODUCT_ID_PATTERN)
    out = drop(out, bad_id, "invalid_product_id")

    q = out["quantity"]
    bad_q = np.isinf(q) | (q <= 0) | ((q % 1) != 0)
    out = drop(out, bad_q, "invalid_quantity")

    a = out["amount"]
    bad_a = np.isinf(a) | (a < 0)
    out = drop(out, bad_a, "invalid_amount")

    if drop_duplicates:
        dup = out.duplicated(subset=["date", "product_id", "quantity", "amount"], keep="first")
        out = drop(out, dup, "duplicates")

    out = out.copy()
    out["quantity"] = out["quantity"].astype(int)
    out["amount"] = out["amount"].astype(float)
    out = out.sort_values(["date", "product_id"], kind="stable").reset_index(drop=True)
    out = out[["date", "product_id", "product_name", "category", "quantity", "amount"]]

    report.rows_out = len(out)
    return out, report
