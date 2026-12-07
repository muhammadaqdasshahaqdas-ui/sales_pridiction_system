import pandas as pd
import pytest

import config
from data_processing import DataValidationError, clean_sales_dataframe, normalize_product_id


def test_dirty_sample_is_cleaned():
    raw = pd.read_csv(config.DIRTY_SAMPLE_CSV, dtype=str)
    clean, report = clean_sales_dataframe(raw)
    assert report.rows_in == 11
    assert report.dropped == {
        "missing_values": 2, "invalid_product_id": 1, "invalid_quantity": 2,
        "invalid_amount": 1, "duplicates": 1,
    }
    assert len(clean) == 4
    assert set(clean["product_id"]) == {"P101", "P102"}
    assert 1200.5 in clean["amount"].tolist()
    assert str(clean["quantity"].dtype).startswith("int")


def test_missing_columns_raise():
    with pytest.raises(DataValidationError):
        clean_sales_dataframe(pd.DataFrame({"date": ["2026-01-01"], "quantity": [1]}))


def test_empty_raises():
    with pytest.raises(DataValidationError):
        clean_sales_dataframe(pd.DataFrame())


def test_aliases_and_header_formatting():
    raw = pd.DataFrame({
        " Sale Date ": ["2026-01-01"], "Product-ID": ["a1"], "Product Name": ["X"],
        "Qty": [3], "Sales_Amount": [9.5],
    })
    clean, _ = clean_sales_dataframe(raw)
    assert clean.loc[0, "product_id"] == "A1" and clean.loc[0, "quantity"] == 3


def test_duplicates_kept_when_requested():
    raw = pd.DataFrame({"date": ["2026-01-01"] * 2, "product_id": ["A"] * 2, "product_name": ["X"] * 2,
                        "quantity": [1, 1], "amount": [2, 2]})
    assert len(clean_sales_dataframe(raw, drop_duplicates=True)[0]) == 1
    assert len(clean_sales_dataframe(raw, drop_duplicates=False)[0]) == 2


def test_all_rows_invalid_gives_empty_frame():
    raw = pd.DataFrame({"date": ["x"], "product_id": ["A"], "product_name": ["X"], "quantity": [1], "amount": [1]})
    clean, report = clean_sales_dataframe(raw)
    assert clean.empty and report.rows_out == 0


def test_normalize_product_id():
    assert normalize_product_id(" p001 ") == "P001"
    for bad in ["", None, float("nan"), "A/B", "-x", "a b"]:
        with pytest.raises(ValueError):
            normalize_product_id(bad)
