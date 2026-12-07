import pandas as pd
import pytest

import config
from data_processing import clean_sales_dataframe
from database import Database


@pytest.fixture()
def db(tmp_path):
    d = Database(tmp_path / "t.db")
    d.init()
    return d


def test_product_and_sale_roundtrip(db):
    assert db.upsert_product("p1", "Tea", "Drinks") == "P1"
    rid = db.add_sale("P1", "2026-02-03", 4, 10.0)
    sales = db.get_sales("p1")
    assert len(sales) == 1 and sales.loc[0, "record_id"] == rid
    assert sales.loc[0, "sale_date"] == pd.Timestamp("2026-02-03")
    assert db.counts() == {"products": 1, "sales": 1, "predictions": 0}


def test_category_not_erased_by_blank_update(db):
    db.upsert_product("P1", "Tea", "Drinks")
    db.upsert_product("P1", "Tea 2", "")
    row = db.list_products().iloc[0]
    assert row["product_name"] == "Tea 2" and row["category"] == "Drinks"


@pytest.mark.parametrize("args", [
    ("NOPE", "2026-01-01", 1, 1.0), ("P1", "garbage", 1, 1.0), ("P1", "2026-01-01", 0, 1.0),
    ("P1", "2026-01-01", 1.5, 1.0), ("P1", "2026-01-01", 1, -1.0), ("P1", "2026-01-01", 1, float("nan")),
])
def test_add_sale_validation(db, args):
    db.upsert_product("P1", "Tea")
    with pytest.raises(ValueError):
        db.add_sale(*args)
    assert db.counts()["sales"] == 0


def test_product_validation(db):
    with pytest.raises(ValueError):
        db.upsert_product("", "x")
    with pytest.raises(ValueError):
        db.upsert_product("P1", "  ")
    with pytest.raises(ValueError):
        db.upsert_product("A/B", "x")


def test_import_sample_and_idempotent(db):
    clean, _ = clean_sales_dataframe(pd.read_csv(config.SAMPLE_CSV, dtype=str))
    s1 = db.import_sales(clean)
    assert s1["inserted"] == len(clean) and db.counts()["products"] == 5
    s2 = db.import_sales(clean)
    assert s2["inserted"] == 0 and s2["skipped_duplicates"] == len(clean)
    assert db.counts()["sales"] == len(clean)


def test_delete_sale(db):
    db.upsert_product("P1", "Tea")
    rid = db.add_sale("P1", "2026-01-01", 1, 1)
    assert db.delete_sale(rid) is True
    assert db.delete_sale(rid) is False


def test_predictions_roundtrip(db):
    db.upsert_product("P1", "Tea")
    rec = {"product_id": "P1", "granularity": "Weekly", "target": "quantity", "horizon": 2,
           "test_fraction": 0.2, "n_train": 10, "n_test": 3, "mse": 1.0, "rmse": 1.0, "mae": 1.0,
           "r2": None, "forecast": [{"period": "2026-01-05", "predicted": 3.14159}]}
    pid = db.save_prediction(rec)
    listing = db.list_predictions()
    assert len(listing) == 1 and pd.isna(listing.loc[0, "r2"])
    fc = db.get_prediction_forecast(pid)
    assert fc.loc[0, "predicted"] == pytest.approx(3.14159)
    assert db.get_prediction_forecast(999) is None


def test_export_import_all(db, tmp_path):
    db.upsert_product("P1", "Tea", "Drinks")
    db.add_sale("P1", "2026-01-01", 2, 5.0)
    db.save_prediction({"product_id": "P1", "granularity": "Daily", "target": "amount", "horizon": 1,
                        "forecast": [{"period": "2026-01-02", "predicted": 1.0}]})
    data = db.export_all()
    other = Database(tmp_path / "o.db")
    other.init()
    stats = other.import_all(data)
    assert stats == {"products": 1, "sales": 1, "predictions": 1, "skipped": 0}
    assert other.export_all() == data
    # importing again is harmless (replace semantics) and also works with existing sales
    assert other.import_all(data)["skipped"] == 0
    assert other.counts() == db.counts()


def test_import_all_skips_bad_rows(db):
    stats = db.import_all({
        "products": [{"product_id": "P1", "product_name": "Tea"}, {"product_id": "bad/id", "product_name": "x"}, {}],
        "sales": [{"record_id": 1, "product_id": "P1", "sale_date": "2026-01-01", "quantity": 1, "amount": 1},
                  {"record_id": 2, "product_id": "ZZ", "sale_date": "2026-01-01", "quantity": 1, "amount": 1},
                  {"record_id": 3, "product_id": "P1", "sale_date": "nope", "quantity": 1, "amount": 1}],
        "predictions": [{"prediction_id": 1, "product_id": "P1"}],
    })
    assert stats == {"products": 1, "sales": 1, "predictions": 0, "skipped": 5}
