"""SQLite database layer: products, sales records and prediction history.

The database is a single file (``data/sales.db``). It is created automatically
on the first run, so records survive restarting the application.

Tables
------
products    : product_id (PK), product_name, category
sales       : record_id (PK), product_id (FK), sale_date, quantity, amount
predictions : prediction_id (PK), product_id (FK), granularity, target,
              horizon, test_fraction, n_train, n_test, mse, rmse, mae, r2,
              forecast_json, generated_at
"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    product_id   TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category     TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS sales (
    record_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id TEXT    NOT NULL REFERENCES products(product_id),
    sale_date  TEXT    NOT NULL,
    quantity   INTEGER NOT NULL CHECK (quantity > 0),
    amount     REAL    NOT NULL CHECK (amount >= 0)
);
CREATE INDEX IF NOT EXISTS idx_sales_product_date ON sales(product_id, sale_date);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id    TEXT NOT NULL REFERENCES products(product_id),
    granularity   TEXT NOT NULL,
    target        TEXT NOT NULL,
    horizon       INTEGER NOT NULL,
    test_fraction REAL,
    n_train       INTEGER,
    n_test        INTEGER,
    mse           REAL,
    rmse          REAL,
    mae           REAL,
    r2            REAL,
    forecast_json TEXT NOT NULL,
    generated_at  TEXT NOT NULL
);
"""

_UPSERT_PRODUCT = """
INSERT INTO products (product_id, product_name, category) VALUES (?, ?, ?)
ON CONFLICT(product_id) DO UPDATE SET
    product_name = excluded.product_name,
    category = CASE WHEN excluded.category <> '' THEN excluded.category ELSE products.category END
"""

PREDICTION_COLUMNS = [
    "prediction_id", "product_id", "granularity", "target", "horizon",
    "test_fraction", "n_train", "n_test", "mse", "rmse", "mae", "r2",
    "forecast_json", "generated_at",
]


def _to_iso(value) -> str:
    """Convert a date-like value to 'YYYY-MM-DD' or raise ValueError."""
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Invalid date: {value!r}")
    return ts.strftime("%Y-%m-%d")


def _as_quantity(value) -> int:
    num = float(value)
    if not math.isfinite(num) or num <= 0 or num != int(num):
        raise ValueError("Quantity must be a whole number greater than 0.")
    return int(num)


def _as_amount(value) -> float:
    num = float(value)
    if not math.isfinite(num) or num < 0:
        raise ValueError("Sales amount must be a number that is 0 or greater.")
    return num


def _opt_float(value):
    if value is None:
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _opt_int(value):
    return None if value is None else int(value)


def _query_df(conn, sql, params=()) -> pd.DataFrame:
    cur = conn.execute(sql, params)
    cols = [d[0] for d in cur.description]
    rows = [tuple(r) for r in cur.fetchall()]
    return pd.DataFrame(rows, columns=cols)


class Database:
    """All reads/writes go through this class - the UI never touches SQL."""

    def __init__(self, path):
        self.path = Path(path)

    # ------------------------------------------------------------------ setup
    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init(self) -> None:
        """Create the database file and tables if they do not exist yet."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    # --------------------------------------------------------------- products
    def upsert_product(self, product_id, product_name, category="") -> str:
        """Insert a product, or update its name/category if it already exists."""
        from modules.data_utils import normalize_product_id

        pid = normalize_product_id(product_id)
        name = (product_name or "").strip()
        if not name:
            raise ValueError("Product name is required.")
        with self._connect() as conn:
            conn.execute(_UPSERT_PRODUCT, (pid, name, (category or "").strip()))
        return pid

    def list_products(self, only_with_sales: bool = False) -> pd.DataFrame:
        sql = "SELECT product_id, product_name, category FROM products"
        if only_with_sales:
            sql += " WHERE product_id IN (SELECT DISTINCT product_id FROM sales)"
        sql += " ORDER BY product_id"
        with self._connect() as conn:
            return _query_df(conn, sql)

    def delete_product(self, product_id: str) -> bool:
        """Delete a product only when it has no sales records (foreign key)."""
        from modules.data_utils import normalize_product_id

        pid = normalize_product_id(product_id)
        with self._connect() as conn:
            used = conn.execute(
                "SELECT COUNT(*) FROM sales WHERE product_id = ?", (pid,)
            ).fetchone()[0]
            if used:
                raise ValueError(
                    f"Cannot delete {pid}: it still has {used} sales record(s). "
                    "Delete those records first."
                )
            cur = conn.execute("DELETE FROM products WHERE product_id = ?", (pid,))
            return cur.rowcount > 0

    def product_stats(self) -> pd.DataFrame:
        """One row per product: units sold, revenue, average price, last sale."""
        sql = """
        SELECT p.product_id, p.product_name, p.category,
               COALESCE(SUM(s.quantity), 0) AS units_sold,
               COALESCE(SUM(s.amount), 0.0) AS revenue,
               COUNT(s.record_id) AS records,
               MAX(s.sale_date) AS last_sale
        FROM products p LEFT JOIN sales s ON s.product_id = p.product_id
        GROUP BY p.product_id, p.product_name, p.category
        ORDER BY revenue DESC
        """
        with self._connect() as conn:
            df = _query_df(conn, sql)
        df["avg_price"] = df.apply(
            lambda r: (r["revenue"] / r["units_sold"]) if r["units_sold"] else 0.0,
            axis=1,
        )
        return df

    # ------------------------------------------------------------------ sales
    def add_sale(self, product_id, sale_date, quantity, amount) -> int:
        """Insert one sales record. Returns the new record_id."""
        from modules.data_utils import normalize_product_id

        pid = normalize_product_id(product_id)
        iso = _to_iso(sale_date)
        qty = _as_quantity(quantity)
        amt = _as_amount(amount)
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM products WHERE product_id = ?", (pid,)
            ).fetchone()
            if not exists:
                raise ValueError(f"Unknown product '{pid}'. Add the product first.")
            cur = conn.execute(
                "INSERT INTO sales (product_id, sale_date, quantity, amount) "
                "VALUES (?, ?, ?, ?)",
                (pid, iso, qty, amt),
            )
            return int(cur.lastrowid)

    def update_sale(self, record_id, product_id, sale_date, quantity, amount) -> bool:
        """Edit an existing sales record. Returns True when a row was changed."""
        from modules.data_utils import normalize_product_id

        pid = normalize_product_id(product_id)
        iso = _to_iso(sale_date)
        qty = _as_quantity(quantity)
        amt = _as_amount(amount)
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM products WHERE product_id = ?", (pid,)
            ).fetchone()
            if not exists:
                raise ValueError(f"Unknown product '{pid}'. Add the product first.")
            cur = conn.execute(
                "UPDATE sales SET product_id = ?, sale_date = ?, quantity = ?, "
                "amount = ? WHERE record_id = ?",
                (pid, iso, qty, amt, int(record_id)),
            )
            return cur.rowcount > 0

    def delete_sale(self, record_id) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM sales WHERE record_id = ?", (int(record_id),)
            )
            return cur.rowcount > 0

    def get_sales(self, product_id=None, search=None, start_date=None,
                  end_date=None, limit: int = 5000) -> pd.DataFrame:
        """Sales records, newest last. Optional filters: product, name search,
        date range. Returns an empty DataFrame (with columns) when no rows."""
        sql = (
            "SELECT s.record_id, s.product_id, p.product_name, p.category, "
            "s.sale_date, s.quantity, s.amount "
            "FROM sales s JOIN products p ON p.product_id = s.product_id"
        )
        where, params = [], []
        if product_id:
            from modules.data_utils import normalize_product_id

            where.append("s.product_id = ?")
            params.append(normalize_product_id(product_id))
        if search:
            where.append("LOWER(p.product_name) LIKE ?")
            params.append(f"%{str(search).strip().lower()}%")
        if start_date:
            where.append("s.sale_date >= ?")
            params.append(_to_iso(start_date))
        if end_date:
            where.append("s.sale_date <= ?")
            params.append(_to_iso(end_date))
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY s.sale_date, s.record_id LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            df = _query_df(conn, sql, tuple(params))
        if not df.empty:
            df["sale_date"] = pd.to_datetime(df["sale_date"])
        else:
            df = pd.DataFrame(columns=[
                "record_id", "product_id", "product_name", "category",
                "sale_date", "quantity", "amount",
            ])
        return df

    def import_sales(self, df: pd.DataFrame, skip_existing: bool = True) -> dict:
        """Insert cleaned rows (columns: date, product_id, product_name,
        category, quantity, amount). Returns {'inserted': n,
        'skipped_duplicates': n}."""
        from modules.data_utils import normalize_product_id

        stats = {"inserted": 0, "skipped_duplicates": 0}
        if df is None or df.empty:
            return stats
        with self._connect() as conn:
            products = df.drop_duplicates("product_id", keep="last")
            for row in products.itertuples(index=False):
                category = getattr(row, "category", "") or ""
                conn.execute(_UPSERT_PRODUCT, (
                    normalize_product_id(row.product_id),
                    str(row.product_name).strip(), str(category).strip(),
                ))
            seen = set()
            if skip_existing:
                for r in conn.execute(
                    "SELECT product_id, sale_date, quantity, amount FROM sales"
                ):
                    seen.add((r["product_id"], r["sale_date"],
                              int(r["quantity"]), round(float(r["amount"]), 2)))
            to_insert = []
            for row in df.itertuples(index=False):
                pid = normalize_product_id(row.product_id)
                iso = _to_iso(row.date)
                qty = _as_quantity(row.quantity)
                amt = _as_amount(row.amount)
                key = (pid, iso, qty, round(amt, 2))
                if skip_existing:
                    if key in seen:
                        stats["skipped_duplicates"] += 1
                        continue
                    seen.add(key)
                to_insert.append((pid, iso, qty, amt))
            conn.executemany(
                "INSERT INTO sales (product_id, sale_date, quantity, amount) "
                "VALUES (?, ?, ?, ?)",
                to_insert,
            )
            stats["inserted"] = len(to_insert)
        return stats

    def counts(self) -> dict:
        with self._connect() as conn:
            return {
                name: int(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
                for name in ("products", "sales", "predictions")
            }

    # ------------------------------------------------------------ predictions
    def save_prediction(self, record: dict) -> int:
        """Save a forecast produced by modules.prediction.run_forecast.
        Returns the new prediction_id."""
        from modules.data_utils import normalize_product_id

        pid = normalize_product_id(record["product_id"])
        forecast = [
            {"period": str(item["period"]), "predicted": float(item["predicted"])}
            for item in record["forecast"]
        ]
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO predictions (product_id, granularity, target,
                       horizon, test_fraction, n_train, n_test, mse, rmse,
                       mae, r2, forecast_json, generated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    pid, record["granularity"], record["target"],
                    int(record["horizon"]),
                    _opt_float(record.get("test_fraction")),
                    _opt_int(record.get("n_train")), _opt_int(record.get("n_test")),
                    _opt_float(record.get("mse")), _opt_float(record.get("rmse")),
                    _opt_float(record.get("mae")), _opt_float(record.get("r2")),
                    json.dumps(forecast),
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
            return int(cur.lastrowid)

    def list_predictions(self) -> pd.DataFrame:
        sql = (
            "SELECT pr.prediction_id, pr.product_id, p.product_name, "
            "pr.granularity, pr.target, pr.horizon, pr.n_train, pr.n_test, "
            "pr.mse, pr.rmse, pr.mae, pr.r2, pr.generated_at "
            "FROM predictions pr JOIN products p ON p.product_id = pr.product_id "
            "ORDER BY pr.prediction_id DESC"
        )
        with self._connect() as conn:
            return _query_df(conn, sql)

    def get_prediction_forecast(self, prediction_id):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT forecast_json FROM predictions WHERE prediction_id = ?",
                (int(prediction_id),),
            ).fetchone()
        if row is None:
            return None
        items = json.loads(row["forecast_json"])
        return pd.DataFrame(items, columns=["period", "predicted"])

    def delete_prediction(self, prediction_id) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM predictions WHERE prediction_id = ?",
                (int(prediction_id),),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------- cloud import/export
    def export_all(self) -> dict:
        """Everything, as plain dicts - the format Firebase backup uses."""
        with self._connect() as conn:
            return {
                "products": [dict(r) for r in conn.execute(
                    "SELECT * FROM products ORDER BY product_id")],
                "sales": [dict(r) for r in conn.execute(
                    "SELECT * FROM sales ORDER BY record_id")],
                "predictions": [dict(r) for r in conn.execute(
                    "SELECT * FROM predictions ORDER BY prediction_id")],
            }

    def import_all(self, data: dict) -> dict:
        """Merge exported data (e.g. from the cloud) into the local DB.
        Same IDs overwrite; malformed rows are skipped and counted."""
        from modules.data_utils import normalize_product_id

        stats = {"products": 0, "sales": 0, "predictions": 0, "skipped": 0}
        with self._connect() as conn:
            for p in data.get("products", []):
                try:
                    pid = normalize_product_id(p["product_id"])
                    name = str(p["product_name"]).strip()
                    if not name:
                        raise ValueError("empty name")
                    category = str(p.get("category") or "").strip()
                except (KeyError, ValueError, TypeError):
                    stats["skipped"] += 1
                    continue
                conn.execute(_UPSERT_PRODUCT, (pid, name, category))
                stats["products"] += 1

            known = {r[0] for r in conn.execute("SELECT product_id FROM products")}

            for s in data.get("sales", []):
                try:
                    rid = int(s["record_id"])
                    pid = normalize_product_id(s["product_id"])
                    iso = _to_iso(s["sale_date"])
                    qty = _as_quantity(s["quantity"])
                    amt = _as_amount(s["amount"])
                    if pid not in known:
                        raise ValueError("unknown product")
                except (KeyError, ValueError, TypeError):
                    stats["skipped"] += 1
                    continue
                conn.execute(
                    "INSERT OR REPLACE INTO sales "
                    "(record_id, product_id, sale_date, quantity, amount) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (rid, pid, iso, qty, amt),
                )
                stats["sales"] += 1

            for pr in data.get("predictions", []):
                try:
                    pid = normalize_product_id(pr["product_id"])
                    if pid not in known:
                        raise ValueError("unknown product")
                    values = (
                        int(pr["prediction_id"]), pid, str(pr["granularity"]),
                        str(pr["target"]), int(pr["horizon"]),
                        _opt_float(pr.get("test_fraction")),
                        _opt_int(pr.get("n_train")), _opt_int(pr.get("n_test")),
                        _opt_float(pr.get("mse")), _opt_float(pr.get("rmse")),
                        _opt_float(pr.get("mae")), _opt_float(pr.get("r2")),
                        str(pr["forecast_json"]), str(pr["generated_at"]),
                    )
                    json.loads(values[12])
                except (KeyError, ValueError, TypeError):
                    stats["skipped"] += 1
                    continue
                conn.execute(
                    f"INSERT OR REPLACE INTO predictions "
                    f"({', '.join(PREDICTION_COLUMNS)}) "
                    f"VALUES ({', '.join('?' * len(PREDICTION_COLUMNS))})",
                    values,
                )
                stats["predictions"] += 1
        return stats
