"""Dashboard page: KPIs, actual-vs-predicted chart, top products,
recent sales and Firebase status. Everything is calculated live from
the database - nothing is hardcoded."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import ui
from modules.charts import (actual_vs_predicted_chart, monthly_trend_chart,
                            top_products_chart)
from modules.firebase_config import FirebaseSync
from modules.prediction import forecast_next_month_total


def render(db) -> None:
    ui.page_header("📊 Dashboard", "Smarter Insights. Better Decisions.")
    sales = db.get_sales(None)
    counts = db.counts()

    if sales.empty:
        st.info("No sales data yet. Load the sample dataset below to see the dashboard come alive.")
        if st.button("📥 Load sample dataset", type="primary"):
            from modules.data_utils import clean_sales_dataframe
            from modules.sample_data import sample_csv_path

            try:
                raw = pd.read_csv(sample_csv_path(), dtype=str, encoding="utf-8-sig")
                clean, _ = clean_sales_dataframe(raw)
                stats = db.import_sales(clean)
                ui.flash("success", f"Loaded {stats['inserted']} sample sales records.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not load the sample dataset: {exc}")
        return

    total_revenue = float(sales["amount"].sum())
    total_units = int(sales["quantity"].sum())
    n_records = len(sales)
    avg_order_value = total_revenue / n_records if n_records else 0.0

    # ---- KPI row ------------------------------------------------------
    next_month = forecast_next_month_total(db)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        ui.kpi("Total revenue", f"{total_revenue:,.0f}", f"{n_records:,} sales records", ui.INDIGO)
    with k2:
        ui.kpi("Total units sold", f"{total_units:,}", "across all products", ui.EMERALD)
    with k3:
        ui.kpi("Average order value", f"{avg_order_value:,.2f}", "revenue per sales record", ui.VIOLET)
    with k4:
        if next_month is not None:
            qty = float(next_month.forecast["predicted"].iloc[0])
            rev = qty * next_month.avg_unit_price
            ui.kpi("Predicted sales · next month", f"{qty:,.0f} units",
                   f"≈ {rev:,.0f} revenue (Linear Regression)", ui.CYAN)
        else:
            ui.kpi("Predicted sales · next month", "—",
                   "need at least 12 months of history", ui.AMBER)

    # ---- Actual vs predicted + monthly trend --------------------------
    left, right = st.columns([1, 1])
    with left:
        if next_month is not None:
            st.plotly_chart(actual_vs_predicted_chart(next_month), width="stretch")
            st.caption("Monthly totals, all products. The test period shows how "
                       "close the model's predictions were to reality.")
        else:
            st.info("Actual vs Predicted needs at least 12 months of sales history.")
    with right:
        metric = st.selectbox(
            "Monthly trend — show", ["amount", "quantity"],
            format_func=lambda x: "Revenue" if x == "amount" else "Units sold",
            key="dash_trend",
        )
        st.plotly_chart(
            monthly_trend_chart(sales, metric, f"Monthly {metric}"),
            width="stretch",
        )

    # ---- Top products + recent sales ----------------------------------
    stats = db.product_stats()
    left, right = st.columns([1, 1])
    with left:
        if not stats.empty and stats["revenue"].sum() > 0:
            st.plotly_chart(
                top_products_chart(stats, "revenue", "Top selling products (revenue)"),
                width="stretch",
            )
    with right:
        st.markdown(
            """<div class="card"><h3>🕒 Recent sales records</h3>
            <div class="hint">The 10 latest records in the database.</div></div>""",
            unsafe_allow_html=True,
        )
        recent = sales.sort_values("sale_date", ascending=False).head(10).copy()
        recent["sale_date"] = recent["sale_date"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            recent[["sale_date", "product_name", "quantity", "amount"]],
            hide_index=True, width="stretch",
        )

    # ---- Firebase status ----------------------------------------------
    sync = FirebaseSync()
    ready, message = sync.status()
    if ready:
        st.success(f"☁️ Firebase: {message}")
    else:
        st.warning(f"☁️ Firebase: {message} — local data is unaffected; "
                   "see the Cloud Backup page for setup steps.")
