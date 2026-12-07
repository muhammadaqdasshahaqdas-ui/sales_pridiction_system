"""Reports page: sales performance, product-wise analysis, and CSV
downloads. Every number comes from the database and the selected filters."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import ui
from modules.charts import monthly_trend_chart, top_products_chart


def _to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def render(db) -> None:
    ui.page_header("📑 Reports", "Sales performance and product-wise analysis — exportable as CSV.")
    all_sales = db.get_sales(None)
    if all_sales.empty:
        st.info("No sales data yet. Load the sample dataset or add records first.")
        return

    first, last = all_sales["sale_date"].min().date(), all_sales["sale_date"].max().date()

    st.markdown(
        """<div class="card"><h3>🔍 Report filters</h3>
        <div class="hint">Everything below follows these filters, including the CSV downloads.</div></div>""",
        unsafe_allow_html=True,
    )
    f1, f2 = st.columns(2)
    date_range = f1.date_input("Date range", value=(first, last),
                               min_value=first, max_value=last, key="report_dates")
    products = db.list_products()
    pnames = dict(zip(products["product_id"], products["product_name"]))
    product_choice = f2.selectbox(
        "Product", ["ALL"] + products["product_id"].tolist(),
        format_func=lambda x: "All products" if x == "ALL" else f"{x} — {pnames[x]}",
    )
    start = end = None
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start, end = date_range

    sales = db.get_sales(
        None if product_choice == "ALL" else product_choice,
        start_date=start, end_date=end,
    )
    if sales.empty:
        st.info("No records match these filters.")
        return

    # ---- summary --------------------------------------------------------
    revenue = float(sales["amount"].sum())
    units = int(sales["quantity"].sum())
    records = len(sales)
    aov = revenue / records if records else 0.0
    days = max((sales["sale_date"].max() - sales["sale_date"].min()).days + 1, 1)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Revenue", f"{revenue:,.2f}")
    m2.metric("Units sold", f"{units:,}")
    m3.metric("Records", f"{records:,}")
    m4.metric("Avg. daily revenue", f"{revenue / days:,.2f}")
    st.caption(f"Period: {sales['sale_date'].min().date()} → {sales['sale_date'].max().date()} "
               f"· Average order value: {aov:,.2f} · Best single day: "
               f"{sales.groupby('sale_date')['amount'].sum().max():,.2f}")

    # ---- monthly performance --------------------------------------------
    st.markdown(
        """<div class="card"><h3>📈 Monthly performance</h3>
        <div class="hint">Revenue per month in the selected period.</div></div>""",
        unsafe_allow_html=True,
    )
    st.plotly_chart(monthly_trend_chart(sales, "amount", "Monthly revenue"), width="stretch")
    monthly = sales.set_index("sale_date").resample("MS").agg(
        revenue=("amount", "sum"), units=("quantity", "sum"), records=("record_id", "count"))
    monthly.index = monthly.index.strftime("%Y-%m")
    monthly.index.name = "month"
    st.dataframe(monthly.round(2), width="stretch")

    # ---- product-wise analysis -------------------------------------------
    st.markdown(
        """<div class="card"><h3>📦 Product-wise analysis</h3>
        <div class="hint">Share of revenue and units per product.</div></div>""",
        unsafe_allow_html=True,
    )
    by_product = (
        sales.groupby(["product_id", "product_name"])
        .agg(units=("quantity", "sum"), revenue=("amount", "sum"), records=("record_id", "count"))
        .reset_index()
    )
    by_product["share_pct"] = (by_product["revenue"] / by_product["revenue"].sum() * 100).round(2)
    by_product["avg_price"] = (by_product["revenue"] / by_product["units"]).round(2)
    by_product = by_product.sort_values("revenue", ascending=False)
    st.dataframe(by_product, hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(top_products_chart(
            by_product.rename(columns={"revenue": "revenue"}), "revenue",
            "Revenue by product"), width="stretch")
    with right:
        st.plotly_chart(top_products_chart(
            by_product, "units", "Units by product"), width="stretch")

    # ---- downloads --------------------------------------------------------
    st.divider()
    st.subheader("⬇ Download reports")
    d1, d2, d3 = st.columns(3)
    sales_dl = sales.copy()
    sales_dl["sale_date"] = sales_dl["sale_date"].dt.strftime("%Y-%m-%d")
    d1.download_button(
        "⬇ Sales records (CSV)", _to_csv_bytes(sales_dl),
        file_name="sales_report.csv", mime="text/csv", type="primary",
    )
    d2.download_button(
        "⬇ Product summary (CSV)", _to_csv_bytes(by_product),
        file_name="product_summary.csv", mime="text/csv",
    )
    monthly_dl = monthly.reset_index()
    d3.download_button(
        "⬇ Monthly performance (CSV)", _to_csv_bytes(monthly_dl),
        file_name="monthly_performance.csv", mime="text/csv",
    )
