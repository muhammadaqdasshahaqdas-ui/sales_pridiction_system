"""Products page: add products and see units sold, revenue and average
price per product. All figures come from the live database."""
from __future__ import annotations

import streamlit as st

from modules import ui
from modules.charts import product_revenue_share_chart, top_products_chart


def render(db) -> None:
    ui.page_header("📦 Products", "Your catalogue — and what each product earns.")
    stats = db.product_stats()

    st.markdown(
        """<div class="card"><h3>➕ Add a product</h3>
        <div class="hint">Product ID is used as the cloud document ID — letters, digits,
        <code>.</code> <code>_</code> <code>-</code> only, max 40 characters.</div></div>""",
        unsafe_allow_html=True,
    )
    with st.form("product_form", clear_on_submit=True):
        c1, c2, c3, c4 = st.columns([1, 2, 2, 1])
        p_id = c1.text_input("Product ID", placeholder="P006")
        p_name = c2.text_input("Product name", placeholder="Green Tea 100g")
        p_cat = c3.text_input("Category (optional)", placeholder="Beverages")
        submitted = c4.form_submit_button("💾 Save product", type="primary")
    if submitted:
        try:
            saved_id = db.upsert_product(p_id, p_name, p_cat)
            ui.flash("success", f"Product {saved_id} saved.")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    if stats.empty:
        st.info("No products yet. Add one above, or import the sample CSV on the Sales Records page.")
        return

    st.markdown(
        """<div class="card"><h3>📋 Product performance</h3>
        <div class="hint">Units sold and revenue are summed from every sales record.</div></div>""",
        unsafe_allow_html=True,
    )
    view = stats.copy()
    view["revenue"] = view["revenue"].round(2)
    view["avg_price"] = view["avg_price"].round(2)
    view = view[["product_id", "product_name", "category", "units_sold",
                 "revenue", "avg_price", "records", "last_sale"]]
    view.columns = ["ID", "Product", "Category", "Units sold", "Revenue",
                    "Avg. price", "Records", "Last sale"]
    st.dataframe(view, hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(top_products_chart(stats, "units_sold", "Top products by units sold"),
                        width="stretch")
    with right:
        if stats["revenue"].sum() > 0:
            st.plotly_chart(product_revenue_share_chart(stats), width="stretch")

    st.divider()
    with st.expander("🗑 Delete a product"):
        st.caption("A product can only be deleted when it has no sales records.")
        products = db.list_products()
        names = dict(zip(products["product_id"], products["product_name"]))
        del_pid = st.selectbox(
            "Product", products["product_id"].tolist(),
            format_func=lambda x: f"{x} — {names[x]}",
        )
        confirm = st.checkbox("I understand this cannot be undone", key="confirm_del_product")
        if st.button("Delete product", disabled=not confirm, type="primary"):
            try:
                if db.delete_product(del_pid):
                    ui.flash("success", f"Product {del_pid} deleted.")
                    st.rerun()
                else:
                    st.warning(f"No product with ID {del_pid}.")
            except ValueError as exc:
                st.error(str(exc))
