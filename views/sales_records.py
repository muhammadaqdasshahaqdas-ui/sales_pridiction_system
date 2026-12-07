"""Sales Records page: add, view, search, edit and delete sales records,
plus CSV import. Every form validates its input before anything is saved."""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from modules import ui
from modules.data_utils import DataValidationError, clean_sales_dataframe
from modules.sample_data import sample_csv_path


def render(db) -> None:
    ui.page_header("🧾 Sales Records", "Add, search, edit and delete sales records.")
    products = db.list_products()

    # ---------------------------------------------------------------- add
    st.markdown(
        """<div class="card"><h3>➕ Add a sales record</h3>
        <div class="hint">One sale: which product, when, how many, for how much.</div></div>""",
        unsafe_allow_html=True,
    )
    if products.empty:
        st.info("No products yet. Add one on the Products page first — or import the sample CSV below.")
    else:
        pnames = dict(zip(products["product_id"], products["product_name"]))
        with st.form("sale_form", clear_on_submit=True):
            c1, c2, c3, c4 = st.columns(4)
            s_pid = c1.selectbox(
                "Product", products["product_id"].tolist(),
                format_func=lambda x: f"{x} — {pnames[x]}",
            )
            s_date = c2.date_input("Sale date", value=date.today(), max_value=date.today())
            s_qty = c3.number_input("Quantity sold", min_value=1, value=1, step=1)
            s_amount = c4.number_input("Sales amount", min_value=0.0, value=0.0, step=0.5, format="%.2f")
            submitted = st.form_submit_button("💾 Save sales record", type="primary")
        if submitted:
            try:
                rid = db.add_sale(s_pid, s_date, int(s_qty), float(s_amount))
                ui.flash("success", f"Sales record #{rid} saved.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    # ------------------------------------------------------------- search
    st.markdown(
        """<div class="card"><h3>🔍 Find records</h3>
        <div class="hint">Filter by product, search by name, or pick a date range.</div></div>""",
        unsafe_allow_html=True,
    )
    f1, f2, f3 = st.columns(3)
    search_text = f1.text_input("Search product name", placeholder="e.g. rice")
    product_filter = f2.selectbox(
        "Product", ["ALL"] + products["product_id"].tolist(),
        format_func=lambda x: "All products" if x == "ALL" else f"{x} — {pnames[x]}" if not products.empty else x,
    )
    date_range = f3.date_input(
        "Date range", value=(), key="sales_date_range",
        help="Leave empty for all dates.",
    )
    start = end = None
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start, end = date_range

    sales = db.get_sales(
        None if product_filter == "ALL" else product_filter,
        search=search_text or None, start_date=start, end_date=end,
    )
    st.write(f"**{len(sales)}** record(s) found.")
    if sales.empty:
        st.info("No records match these filters.")
    else:
        shown = sales.sort_values(["sale_date", "record_id"], ascending=False).copy()
        shown["sale_date"] = shown["sale_date"].dt.strftime("%Y-%m-%d")
        st.dataframe(shown, hide_index=True, width="stretch")

    # --------------------------------------------------------------- edit
    if not sales.empty:
        st.markdown(
            """<div class="card"><h3>✏️ Edit a record</h3>
            <div class="hint">Pick a record ID from the table above, change any field, save.</div></div>""",
            unsafe_allow_html=True,
        )
        e1, e2 = st.columns(2)
        with e1:
            edit_id = st.number_input(
                "Record ID to edit", min_value=1, step=1, value=int(sales["record_id"].iloc[0]),
                key="edit_record_id",
            )
            row = sales[sales["record_id"] == int(edit_id)]
            if row.empty:
                st.warning(f"No record with ID {int(edit_id)} in the current filter.")
                row = None
        with e2:
            if row is not None:
                r = row.iloc[0]
                with st.form("edit_form"):
                    e_pid = st.selectbox(
                        "Product", products["product_id"].tolist(),
                        index=products["product_id"].tolist().index(r["product_id"]),
                        format_func=lambda x: f"{x} — {pnames[x]}",
                    )
                    e_date = st.date_input("Sale date", value=pd.to_datetime(r["sale_date"]).date(),
                                           max_value=date.today())
                    e_qty = st.number_input("Quantity sold", min_value=1, value=int(r["quantity"]), step=1)
                    e_amt = st.number_input("Sales amount", min_value=0.0, value=float(r["amount"]),
                                            step=0.5, format="%.2f")
                    save_edit = st.form_submit_button("💾 Save changes", type="primary")
                if save_edit:
                    try:
                        if db.update_sale(int(edit_id), e_pid, e_date, int(e_qty), float(e_amt)):
                            ui.flash("success", f"Record #{int(edit_id)} updated.")
                            st.rerun()
                        else:
                            st.warning("Nothing was updated.")
                    except ValueError as exc:
                        st.error(str(exc))

        # ----------------------------------------------------------- delete
        with st.expander("🗑 Delete a record"):
            d_id = st.number_input("Record ID to delete", min_value=1, step=1,
                                   value=int(sales["record_id"].iloc[0]), key="delete_record_id")
            confirm_del = st.checkbox("I understand this cannot be undone", key="confirm_delete")
            if st.button("Delete record", disabled=not confirm_del, type="primary"):
                if db.delete_sale(int(d_id)):
                    ui.flash("success", f"Deleted sales record #{int(d_id)}.")
                    st.rerun()
                else:
                    st.warning(f"No sales record with ID {int(d_id)}.")

    # ------------------------------------------------------------ CSV import
    st.divider()
    st.markdown(
        """<div class="card"><h3>📤 Import sales from CSV</h3>
        <div class="hint">Required columns: <code>date</code>, <code>product_id</code>,
        <code>product_name</code>, <code>quantity</code>, <code>amount</code>
        (optional: <code>category</code>). Bad rows are dropped and reported.</div></div>""",
        unsafe_allow_html=True,
    )
    skip_dups = st.checkbox("Skip duplicate rows (inside the file and already in the database)", value=True)
    uploaded = st.file_uploader("Drop your CSV file here", type=["csv"])
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded, dtype=str, encoding="utf-8-sig")
            clean_df, report = clean_sales_dataframe(raw_df, drop_duplicates=skip_dups)
        except (DataValidationError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            st.error(f"Cannot read this file: {exc}")
        else:
            st.write(f"✅ {report.rows_in} rows read, **{report.rows_out}** valid, "
                     f"**{report.rows_dropped}** dropped.")
            for msg in report.messages():
                st.warning(msg)
            if clean_df.empty:
                st.error("No valid rows to import.")
            else:
                preview = clean_df.head(20).copy()
                preview["date"] = preview["date"].dt.strftime("%Y-%m-%d")
                st.caption("Preview of the cleaned data (first 20 rows)")
                st.dataframe(preview, hide_index=True, width="stretch")
                if st.button(f"⬆ Import {len(clean_df)} valid rows", type="primary"):
                    stats = db.import_sales(clean_df, skip_existing=skip_dups)
                    ui.flash(
                        "success",
                        f"Imported {stats['inserted']} records"
                        + (f" ({stats['skipped_duplicates']} already in the database were skipped)."
                           if stats["skipped_duplicates"] else "."),
                    )
                    st.rerun()

    st.caption(f"Sample file for testing: data/sample_sales.csv "
               f"({'available' if sample_csv_path().exists() else 'not generated yet — run: python -m modules.sample_data'})")
