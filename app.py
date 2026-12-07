"""SALES PREDICT - Sales Prediction System.

Smarter Insights. Better Decisions.

Run with:  streamlit run app.py

Structure
---------
app.py                  entry point: theme, sidebar navigation, page dispatch
modules/database.py     SQLite storage (products, sales, predictions)
modules/data_utils.py   CSV validation and cleaning
modules/prediction.py   Linear Regression forecasting (scikit-learn)
modules/charts.py       interactive Plotly charts
modules/firebase_config.py  Google Firestore backup / restore
modules/sample_data.py  demo dataset generator
modules/ui.py           colours, CSS, shared widgets
views/                  one file per page (dashboard, sales_records, ...)
data/sample_sales.csv   sample data for testing
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make sure "modules" and "views" are importable no matter where the app
# is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from modules import ui  # noqa: E402
from modules.data_utils import clean_sales_dataframe  # noqa: E402
from modules.database import Database  # noqa: E402
from modules.firebase_config import FirebaseSync  # noqa: E402
from modules.sample_data import sample_csv_path  # noqa: E402
from views import cloud_backup, dashboard, predictions, products, reports, sales_records  # noqa: E402

st.set_page_config(
    page_title="SALES PREDICT — Sales Prediction System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

ui.apply_theme()

PAGES = {
    "🏠 Dashboard": dashboard.render,
    "🧾 Sales Records": sales_records.render,
    "📦 Products": products.render,
    "🔮 Predictions": predictions.render,
    "📑 Reports": reports.render,
    "☁️ Cloud Backup": cloud_backup.render,
}


@st.cache_resource
def get_db() -> Database:
    database = Database(config.DB_PATH)
    database.init()
    return database


db = get_db()

# First run: the database is empty, so load the sample dataset automatically
# and tell the user. They can replace it with their own CSV at any time.
if db.counts()["sales"] == 0 and "sample_loaded" not in st.session_state:
    st.session_state["sample_loaded"] = True
    try:
        raw = pd.read_csv(sample_csv_path(), dtype=str, encoding="utf-8-sig")
        clean, _ = clean_sales_dataframe(raw)
        stats = db.import_sales(clean)
        st.session_state["flash"] = (
            "info",
            f"Welcome! Sample data loaded ({stats['inserted']} sales records, "
            "5 products, Jan 2025 - Oct 2026) so you can explore right away. "
            "Replace it with your own CSV on the Sales Records page.",
        )
    except Exception as exc:  # sample file missing / unreadable
        st.session_state["flash"] = (
            "warning",
            f"Sample data could not be loaded: {exc}. Add products and sales "
            "manually, or import a CSV on the Sales Records page.",
        )

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(
        """<div class="brand"><h1>📈 SALES PREDICT</h1>
        <p>Smarter Insights. Better Decisions.</p></div>""",
        unsafe_allow_html=True,
    )
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider()
    counts = db.counts()
    st.caption("At a glance")
    st.write(f"📦 **{counts['products']}** products")
    st.write(f"🧾 **{counts['sales']:,}** sales records")
    st.write(f"🔮 **{counts['predictions']}** saved predictions")
    st.divider()
    sync = FirebaseSync()
    ready, _ = sync.status()
    st.caption("☁️ Firebase: " + ("✅ connected" if ready else "⚠️ not configured"))
    st.caption("Predictions are estimates, not guaranteed sales.")

if "flash" in st.session_state:
    level, message = st.session_state.pop("flash")
    getattr(st, level)(message)

# ------------------------------------------------------------------ dispatch
PAGES[page](db)
