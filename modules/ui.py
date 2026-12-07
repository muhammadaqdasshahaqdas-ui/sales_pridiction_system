"""Shared UI styling for SALES PREDICT.

Navy sidebar, white / light-blue background, rounded cards with soft
shadows, blue / green / purple accents, Inter typography. All colours live
in one place so the whole app can be re-skinned by editing the tokens below.
"""
from __future__ import annotations

import streamlit as st

NAVY = "#0A2540"
NAVY_DARK = "#071A30"
INDIGO = "#2563EB"
VIOLET = "#7C3AED"
CYAN = "#06B6D4"
EMERALD = "#16A34A"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#0F172A"
MUTED = "#64748B"
BG = "#EFF5FF"
CARD = "#FFFFFF"
BORDER = "#DCE6F5"

CUSTOM_CSS = f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }}
  .stApp {{ background: {BG}; }}

  /* ---------- navy sidebar ---------- */
  section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, {NAVY_DARK} 100%); }}
  section[data-testid="stSidebar"] * {{ color: #E2E8F0 !important; }}
  section[data-testid="stSidebar"] .stRadio label p {{ font-weight: 600; font-size: 0.95rem; }}
  section[data-testid="stSidebar"] hr {{ border-color: #1E3A5F; }}
  section[data-testid="stSidebar"] .stCaption {{ color: #94A3B8 !important; }}

  /* ---------- brand block ---------- */
  .brand {{
    background: linear-gradient(135deg, {INDIGO}, {VIOLET} 60%, {CYAN});
    border-radius: 16px; padding: 18px 16px; margin-bottom: 8px;
    box-shadow: 0 8px 20px rgba(37,99,235,0.35);
  }}
  .brand h1 {{ color: white !important; font-size: 1.4rem; margin: 0;
    font-weight: 800; letter-spacing: 0.04em; }}
  .brand p {{ color: rgba(255,255,255,0.82) !important; font-size: 0.78rem; margin: 4px 0 0; }}

  /* ---------- page header ---------- */
  .page-head h1 {{ font-size: 1.85rem; font-weight: 800; letter-spacing: -0.03em;
    color: {SLATE}; margin-bottom: 2px; }}
  .page-head p {{ color: {MUTED}; font-size: 0.95rem; margin-top: 0; }}

  /* ---------- KPI cards ---------- */
  .kpi {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 16px;
    padding: 16px 18px; box-shadow: 0 2px 8px rgba(15,23,42,0.07);
  }}
  .kpi .label {{ font-size: 0.76rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.07em; color: {MUTED}; }}
  .kpi .value {{ font-size: 1.6rem; font-weight: 800; color: {SLATE};
    margin: 4px 0 2px; letter-spacing: -0.02em; }}
  .kpi .sub {{ font-size: 0.82rem; color: {MUTED}; }}
  .kpi .accent {{ width: 36px; height: 4px; border-radius: 99px; margin-bottom: 10px; }}

  /* ---------- content cards ---------- */
  .card {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 16px;
    padding: 20px 22px; box-shadow: 0 2px 8px rgba(15,23,42,0.07); margin-bottom: 18px;
  }}
  .card h3 {{ font-size: 1.05rem; font-weight: 700; color: {SLATE}; margin: 0 0 4px; }}
  .card .hint {{ font-size: 0.85rem; color: {MUTED}; margin-bottom: 12px; }}

  /* ---------- buttons ---------- */
  .stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, {INDIGO}, {VIOLET});
    border: none; border-radius: 12px; font-weight: 700; padding: 0.55rem 1.4rem;
    box-shadow: 0 6px 16px rgba(37,99,235,0.35);
  }}
  .stButton > button {{ border-radius: 12px; font-weight: 600; }}

  /* ---------- verdict pills ---------- */
  .pill {{ display: inline-block; padding: 4px 12px; border-radius: 99px;
    font-size: 0.8rem; font-weight: 700; }}
  .pill.good {{ background: #DCFCE7; color: #166534; }}
  .pill.ok {{ background: #FEF3C7; color: #92400E; }}
  .pill.bad {{ background: #FEE2E2; color: #991B1B; }}

  /* ---------- metric boxes ---------- */
  div[data-testid="stMetric"] {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 16px; padding: 14px 16px;
  }}
  .stDataFrame {{ border-radius: 12px; overflow: hidden; }}
</style>
"""


def apply_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def flash(level: str, message: str) -> None:
    """Remember a message to show after the next rerun.

    Use this instead of ``st.success(...)`` followed by ``st.rerun()``:
    the rerun wipes anything drawn in the previous run, so a plain
    st.success would flash and vanish. The flash is displayed by app.py
    at the top of the next run.
    """
    st.session_state["flash"] = (level, message)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""<div class="page-head"><h1>{title}</h1><p>{subtitle}</p></div>""",
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str, sub: str, color: str) -> None:
    st.markdown(
        f"""<div class="kpi"><div class="accent" style="background:{color}"></div>
        <div class="label">{label}</div><div class="value">{value}</div>
        <div class="sub">{sub}</div></div>""",
        unsafe_allow_html=True,
    )


def trust_verdict(r2) -> str:
    """Plain-language verdict for the R² score, as a coloured pill."""
    if r2 is None:
        return '<span class="pill ok">R² not computable</span>'
    if r2 >= 0.7:
        return f'<span class="pill good">Trustworthy — R² {r2:.2f}</span>'
    if r2 >= 0.3:
        return f'<span class="pill ok">Use with caution — R² {r2:.2f}</span>'
    return f'<span class="pill bad">Weak fit — R² {r2:.2f}</span>'
