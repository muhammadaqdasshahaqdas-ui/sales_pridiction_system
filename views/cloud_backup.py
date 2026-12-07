"""Cloud Backup page: connect Firebase (Firestore), back up the whole
local database, restore it, and see the sync status. All connection
problems are shown as friendly errors - the app never crashes here."""
from __future__ import annotations

from datetime import datetime

import streamlit as st

from modules import ui
from modules.firebase_config import SETUP_HELP, CloudSyncError, FirebaseSync


def render(db) -> None:
    ui.page_header("☁️ Cloud Backup", "Back up your data to Google Firebase (Firestore) — and restore it anywhere.")
    sync = FirebaseSync()
    ready, status_message = sync.status()

    if ready:
        st.success(f"✅ Connected: {status_message}")
    else:
        st.warning(f"⚠️ {status_message}")
        st.markdown("**Setup (4 steps):** " + SETUP_HELP)
        st.info("Without Firebase, everything still works locally — only the cloud "
                "backup is unavailable. Your local database is never touched by this page "
                "until a backup or restore succeeds.")

    counts = db.counts()
    st.markdown(
        f"""<div class="card"><h3>💾 What will be synced</h3>
        <div class="hint">{counts['products']} products · {counts['sales']:,} sales records ·
        {counts['predictions']} saved predictions (forecasts included — prediction results
        are synchronised together with the sales data).</div></div>""",
        unsafe_allow_html=True,
    )

    b1, b2 = st.columns(2)
    with b1:
        st.markdown(
            """<div class="card"><h3>⬆ Back up to Firebase</h3>
            <div class="hint">Uploads all local data. Cloud documents with the same ID
            are overwritten, so re-running a backup is safe.</div></div>""",
            unsafe_allow_html=True,
        )
        if st.button("⬆ Back up now", type="primary", disabled=not ready):
            try:
                with st.spinner("Uploading to Firebase..."):
                    done = sync.backup(db)
                st.session_state["last_sync"] = {
                    "when": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "kind": "Backup",
                    "counts": done,
                }
                ui.flash("success", "Backup complete: " + ", ".join(f"{v} {k}" for k, v in done.items()) + ".")
                st.rerun()
            except CloudSyncError as exc:
                st.error(str(exc))
    with b2:
        st.markdown(
            """<div class="card"><h3>⬇ Restore from Firebase</h3>
            <div class="hint">Downloads cloud data and merges it into the local database.
            Matching records are overwritten; invalid rows are skipped and counted.</div></div>""",
            unsafe_allow_html=True,
        )
        confirm = st.checkbox("I understand that matching local records will be overwritten",
                              key="confirm_restore")
        if st.button("⬇ Restore now", type="primary", disabled=not (ready and confirm)):
            try:
                with st.spinner("Downloading from Firebase..."):
                    done = sync.restore(db)
                st.session_state["last_sync"] = {
                    "when": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "kind": "Restore",
                    "counts": done,
                }
                ui.flash(
                    "success",
                    f"Restore complete: {done['products']} products, {done['sales']} sales, "
                    f"{done['predictions']} predictions "
                    f"({done['skipped']} invalid skipped).",
                )
                st.rerun()
            except CloudSyncError as exc:
                st.error(str(exc))

    # ---- sync status ------------------------------------------------------
    st.divider()
    st.subheader("🔄 Synchronisation status")
    last = st.session_state.get("last_sync")
    if last:
        st.write(f"Last {last['kind'].lower()} in this session: **{last['when']}** — " +
                 ", ".join(f"{v} {k}" for k, v in last["counts"].items()) + ".")
    else:
        st.write("No backup or restore has run in this session yet.")

    if ready:
        with st.spinner("Checking what is stored in the cloud..."):
            cloud = sync.cloud_counts()
        if cloud is None:
            st.error("Could not read the cloud collections right now. Check your "
                     "connection and Firebase permissions, then try again.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Cloud: products", cloud["products"])
            c2.metric("Cloud: sales records", cloud["sales"])
            c3.metric("Cloud: predictions", cloud["predictions"])
            st.caption("These are live counts read from Firestore just now.")
    else:
        st.caption("Cloud counts will appear here once Firebase is connected.")
