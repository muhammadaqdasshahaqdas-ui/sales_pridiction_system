"""Predictions page: pick a product and a future period, train a Linear
Regression model on its real history, and see the forecast - with the
accuracy scores that say how much to trust it."""
from __future__ import annotations

import streamlit as st

from modules import ui
from modules.charts import actual_vs_predicted_chart, forecast_chart
from modules.prediction import GRANULARITIES, TARGETS, ModelError, run_forecast


def render(db) -> None:
    ui.page_header("🔮 Predictions", "Train a Linear Regression model and forecast future sales.")
    candidates = db.list_products(only_with_sales=True)
    if candidates.empty:
        st.info("Add or import sales data first - there is nothing to predict from yet.")
        return

    cnames = dict(zip(candidates["product_id"], candidates["product_name"]))
    c1, c2, c3 = st.columns(3)
    pred_pid = c1.selectbox(
        "Product", candidates["product_id"].tolist(),
        format_func=lambda x: f"{x} — {cnames[x]}", key="pred_product",
    )
    granularity = c2.selectbox("Prediction period", list(GRANULARITIES), index=2, key="pred_granularity")
    target = c3.selectbox("What to predict", list(TARGETS), format_func=TARGETS.get, key="pred_target")

    cfg = GRANULARITIES[granularity]
    c4, c5, c6 = st.columns(3)
    horizon = c4.slider(
        f"How far ahead ({cfg['unit']}s)", 1, cfg["max_horizon"], min(3, cfg["max_horizon"]),
        key=f"pred_horizon_{granularity}",
    )
    test_pct = c5.slider("Share of data kept for testing (%)", 10, 40, 20, step=5, key="pred_test_pct")
    use_weekday = c6.checkbox(
        "Include weekday pattern (daily only)", value=True,
        disabled=granularity != "Daily", key="pred_weekday",
    )

    if st.button("🚀 Train model & predict", type="primary"):
        try:
            st.session_state["result"] = run_forecast(
                db.get_sales(pred_pid), target=target, granularity=granularity,
                horizon=int(horizon), test_fraction=test_pct / 100,
                use_weekday=use_weekday, product_id=pred_pid,
                product_name=cnames[pred_pid],
            )
            st.session_state["saved_prediction_id"] = None
        except ModelError as exc:
            st.session_state.pop("result", None)
            st.error(str(exc))

    result = st.session_state.get("result")
    if result is None:
        st.info("Choose a product and period above, then press **Train model & predict**.")
        return

    st.markdown(
        f"""<div class="card"><h3>{result.product_id} — {result.product_name} · """
        f"""{result.target_label} ({result.granularity.lower()})</h3>
        <div class="hint">Trained on {result.n_train} periods, tested on the latest {result.n_test}.
        Trend: {result.trend_per_period:+,.2f} per {GRANULARITIES[result.granularity]['unit']}.</div>
        {ui.trust_verdict(result.r2)}</div>""",
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Avg. error (RMSE)", f"±{result.rmse:,.1f}", "typical miss on test data")
    m2.metric("MSE", f"{result.mse:,.1f}", "mean squared error")
    m3.metric("MAE", f"{result.mae:,.1f}", "average absolute miss")
    m4.metric("R² score", "n/a" if result.r2 is None else f"{result.r2:.3f}", "1.0 = perfect")
    for note in result.notes:
        st.info(note)

    st.plotly_chart(forecast_chart(result), width="stretch")
    st.caption("The red shaded band is the forecast ± RMSE — the range the model "
               "usually lands in. Hover any point for exact values.")

    t1, t2, t3 = st.tabs(["📅 Forecast", "🧪 Test: actual vs predicted", "💰 Forecast + estimated revenue"])
    with t1:
        fc = result.forecast.copy()
        fc.index = fc.index.strftime("%Y-%m-%d")
        fc.index.name = "period"
        st.dataframe(fc.round(2), width="stretch")
        if result.target == "quantity":
            total_qty = float(result.forecast["predicted"].sum())
            st.write(f"**Total predicted over {result.horizon} {cfg['unit']}(s): "
                     f"{total_qty:,.0f} units**")
    with t2:
        st.plotly_chart(actual_vs_predicted_chart(result), width="stretch")
        tt = result.test.copy()
        tt["error"] = tt["predicted"] - tt["actual"]
        tt.index = tt.index.strftime("%Y-%m-%d")
        tt.index.name = "period"
        st.dataframe(tt.round(2), width="stretch")
    with t3:
        if result.target == "quantity":
            rev = result.forecast_revenue.copy()
            rev.index = rev.index.strftime("%Y-%m-%d")
            rev.index.name = "period"
            st.dataframe(rev.round(2), width="stretch")
            st.write(f"Average unit price used: **{result.avg_unit_price:,.2f}** "
                     f"(total revenue ÷ total units for this product).")
            st.write(f"**Estimated total revenue: "
                     f"{float(rev['est_revenue'].sum()):,.2f}**")
        else:
            st.info("Revenue is already the target — the forecast above is the revenue forecast.")

    if st.session_state.get("saved_prediction_id"):
        st.success(f"Saved as prediction #{st.session_state['saved_prediction_id']}. "
                   "It is now in the prediction history and in cloud backups.")
    elif st.button("💾 Save this prediction"):
        try:
            st.session_state["saved_prediction_id"] = db.save_prediction(result.to_record())
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save the prediction: {exc}")

    st.divider()
    st.subheader("🗂 Prediction history")
    history = db.list_predictions()
    if history.empty:
        st.info("No saved predictions yet.")
    else:
        view = history.copy()
        for col in ("mse", "rmse", "mae", "r2"):
            view[col] = view[col].round(3)
        st.dataframe(view, hide_index=True, width="stretch")
        chosen = st.selectbox("Show forecast of prediction", history["prediction_id"].tolist(),
                              format_func=lambda x: f"#{x}")
        fc = db.get_prediction_forecast(chosen)
        if fc is not None:
            fc["predicted"] = fc["predicted"].round(2)
            st.dataframe(fc, hide_index=True, width="stretch")
        if st.button("🗑 Delete this prediction"):
            if db.delete_prediction(int(chosen)):
                st.success(f"Prediction #{int(chosen)} deleted.")
                st.rerun()
