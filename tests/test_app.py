"""Smoke test of the Streamlit UI using Streamlit's AppTest."""
import os
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture()
def at(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ui.db")  # config is already imported/cached
    monkeypatch.delenv("FIREBASE_CREDENTIALS", raising=False)
    import streamlit as st
    st.cache_resource.clear()
    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    assert not app.exception
    return app


def click(app, label):
    [b for b in app.button if b.label == label][0].click().run()
    assert not app.exception


def test_full_flow(at):
    assert any("No sales data yet" in i.value for i in at.info)
    click(at, "Load sample dataset")
    assert [m.value for m in at.metric][:2] == ["5", "3345"]
    assert any("Loaded 3345" in s.value for s in at.success)

    # predict (default: first product, weekly, quantity)
    click(at, "Train model & predict")
    metrics = {m.label: m.value for m in at.metric}
    assert "MSE" in metrics and "R² score" in metrics
    click(at, "Save this prediction")
    assert any("Saved as prediction #1" in s.value for s in at.success)

    # monthly + daily variants also run
    at.selectbox(key="pred_granularity").select("Monthly").run()
    click(at, "Train model & predict")
    at.selectbox(key="pred_granularity").select("Daily").run()
    click(at, "Train model & predict")
    assert not at.error


def test_manual_entry_and_validation(at):
    at.text_input[0].set_value("a/b")
    at.text_input[1].set_value("Bad")
    [b for b in at.button if b.label == "Save product"][0].click().run()
    assert any("Product ID may only contain" in e.value for e in at.error)
    at.text_input[0].set_value("p9")
    at.text_input[1].set_value("Pen")
    [b for b in at.button if b.label == "Save product"][0].click().run()
    assert any("Product 9" in s.value or "P9" in s.value for s in at.success)


def test_predict_with_no_history_shows_message(at):
    assert any("Add or import sales data first" in i.value for i in at.info)
