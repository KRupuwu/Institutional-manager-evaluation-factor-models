"""Every dashboard page must render, and synthetic data must be disclosed."""

from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
ROOT = Path(__file__).resolve().parents[1]


def test_all_pages_render():
    app = testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
        shown = " ".join([e.value for e in app.error] + [c.value for c in app.caption])
        assert "Synthetic validation data" in shown or "Sources: Yahoo Finance" in shown
