"""
App smoke tests (Streamlit AppTest): the app must load and render without exceptions for a normal day,
24 Dec, Christmas Day, all three models, and every tab.
"""

import datetime
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent / "app.py")
MODELS = ["LightGBM", "Seasonal Naive", "AutoReg"]


@pytest.fixture()
def app():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception, f"App failed to load: {at.exception}"
    return at


def test_initial_load_and_tabs(app):
    assert [t.label for t in app.tabs] == ["Demand planner", "Model comparison", "Explanation validation"]
    html_blocks = " ".join(m.value for m in app.markdown)
    assert "Forecast for Tue 04 Dec 2012" in html_blocks
    assert "Tomorrow at a glance" not in html_blocks


@pytest.mark.parametrize("day", [datetime.date(2012, 12, 4), datetime.date(2012, 12, 24), datetime.date(2012, 12, 25)])
@pytest.mark.parametrize("model", MODELS)
def test_day_and_model_combinations(app, day, model):
    app.date_input[0].set_value(day).run()
    assert not app.exception, f"{day}: {app.exception}"
    app.selectbox[0].select(model).run()
    assert not app.exception, f"{day} / {model}: {app.exception}"


def test_glance_card_wording_on_christmas(app):
    app.date_input[0].set_value(datetime.date(2012, 12, 25)).run()
    html_blocks = " ".join(m.value for m in app.markdown)
    assert "Forecast for Tue 25 Dec 2012 (Christmas Day)" in html_blocks
    assert "Low confidence" in html_blocks
    assert "Expected rentals (demand estimate)" in html_blocks
    assert "Top 3 peak hours" in html_blocks
    assert "Check station stock before moving bikes." in html_blocks
    assert "Why this forecast" in html_blocks
    assert "How good is this model" in html_blocks
    lowered = html_blocks.lower()
    assert "rentals rentals" not in lowered
    assert "bikes to prepare" not in lowered and "bikes to stock" not in lowered and "bikes to rebalance" not in lowered


def test_comparison_tab_labels_the_offline_experiment(app):
    page = " ".join(
        [m.value for m in list(app.markdown) + list(app.warning) + list(app.caption) + list(app.success)]
    )
    assert "Simulated weather forecast, offline experiment" in page
    assert "Uses only information available at forecast time" in page


def test_validation_tab_filter(app):
    app.selectbox[1].select("2012-12-25").run()
    assert not app.exception
