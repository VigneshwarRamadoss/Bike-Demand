"""
Consistency tests: every file the app reads must come from the SAME pipeline run and agree.

If any of these fail, re-run `python forecast_pipeline.py` to regenerate the files.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import forecast_pipeline as fp

ROOT = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def files():
    meta = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
    return {
        "meta": meta,
        "forecasts": pd.read_csv(ROOT / "forecasts.csv", parse_dates=["timestamp"]).set_index("timestamp"),
        "comparison": pd.read_csv(ROOT / "model_comparison.csv"),
        "validation": pd.read_csv(ROOT / "validation_comparison.csv"),
        "variants": pd.read_csv(ROOT / "weather_variant_comparison.csv"),
        "checks": pd.read_csv(ROOT / "counterfactual_validation.csv"),
        "explanations": json.loads((ROOT / "explanations.json").read_text(encoding="utf-8")),
    }


def test_files_are_untouched_since_the_run_that_made_them(files):
    """metadata.json stores a fingerprint of every other output file."""
    for name, expected in files["meta"]["artifacts"].items():
        assert fp.file_sha256(ROOT / name) == expected, f"{name} is stale or was edited after the pipeline run"
    assert set(files["meta"]["artifacts"]) == set(fp.ARTIFACT_FILES)


def test_model_comparison_matches_forecasts_csv(files):
    f = files["forecasts"]
    actual = f["Actual"]
    valid = actual.notna()
    assert int(valid.sum()) == files["meta"]["evaluated_hours"]
    assert len(f) == files["meta"]["forecast_days"] * 24
    for _, row in files["comparison"].iterrows():
        m = row["Model"]
        err = actual[valid] - f.loc[valid, m]
        assert np.isclose(np.abs(err).mean(), row["MAE"], atol=1e-6), f"{m} MAE"
        assert np.isclose(np.sqrt((err ** 2).mean()), row["RMSE"], atol=1e-6), f"{m} RMSE"
        inside = (actual[valid] >= f.loc[valid, f"{m}_low"]) & (actual[valid] <= f.loc[valid, f"{m}_high"])
        assert np.isclose(inside.mean() * 100, row["Band_coverage_pct"], atol=0.01), f"{m} coverage"


def test_metadata_matches_model_comparison(files):
    comp = files["comparison"].set_index("Model")
    for m, vals in files["meta"]["test_metrics"].items():
        assert np.isclose(vals["MAE"], comp.loc[m, "MAE"], atol=1e-3)
        assert np.isclose(vals["RMSE"], comp.loc[m, "RMSE"], atol=1e-3)
        assert np.isclose(vals["coverage_pct"], comp.loc[m, "Band_coverage_pct"], atol=0.01)
        assert vals["evaluated_hours"] == files["meta"]["evaluated_hours"]
    selected = comp.index[comp["Selected"]].tolist()
    assert selected == [files["meta"]["selected_model"]]
    assert files["validation"].iloc[0]["Model"] == files["meta"]["selected_model"]


def test_headline_row_in_variant_table_equals_model_comparison(files):
    """The headline numbers must be the forecast-time-only variant, identical to model_comparison.csv."""
    v = files["variants"]
    head = v[v["Role"] == "Headline"].set_index("Model")
    assert (head["Uses_only_forecast_time_information"] == "Yes").all()
    comp = files["comparison"].set_index("Model")
    for m in comp.index:
        assert np.isclose(head.loc[m, "Test_MAE"], comp.loc[m, "MAE"], atol=1e-9)
        assert np.isclose(head.loc[m, "Test_RMSE"], comp.loc[m, "RMSE"], atol=1e-9)
    offline = v[v["Role"] == "Offline experiment"]
    assert (offline["Uses_only_forecast_time_information"] == "No").all()
    assert "offline experiment" in offline["Variant"].iloc[0].lower()
    assert files["meta"]["headline_weather"]["uses_only_forecast_time_information"] is True
    assert files["meta"]["offline_experiment"]["uses_only_forecast_time_information"] is False


def test_explanations_match_forecasts(files):
    f = files["forecasts"]
    for day, per_model in files["explanations"].items():
        daily = f[f.index.normalize() == pd.Timestamp(day)]
        for m, exp in per_model.items():
            assert exp["summary"]["predicted"] == round(float(daily[m].sum())), f"{day} {m}"
            assert exp["band"]["low_total"] == round(float(daily[f"{m}_low"].sum()))
            assert exp["band"]["high_total"] == round(float(daily[f"{m}_high"].sum()))
            assert exp["band"]["low_total"] <= exp["summary"]["predicted"] <= exp["band"]["high_total"]


def test_counterfactual_summary_matches_csv(files):
    cf, meta = files["checks"], files["meta"]["counterfactual_summary"]
    assert meta["total_checks"] == len(cf)
    assert meta["supported_checks"] == int((cf["Result"] == "Supported").sum())
    assert set(meta["dates_tested"]) == set(cf["Date"])
    assert len(meta["dates_tested"]) >= 5 and "2012-12-25" in meta["dates_tested"]
    tested = cf["Tested reason"].str.lower()
    assert tested.str.contains("holiday").any() and tested.str.contains("weather").any()


def test_tuning_metadata_matches_tuning_files(files):
    t = pd.read_csv(ROOT / "tuning_results.csv")
    meta = files["meta"]["tuning"]
    assert meta["num_experiments"] == len(t)
    assert np.isclose(meta["tuned_mae"], t.iloc[0]["MAE"], atol=1e-3)
    orig = t[t["experiment"] == 1].iloc[0]["MAE"]
    assert np.isclose(meta["original_mae"], orig, atol=1e-3)


def test_test_period_is_unchanged(files):
    m = files["meta"]
    assert (m["test_start"], m["test_end"]) == ("2012-12-04", "2012-12-31")
    assert m["forecast_days"] == 28


def test_docs_quote_the_same_numbers_as_the_files(files):
    """Key headline numbers must appear (2 decimals) in the README, EXPLAINABILITY and CHANGES_REPORT."""
    comp = files["comparison"].set_index("Model")
    for doc in ["README.md", "CHANGES_REPORT.md", "EXPLAINABILITY.md"]:
        text = (ROOT / doc).read_text(encoding="utf-8")
        if doc == "EXPLAINABILITY.md":
            wanted = [f"{comp.loc['LightGBM', 'Band_coverage_pct']:.2f}"]
        else:
            wanted = []
            for m in comp.index:
                wanted += [f"{comp.loc[m, 'MAE']:.2f}", f"{comp.loc[m, 'RMSE']:.2f}",
                           f"{comp.loc[m, 'Band_coverage_pct']:.2f}"]
        for w in wanted:
            assert w in text, f"{doc} does not contain {w}"


def test_autoreg_hand_calculation_matches_statsmodels():
    """Our manual AutoReg forecast (with holiday inputs) equals statsmodels' own forecast."""
    c = fp.prepare_context()
    w = fp.build_weather_inputs(c)["persistence"]
    model = fp.fit_autoreg(c["test_start"], c["rentals"], c["daily_cal"], fp.ALLOWED_LAGS, w)
    hours = pd.date_range(c["test_start"], periods=24, freq="h")
    exog = fp.make_ar_exog(hours, c["daily_cal"], w)
    official = np.maximum(model.forecast(steps=24, exog=exog).to_numpy(), 0)
    ours = fp.forecast_autoreg(c["test_start"], model, c["rentals"], c["daily_cal"], w).to_numpy()
    assert np.allclose(official, ours)
