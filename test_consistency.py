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
        "holidays": pd.read_csv(ROOT / "holiday_evaluation.csv"),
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
        assert np.isclose(inside.mean() * 100, row["Band_coverage_pct"], atol=0.01), f"{m} hourly coverage"


def test_metadata_matches_model_comparison(files):
    comp = files["comparison"].set_index("Model")
    for m, vals in files["meta"]["test_metrics"].items():
        assert np.isclose(vals["MAE"], comp.loc[m, "MAE"], atol=1e-3)
        assert np.isclose(vals["RMSE"], comp.loc[m, "RMSE"], atol=1e-3)
        assert np.isclose(vals["coverage_pct"], comp.loc[m, "Band_coverage_pct"], atol=0.01)
        assert np.isclose(vals["daily_coverage_pct"], comp.loc[m, "Daily_band_coverage_pct"], atol=0.01)
        assert vals["evaluated_hours"] == files["meta"]["evaluated_hours"]
    selected = comp.index[comp["Selected"]].tolist()
    assert selected == [files["meta"]["selected_model"]]
    assert files["validation"].iloc[0]["Model"] == files["meta"]["selected_model"]


def test_headline_row_in_variant_table_equals_model_comparison(files):
    """The headline numbers must be the calendar-only forecast-time variant, identical to model_comparison.csv."""
    v = files["variants"]
    head = v[v["Role"] == "Headline"].set_index("Model")
    assert (head["Uses_only_forecast_time_information"] == "Yes").all()
    assert "calendar and holidays only" in head["Variant"].iloc[0].lower()
    comp = files["comparison"].set_index("Model")
    for m in comp.index:
        assert np.isclose(head.loc[m, "Test_MAE"], comp.loc[m, "MAE"], atol=1e-9)
        assert np.isclose(head.loc[m, "Test_RMSE"], comp.loc[m, "RMSE"], atol=1e-9)
    offline = v[v["Role"] == "Offline experiment"]
    assert (offline["Uses_only_forecast_time_information"] == "No").all()
    assert "offline experiment" in offline["Variant"].iloc[0].lower()
    assert files["meta"]["headline_weather"]["uses_only_forecast_time_information"] is True
    assert files["meta"]["offline_experiment"]["uses_only_forecast_time_information"] is False


def test_explanations_match_forecasts_and_use_daily_residual_bands(files):
    f = files["forecasts"]
    not_summed_count = 0
    for day, per_model in files["explanations"].items():
        daily = f[f.index.normalize() == pd.Timestamp(day)]
        for m, exp in per_model.items():
            assert exp["summary"]["predicted"] == round(float(daily[m].sum())), f"{day} {m}"
            assert exp["band"]["low_total"] <= exp["summary"]["predicted"] <= exp["band"]["high_total"]
            if exp["band"]["low_total"] != round(float(daily[f"{m}_low"].sum())):
                not_summed_count += 1
    assert not_summed_count > 0, "Daily ranges should come from day-total residuals, not summed hourly bounds"


def test_holiday_evaluation_means_match_metadata_and_docs(files):
    hol = files["holidays"]
    hf = files["meta"]["holiday_fix"]
    before_mean = round(float(hol["Before_MAE"].mean()), 2)
    after_mean = round(float(hol["After_MAE"].mean()), 2)
    assert np.isclose(before_mean, hf["pretest_holiday_before_mae"], atol=0.01)
    assert np.isclose(after_mean, hf["pretest_holiday_after_mae"], atol=0.01)
    for doc in ["README.md", "CHANGES_REPORT.md"]:
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert f"{before_mean:.2f}" in text, f"{doc} missing holiday before MAE {before_mean:.2f}"
        assert f"{after_mean:.2f}" in text, f"{doc} missing holiday after MAE {after_mean:.2f}"


def test_counterfactual_summary_matches_csv(files):
    cf, meta = files["checks"], files["meta"]["counterfactual_summary"]
    total = len(cf)
    supported = int((cf["Result"] == "Supported").sum())
    assert meta["total_checks"] == total
    assert meta["supported_checks"] == supported
    assert set(meta["dates_tested"]) == set(cf["Date"])
    assert len(meta["dates_tested"]) >= 5 and "2012-12-25" in meta["dates_tested"]
    tested = cf["Tested reason"].str.lower()
    assert tested.str.contains("holiday").any()

    # Every doc must quote the same counterfactual count derived from the generated files
    slash_str = f"{supported} / {total}"
    of_str = f"{supported} of {total}"
    for doc in ["README.md", "DEMO_SCRIPT.md"]:
        assert slash_str in (ROOT / doc).read_text(encoding="utf-8"), f"{doc} missing {slash_str}"
    for doc in ["EXPLAINABILITY.md", "CHANGES_REPORT.md"]:
        assert of_str in (ROOT / doc).read_text(encoding="utf-8"), f"{doc} missing {of_str}"


def test_notebook_local_and_colab_imports():
    import ast
    nb = json.loads((ROOT / "Bike_Demand_Forecasting.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert "from IPython.display import display" in code_cells[0]
    joined = "\n".join(code_cells)
    assert "except ImportError:" in joined
    for i, src in enumerate(code_cells):
        ast.parse(src)


def test_tuning_metadata_matches_tuning_files(files):
    t = pd.read_csv(ROOT / "tuning_results.csv")
    ts = pd.read_csv(ROOT / "tuning_summary.csv")
    meta = files["meta"]["tuning"]
    assert meta["num_experiments"] == len(t)
    assert np.isclose(meta["tuned_mae"], t.iloc[0]["MAE"], atol=1e-3)
    orig = t[t["experiment"] == 1].iloc[0]["MAE"]
    assert np.isclose(meta["original_mae"], orig, atol=1e-3)
    assert "Note" in ts.columns
    assert ts["Setting"].str.contains(f"Exp {meta['best_experiment']}").any()


def test_test_period_is_unchanged(files):
    m = files["meta"]
    assert (m["test_start"], m["test_end"]) == ("2012-12-04", "2012-12-31")
    assert m["forecast_days"] == 28


def test_docs_quote_the_same_numbers_as_the_files(files):
    """Key headline numbers must appear (2 decimals) in README, EXPLAINABILITY, CHANGES_REPORT and DEMO_SCRIPT."""
    comp = files["comparison"].set_index("Model")
    val = files["validation"].set_index("Model")
    exp = files["explanations"]
    cf = files["checks"]
    meta = files["meta"]

    for doc in ["README.md", "CHANGES_REPORT.md", "EXPLAINABILITY.md"]:
        text = (ROOT / doc).read_text(encoding="utf-8")
        if doc == "EXPLAINABILITY.md":
            wanted = [
                f"{comp.loc['LightGBM', 'Band_coverage_pct']:.2f}",
                f"{comp.loc['LightGBM', 'Daily_band_coverage_pct']:.2f}",
            ]
        else:
            wanted = []
            for m in comp.index:
                wanted += [
                    f"{comp.loc[m, 'MAE']:.2f}",
                    f"{comp.loc[m, 'RMSE']:.2f}",
                    f"{comp.loc[m, 'Band_coverage_pct']:.2f}",
                    f"{comp.loc[m, 'Daily_band_coverage_pct']:.2f}",
                ]
        for w in wanted:
            assert w in text, f"{doc} does not contain {w}"

    # Verify every key metric and cited counterfactual in DEMO_SCRIPT.md matches generated files
    demo = (ROOT / "DEMO_SCRIPT.md").read_text(encoding="utf-8")
    d04 = exp["2012-12-04"]["LightGBM"]
    d24 = exp["2012-12-24"]["LightGBM"]
    d25 = exp["2012-12-25"]["LightGBM"]
    demo_wanted = [
        f"{d04['summary']['predicted']:,}",
        f"{d04['band']['low_total']:,}",
        f"{d04['band']['high_total']:,}",
        f"{d24['summary']['predicted']:,}",
        f"{d25['summary']['predicted']:,}",
        f"{d25['band']['high_total']:,}",
        f"{comp.loc['LightGBM', 'MAE']:.2f}",
        f"{comp.loc['LightGBM', 'RMSE']:.2f}",
        f"{comp.loc['LightGBM', 'Daily_band_coverage_pct']:.2f}",
        f"{comp.loc['Seasonal Naive', 'MAE']:.2f}",
        f"{comp.loc['AutoReg', 'MAE']:.2f}",
        f"{val.loc['LightGBM', 'MAE']:.2f}",
        f"{meta['counterfactual_summary']['supported_checks']} / {meta['counterfactual_summary']['total_checks']}",
    ]
    for w in demo_wanted:
        assert w in demo, f"DEMO_SCRIPT.md missing {w}"

    # Confirm the counterfactual scopes cited in DEMO_SCRIPT.md exist in counterfactual_validation.csv
    row_04 = cf[(cf["Date"] == "2012-12-04") & (cf["Model"] == "LightGBM") & (cf["Scope"] == "17:00")]
    assert len(row_04) == 1
    assert f"{row_04.iloc[0]['Original forecast']:.2f}" in demo
    row_25 = cf[(cf["Date"] == "2012-12-25") & (cf["Model"] == "LightGBM") & (cf["Scope"] == "Daily total") & (cf["Tested reason"] == "Holiday effects")]
    assert len(row_25) == 1
    assert f"{row_25.iloc[0]['Original forecast']:,.2f}" in demo


def test_autoreg_hand_calculation_matches_statsmodels():
    """Our manual AutoReg forecast (calendar + holiday inputs) equals statsmodels' own forecast."""
    c = fp.prepare_context()
    model = fp.fit_autoreg(c["test_start"], c["rentals"], c["daily_cal"], fp.ALLOWED_LAGS, None)
    hours = pd.date_range(c["test_start"], periods=24, freq="h")
    exog = fp.make_ar_exog(hours, c["daily_cal"], None)
    official = np.maximum(model.forecast(steps=24, exog=exog).to_numpy(), 0)
    ours = fp.forecast_autoreg(c["test_start"], model, c["rentals"], c["daily_cal"], None).to_numpy()
    assert np.allclose(official, ours)
