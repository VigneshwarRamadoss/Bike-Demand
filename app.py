import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Bike Demand Planner",
    layout="wide",
)


@st.cache_data
def load_data():
    forecasts = pd.read_csv(
        ROOT / "forecasts.csv",
        parse_dates=["timestamp"],
    ).set_index("timestamp")

    comparison = pd.read_csv(ROOT / "model_comparison.csv")
    tuning = pd.read_csv(ROOT / "tuning_results.csv")
    tuning_summary = pd.read_csv(ROOT / "tuning_summary.csv")
    validation = pd.read_csv(ROOT / "validation_comparison.csv")
    checks = pd.read_csv(ROOT / "counterfactual_validation.csv")
    variants = pd.read_csv(ROOT / "weather_variant_comparison.csv")

    with open(ROOT / "explanations.json", encoding="utf-8") as f:
        explanations = json.load(f)

    with open(ROOT / "metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    return (
        forecasts,
        comparison,
        tuning,
        tuning_summary,
        validation,
        checks,
        variants,
        explanations,
        metadata,
    )


(
    forecasts,
    comparison,
    tuning,
    tuning_summary,
    validation,
    checks,
    variants,
    explanations,
    metadata,
) = load_data()

NOMINAL = int(metadata["prediction_bands"]["nominal_coverage_pct"])
HEADLINE = metadata["headline_weather"]
OFFLINE = metadata["offline_experiment"]
N_HOURS = metadata["evaluated_hours"]
N_DAYS = metadata["forecast_days"]

st.title("Bike-Share Demand Planner")
st.caption(
    "Hourly rental demand estimates with holiday-aware predictions, uncertainty ranges, "
    "and plain-language explanations."
)

# Date and model selection
left, right = st.columns(2)
with left:
    day = st.date_input(
        "Forecast date",
        value=pd.Timestamp(metadata["test_start"]).date(),
        min_value=pd.Timestamp(metadata["test_start"]).date(),
        max_value=pd.Timestamp(metadata["test_end"]).date(),
    )

with right:
    models = ["LightGBM", "Seasonal Naive", "AutoReg"]
    model = st.selectbox(
        "Forecasting model",
        models,
        index=models.index(metadata["selected_model"]),
    )

forecast_tab, comparison_tab, validation_tab = st.tabs([
    "Demand planner",
    "Model comparison",
    "Explanation validation",
])


def show_reasons(reasons, weekday_name: str):
    if not reasons:
        st.write(f"Close to a typical {weekday_name}.")
        return
    for reason in reasons:
        value = int(reason["value"])
        if value > 0:
            effect = f":green[↑ +{value:,} rentals]"
            phrase = f"about {value:,} more rentals than a typical {weekday_name}"
        elif value < 0:
            effect = f":red[↓ −{abs(value):,} rentals]"
            phrase = f"about {abs(value):,} fewer rentals than a typical {weekday_name}"
        else:
            effect = "0"
            phrase = f"no change vs a typical {weekday_name}"
        st.markdown(f"- **{reason['label']}**: {effect} ({phrase})")


def format_difference(value: int, weekday_name: str) -> str:
    if value > 0:
        return f"{value:,} rentals above a typical {weekday_name}"
    if value < 0:
        return f"{abs(value):,} rentals below a typical {weekday_name}"
    return f"about the same as a typical {weekday_name}"


with forecast_tab:
    selected_day = pd.Timestamp(day)
    daily = forecasts[forecasts.index.normalize() == selected_day].copy()
    metrics = comparison[comparison["Model"] == model].iloc[0]
    explanation = explanations[str(day)][model]
    summary = explanation["summary"]
    band = explanation["band"]
    peaks = pd.DataFrame(explanation["compact_peaks"])
    weekday_name = explanation["weekday"]
    day_label = explanation["day_label"]
    confidence = explanation["confidence"]
    busy_level = explanation["busy_level"]
    pct_vs_typical = explanation["pct_vs_typical"]
    cov_info = metadata["prediction_bands"]["coverage_by_model"][model]

    peak_hours_list = [p["Hour"] for p in explanation["compact_peaks"]]
    peak_hours_str = ", ".join(peak_hours_list)
    earliest_peak = min(peak_hours_list)
    prep_time = pd.Timestamp(f"{day} {earliest_peak}") - pd.Timedelta(hours=1)

    # 1. One clear summary at the top
    title_day = (
        f"{selected_day:%a %d %b %Y} ({day_label})"
        if day_label != weekday_name
        else f"{selected_day:%a %d %b %Y}"
    )
    pct_text = (
        f"{abs(pct_vs_typical):.0f}% {'above' if pct_vs_typical >= 0 else 'below'} a typical {weekday_name}"
    )
    headline = (
        f"**Tomorrow ({title_day}):** **{busy_level}** ({pct_text}) · "
        f"**Peak hours:** {peak_hours_str} · "
        f"**Expected rentals (demand estimate):** about {summary['predicted']:,} "
        f"({NOMINAL}% range: {band['low_total']:,}–{band['high_total']:,}) · "
        f"**Confidence:** {confidence}"
    )
    action_line = (
        f"Demand is expected to start building at **{earliest_peak}**; "
        f"a good time to review the situation is around **{prep_time:%d %b, %H:%M}**. "
        f"Weather input used: {explanation['weather_summary']} "
        f"(yesterday's last observation carried forward, not a forecast). "
        f"The {NOMINAL}% range is **{band['width_total']:,} rentals wide** over the day "
        f"(on average **{band['avg_hourly_width']:.0f} rentals per hour**)."
    )

    if confidence == "Low":
        st.warning(headline + "\n\n" + action_line)
    elif confidence == "Medium":
        st.info(headline + "\n\n" + action_line)
    else:
        st.success(headline + "\n\n" + action_line)

    st.caption(
        "This is a demand estimate: the dataset has hourly rental totals only, not station inventory, "
        "so it does not say how many bikes to stock or move."
    )
    st.caption(
        f"Historical evaluation ({metadata['test_start']} to {metadata['test_end']}). Forecasts use only "
        "information available before midnight of the selected day: calendar and holiday flags, rentals "
        f"at least 24 hours old, and **{HEADLINE['label'].replace(' (headline)', '').lower()}**. "
        "Actual rentals are shown only for retrospective comparison."
    )

    # 2. Key numbers
    a, b, c = st.columns(3)
    a.metric(
        "Expected rentals (demand estimate)",
        f"{summary['predicted']:,}",
        delta=f"{summary['difference']:+,} vs typical {weekday_name}",
    )
    b.metric(
        f"{NOMINAL}% daily range (10th–90th percentile)",
        f"{band['low_total']:,}–{band['high_total']:,}",
        delta=f"Width: {band['width_total']:,}",
        delta_color="off",
    )
    c.metric(
        "Peak hourly demand",
        f"{daily[model].max():,.0f}",
        delta=f"Peak at {peaks.iloc[0]['Hour']}",
        delta_color="off",
    )

    d, e, f_ = st.columns(3)
    d.metric(f"MAE, all {N_DAYS} test days ({model})", f"{metrics['MAE']:.2f}")
    e.metric(f"RMSE, all {N_DAYS} test days ({model})", f"{metrics['RMSE']:.2f}")
    f_.metric(
        f"Range coverage, all {N_DAYS} test days",
        f"{cov_info['coverage_pct']:.1f}%",
        delta=f"{cov_info['covered_hours']}/{cov_info['evaluated_hours']} hours inside",
        delta_color="off",
    )

    if explanation["warnings"]:
        with st.expander(
            f"Caution details ({len(explanation['warnings'])} notices)",
            expanded=(confidence == "Low"),
        ):
            for warning in explanation["warnings"]:
                st.write("• " + warning)

    # 3. Hourly chart with shaded prediction range
    st.subheader(f"Hourly demand forecast and {NOMINAL}% prediction range")

    chart_df = pd.DataFrame({
        "Hour": daily.index.strftime("%H:%M"),
        "Predicted": daily[model].to_numpy(),
        "Low": daily[f"{model}_low"].to_numpy(),
        "High": daily[f"{model}_high"].to_numpy(),
        "Actual": daily["Actual"].to_numpy(),
    })

    band_layer = (
        alt.Chart(chart_df)
        .mark_area(opacity=0.22, color="#1f77b4")
        .encode(
            x=alt.X("Hour:O", title="Hour of day", sort=list(chart_df["Hour"])),
            y=alt.Y("Low:Q", title="Hourly bike rentals"),
            y2="High:Q",
            tooltip=[
                alt.Tooltip("Hour:O", title="Hour"),
                alt.Tooltip("Low:Q", title="10th percentile", format=",.0f"),
                alt.Tooltip("Predicted:Q", title="Predicted", format=",.0f"),
                alt.Tooltip("High:Q", title="90th percentile", format=",.0f"),
                alt.Tooltip("Actual:Q", title="Actual", format=",.0f"),
            ],
        )
    )

    lines_df = chart_df.melt(
        id_vars=["Hour"],
        value_vars=["Predicted", "Actual"],
        var_name="Series",
        value_name="Rentals",
    )
    line_layer = (
        alt.Chart(lines_df)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("Hour:O", sort=list(chart_df["Hour"])),
            y=alt.Y("Rentals:Q"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=["Predicted", "Actual"], range=["#1f77b4", "#e45756"]),
                legend=alt.Legend(title="Series", orient="top"),
            ),
            strokeDash=alt.StrokeDash(
                "Series:N",
                scale=alt.Scale(domain=["Predicted", "Actual"], range=[[1, 0], [5, 4]]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Hour:O", title="Hour"),
                alt.Tooltip("Series:N", title="Series"),
                alt.Tooltip("Rentals:Q", title="Rentals", format=",.0f"),
            ],
        )
    )

    st.altair_chart((band_layer + line_layer).properties(height=360), width="stretch")

    st.caption(
        f"The shaded band is the 10th–90th percentile range (target {NOMINAL}% coverage). Across the "
        f"{cov_info['evaluated_hours']} observed hours of the full {N_DAYS}-day test period, actual rentals "
        f"fell inside the {model} band **{cov_info['coverage_pct']:.1f}%** of the time "
        f"({cov_info['covered_hours']}/{cov_info['evaluated_hours']} hours)."
    )
    if daily["Actual"].isna().any():
        st.caption("Note: one or more actual hourly observations are missing in the dataset on this date.")

    # 4. Peak hours
    st.subheader("Top three peak hours")
    peaks_display = peaks.copy()
    peaks_display[f"{NOMINAL}% Range"] = peaks_display.apply(
        lambda r: f"{r['Low']:,}–{r['High']:,}", axis=1
    )
    st.dataframe(
        peaks_display[["Hour", "Predicted", f"{NOMINAL}% Range", "Typical"]],
        hide_index=True,
        width="stretch",
    )

    # 5. Why this day
    st.subheader("Why this day's demand?")
    st.markdown(
        f"**This day's forecast is {format_difference(summary['difference'], weekday_name)}.**"
    )
    st.write(
        f"Expected: **{summary['predicted']:,}** rentals ({NOMINAL}% range: "
        f"{band['low_total']:,}–{band['high_total']:,}). "
        f"Typical {weekday_name}: **{summary['typical']:,}** rentals."
    )
    st.caption("Main model-driven contributions compared with four comparable regular days:")
    show_reasons(summary["reasons"], weekday_name)
    st.caption(explanation["limitation"])

    if model == "Seasonal Naive" and explanation.get("fallback_hours", 0):
        st.caption(f"{explanation['fallback_hours']} hours used older matching historical observations.")

    with st.expander("Comparable reference days"):
        st.write(", ".join(explanation["reference_days"]))
        st.caption(
            "The reference is the average forecast across four earlier non-holiday, non-holiday-week days "
            "with the same weekday."
        )

    # 6. Peak-hour explanations
    st.subheader("Why these peak hours?")
    for peak in explanation["compact_peaks"]:
        with st.expander(
            f"{peak['Hour']} — {peak['Predicted']:,} rentals "
            f"({NOMINAL}% range: {peak['Low']:,}–{peak['High']:,})"
        ):
            st.write(f"Typical {weekday_name} at {peak['Hour']}: **{peak['Typical']:,}** rentals.")
            st.markdown(f"**{format_difference(peak['Difference'], weekday_name)}**")
            show_reasons(peak["reasons"], weekday_name)
            if "source" in peak:
                st.write("Copied from actual demand on " + peak["source"])


with comparison_tab:
    st.header("Model performance")

    selected_name = metadata["selected_model"]
    sel_row = comparison[comparison["Model"] == selected_name].iloc[0]

    st.success(
        f"Selected model: {selected_name} (chosen on pre-test validation data only). "
        f"Headline weather input: {HEADLINE['label'].replace(' (headline)', '')} "
        "— uses only information available at forecast time."
    )

    st.subheader(f"Headline results — held-out test, {metadata['test_start']} to {metadata['test_end']}")
    st.caption(
        f"All {N_DAYS} test days, {N_HOURS} observed hours. These numbers use only information available "
        "at forecast time (calendar and holiday flags, rentals at least 24 hours old, and yesterday's "
        "last observed weather carried forward)."
    )
    st.dataframe(comparison.round(4), hide_index=True, width="stretch")

    c1, c2, c3 = st.columns(3)
    c1.metric("Complete CPU evaluation time (all 3 models)", f"{metadata['cpu_runtime']:.2f} s")
    c2.metric(
        f"{selected_name} MAE reduction vs baseline",
        f"{sel_row['MAE_improvement_pct']:.2f}%",
    )
    c3.metric(
        f"{selected_name} {NOMINAL}% range coverage",
        f"{sel_row['Band_coverage_pct']:.2f}%",
    )

    st.write(
        f"{selected_name} had the lowest validation error and is the selected model "
        f"(test MAE {sel_row['MAE']:.2f}, RMSE {sel_row['RMSE']:.2f}, "
        f"{sel_row['MAE_improvement_pct']:.2f}% below Seasonal Naive across {N_HOURS} observed test hours)."
    )

    # ---- Weather versions side by side (offline experiment kept separate) ----
    st.subheader("Weather input versions, side by side")
    st.caption(
        "Only the first table uses information that is available at forecast time. The second table is an "
        "offline experiment and is never used for headline results."
    )

    show_cols = [
        "Model", "Validation_MAE", "Validation_RMSE", "Test_MAE", "Test_RMSE",
        "Band_coverage_pct", "Pred_24Dec", "Pred_25Dec",
    ]
    rename = {
        "Validation_MAE": "Validation MAE", "Validation_RMSE": "Validation RMSE",
        "Test_MAE": "Test MAE", "Test_RMSE": "Test RMSE",
        "Band_coverage_pct": "Range coverage %",
        "Pred_24Dec": "Forecast 24 Dec", "Pred_25Dec": "Forecast 25 Dec",
    }

    st.markdown("**A. Uses only information available at forecast time**")
    fc_only = variants[variants["Uses_only_forecast_time_information"] == "Yes"]
    for label in fc_only["Variant"].unique():
        st.markdown(f"*{label}*")
        st.dataframe(
            fc_only[fc_only["Variant"] == label][show_cols].rename(columns=rename).round(2),
            hide_index=True,
            width="stretch",
        )

    st.markdown("**B. Simulated weather forecast, offline experiment (NOT available at forecast time)**")
    offline_rows = variants[variants["Uses_only_forecast_time_information"] == "No"]
    st.dataframe(
        offline_rows[show_cols].rename(columns=rename).round(2),
        hide_index=True,
        width="stretch",
    )
    noise = OFFLINE["noise_spec"]
    st.warning(
        "**Simulated weather forecast, offline experiment.** It starts from the TRUE weather of the "
        f"forecast day and adds seeded random noise (seed {noise['seed']}; temperature SD {noise['temp_sd_norm']}, "
        f"humidity SD {noise['hum_sd_norm']}, wind speed SD {noise['windspeed_sd_norm']}, sky category "
        f"correct {int(noise['weathersit_exact_prob'] * 100)}% of the time, on the dataset's 0–1 scales). "
        "A real operator would not have the true weather in advance, so these results show what a good "
        "weather forecast could add, not what this system achieves today."
    )
    st.caption(
        "Forecast 24 Dec / 25 Dec columns are the 24-hour predicted totals; actual rentals were "
        "920 and 1,013 (23 of 24 hours observed on each day)."
    )

    st.subheader(f"Validation results ({metadata['val_start']} to {metadata['val_end']})")
    st.dataframe(validation.round(4), hide_index=True, width="stretch")

    st.subheader("What tuning changed (validation period only)")
    st.dataframe(tuning_summary.round(2), hide_index=True, width="stretch")
    st.caption("Each row changes one setting relative to the original configuration (experiment 1).")

    t_meta = metadata["tuning"]
    x, y, z = st.columns(3)
    x.metric("Original validation MAE", f"{t_meta['original_mae']:.2f}")
    y.metric("Tuned validation MAE", f"{t_meta['tuned_mae']:.2f}")
    reduction = t_meta["error_reduction_pct"]
    z.metric(
        "Validation error reduction",
        f"{reduction:.2f}%",
        delta="No setting beat the original" if reduction <= 0 else None,
        delta_color="off",
    )

    lags_str = ", ".join(str(lg) for lg in t_meta["best_lags"])
    st.write(
        f"**Selected settings:** {t_meta['best_num_leaves']} leaves, "
        f"{t_meta['best_learning_rate']:.2f} learning rate, "
        f"max depth {t_meta['best_max_depth']}, and lags [{lags_str}] hours."
    )
    if reduction <= 0:
        st.caption(
            "With forecast-time-only inputs, validation tuning found no setting better than the original one, "
            "so the original settings were kept (tuning did not help)."
        )

    with st.expander(f"View all {t_meta['num_experiments']} tuning experiments"):
        st.dataframe(tuning.round(4), hide_index=True, width="stretch")


with validation_tab:
    st.header("Counterfactual explanation validation")

    cf_meta = metadata["counterfactual_summary"]
    dates_str = ", ".join(cf_meta["dates_tested"])
    st.write(
        "Model inputs (holiday flags, previous-day weather, or historical demand lags) were replaced with "
        "comparable regular-day values and the trained models were run again, to check that the forecast "
        "moves in the direction the explanation claims."
    )
    st.caption(
        f"Tested on {len(cf_meta['dates_tested'])} dates ({dates_str}), including regular weekdays, "
        "weekends, Christmas Eve, Christmas Day and the day after Christmas."
    )

    date_filter = st.selectbox(
        "Filter by tested date",
        ["All tested dates"] + cf_meta["dates_tested"],
    )
    display_checks = (
        checks if date_filter == "All tested dates" else checks[checks["Date"] == date_filter]
    )

    st.dataframe(display_checks.round(2), hide_index=True, width="stretch")

    supported = int((display_checks["Result"] == "Supported").sum())
    st.metric("Supported directions", f"{supported} / {len(display_checks)}")

    st.caption(
        f"Across all {cf_meta['total_checks']} checks, {cf_meta['supported_checks']} supported the stated "
        "direction. These tests show the explanations match what the model does; attribution sizes and "
        "counterfactual shifts can differ, and neither proves real-world causation."
    )
