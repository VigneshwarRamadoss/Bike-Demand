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
    explanations,
    metadata,
) = load_data()

st.title("Bike-Share Demand Planner")
st.caption(
    "Hourly demand forecasts with holiday and weather-aware predictions, "
    "uncertainty ranges, and plain-language explanations."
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

    peak_hours_list = [p["Hour"] for p in explanation["compact_peaks"]]
    peak_hours_str = ", ".join(peak_hours_list)
    earliest_peak = min(peak_hours_list)
    prep_time = pd.Timestamp(f"{day} {earliest_peak}") - pd.Timedelta(hours=1)

    # 1. Clear top-of-app operator summary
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
        f"**Prepare for:** ~{summary['predicted']:,} rentals "
        f"(80% range: {band['low_total']:,}–{band['high_total']:,}) · "
        f"**Confidence:** {confidence}"
    )
    action_line = (
        f"Review station inventories by **{prep_time:%d %b, %H:%M}** (1 hour before the first peak at {earliest_peak}). "
        f"Simulated forecast weather: {explanation['weather_summary']}. "
        f"Uncertainty span on this day is **±{band['width_total'] // 2:,} rentals/day** "
        f"(average hourly range width: **{band['avg_hourly_width']:.0f} rentals/hour**)."
    )

    if confidence == "Low":
        st.warning(headline + "\n\n" + action_line)
    elif confidence == "Medium":
        st.info(headline + "\n\n" + action_line)
    else:
        st.success(headline + "\n\n" + action_line)

    st.caption(
        "Historical evaluation (4–31 Dec 2012). Forecasts use only information available before midnight "
        "of the selected day. Weather inputs use a simulated 24-hour forecast (true weather plus seeded "
        "forecast error noise) because the dataset has no archived historical forecasts. Actual rentals "
        "are shown only for retrospective comparison."
    )

    # 2. Key metrics row
    cov_info = metadata["prediction_bands"]["coverage_by_model"][model]
    a, b, c, d = st.columns(4)
    a.metric(
        "Expected daily rentals",
        f"{summary['predicted']:,}",
        delta=f"{summary['difference']:+,} vs typical {weekday_name}",
    )
    b.metric(
        "80% daily range (10th–90th)",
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
    d.metric(
        f"Test MAE ({model})",
        f"{metrics['MAE']:.2f}",
        delta=f"80% band coverage: {cov_info['coverage_pct']:.1f}%",
        delta_color="off",
    )

    # Warnings (if any)
    if explanation["warnings"]:
        with st.expander(f"Caution details ({len(explanation['warnings'])} notices)", expanded=(confidence == "Low")):
            for warning in explanation["warnings"]:
                st.write("• " + warning)

    # 3. Hourly demand chart with shaded 10th-90th percentile prediction band
    st.subheader("Hourly demand forecast & 80% prediction range")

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
                alt.Tooltip("Low:Q", title="10th pct (Low)", format=",.0f"),
                alt.Tooltip("Predicted:Q", title="Predicted", format=",.0f"),
                alt.Tooltip("High:Q", title="90th pct (High)", format=",.0f"),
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
                scale=alt.Scale(
                    domain=["Predicted", "Actual"],
                    range=["#1f77b4", "#e45756"],
                ),
                legend=alt.Legend(title="Series", orient="top"),
            ),
            strokeDash=alt.StrokeDash(
                "Series:N",
                scale=alt.Scale(
                    domain=["Predicted", "Actual"],
                    range=[[1, 0], [5, 4]],
                ),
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
        f"Shaded band shows the 10th–90th percentile prediction range (target 80% coverage). "
        f"Across the {cov_info['evaluated_hours']} observed test hours, actual rentals fell inside the "
        f"{model} band **{cov_info['coverage_pct']:.1f}%** of the time "
        f"({cov_info['covered_hours']}/{cov_info['evaluated_hours']} hours)."
    )
    if daily["Actual"].isna().any():
        st.caption("Note: One or more actual hourly observations are missing in the UCI dataset on this date.")

    # 4. Top three peak hours
    st.subheader("Top three peak hours")
    peaks_display = peaks.copy()
    peaks_display["80% Range"] = peaks_display.apply(
        lambda r: f"{r['Low']:,}–{r['High']:,}", axis=1
    )
    st.dataframe(
        peaks_display[["Hour", "Predicted", "80% Range", "Typical"]],
        hide_index=True,
        width="stretch",
    )

    # 5. Day-level explanation
    st.subheader("Why this day's demand?")
    st.markdown(
        f"**This day's forecast is {format_difference(summary['difference'], weekday_name)}.**"
    )
    st.write(
        f"Expected: **{summary['predicted']:,}** rentals (80% range: {band['low_total']:,}–{band['high_total']:,}). "
        f"Typical {weekday_name}: **{summary['typical']:,}** rentals."
    )
    st.caption("Main model-driven contributions compared with four comparable regular days:")
    show_reasons(summary["reasons"], weekday_name)
    st.caption(explanation["limitation"])

    if model == "Seasonal Naive" and explanation.get("fallback_hours", 0):
        st.caption(
            f"{explanation['fallback_hours']} hours used older matching historical observations."
        )

    with st.expander("Comparable reference days"):
        st.write(", ".join(explanation["reference_days"]))
        st.caption(
            "Reference is the average forecast across four earlier non-holiday, non-holiday-week days "
            "with the same weekday."
        )

    # 6. Peak-hour explanations
    st.subheader("Why these peak hours?")
    for peak in explanation["compact_peaks"]:
        with st.expander(
            f"{peak['Hour']} — {peak['Predicted']:,} rentals (80% range: {peak['Low']:,}–{peak['High']:,})"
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
    ar_row = comparison[comparison["Model"] == "AutoReg"].iloc[0]

    st.success(f"Selected model: {selected_name} (selected strictly on pre-test validation data)")

    st.subheader("Held-out test results (4–31 Dec 2012)")
    st.dataframe(comparison.round(4), hide_index=True, width="stretch")

    c1, c2, c3 = st.columns(3)
    c1.metric("Complete CPU evaluation time", f"{metadata['cpu_runtime']:.4f} s")
    c2.metric(
        f"{selected_name} MAE reduction vs baseline",
        f"{sel_row['MAE_improvement_pct']:.2f}%",
    )
    c3.metric(
        f"{selected_name} 80% band coverage",
        f"{sel_row['Band_coverage_pct']:.1f}%",
    )

    st.write(
        f"{selected_name} achieved the lowest validation and held-out test errors "
        f"(test MAE {sel_row['MAE']:.2f}, RMSE {sel_row['RMSE']:.2f}), reducing test MAE by "
        f"{sel_row['MAE_improvement_pct']:.2f}% compared with Seasonal Naive across "
        f"{metadata['evaluated_hours']} observed test hours. "
        f"AutoReg with holiday and simulated weather inputs also improved substantially "
        f"(test MAE {ar_row['MAE']:.2f}, RMSE {ar_row['RMSE']:.2f}, "
        f"{ar_row['MAE_improvement_pct']:.2f}% MAE reduction vs baseline)."
    )

    st.subheader("Weather option comparison (validation period only)")
    st.dataframe(
        pd.DataFrame(metadata["weather_ab_validation"]),
        hide_index=True,
        width="stretch",
    )
    noise = metadata["weather_noise_spec"]
    st.caption(
        f"Option (b) simulated day-ahead weather adds seeded (seed={noise['seed']}) 24-hour forecast error "
        f"noise (temp SD={noise['temp_sd_norm']}, humidity SD={noise['hum_sd_norm']}, "
        f"windspeed SD={noise['windspeed_sd_norm']}, sky category exact={int(noise['weathersit_exact_prob']*100)}%) "
        f"identically in training and forecasting. Exact true target-day weather is never fed to any model."
    )

    st.subheader(
        f"Validation results ({metadata['val_start']} to {metadata['val_end']})"
    )
    st.dataframe(validation.round(4), hide_index=True, width="stretch")

    st.subheader("What tuning changed (validation period only)")
    st.dataframe(tuning_summary.round(2), hide_index=True, width="stretch")
    st.caption("Each row changes one setting relative to the baseline configuration (Experiment 1).")

    t_meta = metadata["tuning"]
    x, y, z = st.columns(3)
    x.metric("Original validation MAE", f"{t_meta['original_mae']:.2f}")
    y.metric("Tuned validation MAE", f"{t_meta['tuned_mae']:.2f}")
    z.metric("Validation error reduction", f"{t_meta['error_reduction_pct']:.2f}%")

    lags_str = ", ".join(str(lg) for lg in t_meta["best_lags"])
    st.write(
        f"**Selected settings:** {t_meta['best_num_leaves']} leaves, "
        f"{t_meta['best_learning_rate']:.2f} learning rate, "
        f"max depth {t_meta['best_max_depth']}, and lags [{lags_str}] hours."
    )

    with st.expander(f"View all {t_meta['num_experiments']} tuning experiments"):
        st.dataframe(tuning.round(4), hide_index=True, width="stretch")


with validation_tab:
    st.header("Counterfactual explanation validation")

    cf_meta = metadata["counterfactual_summary"]
    dates_str = ", ".join(cf_meta["dates_tested"])
    st.write(
        "Model inputs (holiday flags, simulated forecast weather, or historical demand lags) "
        "were replaced with comparable regular-day values and the trained models were evaluated again "
        "to verify that forecasts move in the direction claimed by the explanation."
    )
    st.caption(
        f"Tested across {len(cf_meta['dates_tested'])} dates ({dates_str}), including "
        "regular weekdays, weekends, Christmas Eve, Christmas Day, and a rain/snow post-holiday day."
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
        f"Across all {cf_meta['total_checks']} checks ({cf_meta['supported_checks']} supported), "
        "these tests confirm directional faithfulness of SHAP and linear coefficient attributions. "
        "Attribution magnitudes and counterfactual shifts can differ, and neither proves real-world causation."
    )
