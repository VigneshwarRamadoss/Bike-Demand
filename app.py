import html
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

# Load external stylesheet
css_path = ROOT / "styles.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# Clean inline SVG status icons (no emojis)
SVG_ICONS = {
    "High": (
        '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
        '<circle cx="8" cy="8" r="7" stroke="#5FB37A" stroke-width="1.5"/>'
        '<path d="M5 8.2L7 10.2L11.2 5.8" stroke="#5FB37A" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    ),
    "Medium": (
        '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
        '<circle cx="8" cy="8" r="7" stroke="#E0B04A" stroke-width="1.5"/>'
        '<path d="M8 4.8V8.5M8 11.2V11.3" stroke="#E0B04A" stroke-width="1.5" stroke-linecap="round"/>'
        '</svg>'
    ),
    "Low": (
        '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
        '<path d="M8 1.8L14.5 13.5H1.5L8 1.8Z" stroke="#E5645A" stroke-width="1.5" stroke-linejoin="round"/>'
        '<path d="M8 6.2V9.5M8 11.6V11.7" stroke="#E5645A" stroke-width="1.5" stroke-linecap="round"/>'
        '</svg>'
    ),
}


@st.cache_data
def load_data():
    forecasts = pd.read_csv(ROOT / "forecasts.csv", parse_dates=["timestamp"]).set_index("timestamp")
    comparison = pd.read_csv(ROOT / "model_comparison.csv")
    tuning = pd.read_csv(ROOT / "tuning_results.csv")
    tuning_summary = pd.read_csv(ROOT / "tuning_summary.csv")
    validation = pd.read_csv(ROOT / "validation_comparison.csv")
    checks = pd.read_csv(ROOT / "counterfactual_validation.csv")
    variants = pd.read_csv(ROOT / "weather_variant_comparison.csv")
    holidays = pd.read_csv(ROOT / "holiday_evaluation.csv")

    with open(ROOT / "explanations.json", encoding="utf-8") as f:
        explanations = json.load(f)
    with open(ROOT / "metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    return (
        forecasts, comparison, tuning, tuning_summary,
        validation, checks, variants, holidays, explanations, metadata,
    )


try:
    (
        forecasts, comparison, tuning, tuning_summary,
        validation, checks, variants, holidays, explanations, metadata,
    ) = load_data()
except Exception:
    st.error(
        "Forecast data files could not be loaded. Run the forecasting pipeline first to generate "
        "the CSV and JSON files in the project folder."
    )
    st.stop()

NOMINAL = int(metadata["prediction_bands"]["nominal_coverage_pct"])
HEADLINE = metadata["headline_weather"]
OFFLINE = metadata["offline_experiment"]
N_HOURS = metadata["evaluated_hours"]
N_DAYS = metadata["forecast_days"]


def render_html_table(df: pd.DataFrame, highlight_col: str | None = None, highlight_val: str | None = None) -> str:
    cols = list(df.columns)
    head_cells = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    body_rows = []
    for _, row in df.iterrows():
        is_sel = highlight_col is not None and str(row[highlight_col]) == str(highlight_val)
        cls = ' class="selected-row"' if is_sel else ""
        cells = "".join(f"<td>{html.escape(str(row[c]))}</td>" for c in cols)
        body_rows.append(f"<tr{cls}>{cells}</tr>")
    return (
        '<div class="table-scroll"><table class="styled-table">'
        f"<thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def format_reasons_html(reasons: list[dict], weekday_name: str) -> str:
    if not reasons:
        return f'<div class="reason-row"><span class="reason-label">Very close to a typical {html.escape(weekday_name)}.</span></div>'
    rows = []
    for reason in reasons[:4]:
        val = int(reason["value"])
        label = html.escape(str(reason["label"]))
        if val > 0:
            arrow_cls = "reason-up"
            effect = f"↑ +{val:,} rentals vs typical {html.escape(weekday_name)}"
        elif val < 0:
            arrow_cls = "reason-down"
            effect = f"↓ −{abs(val):,} rentals vs typical {html.escape(weekday_name)}"
        else:
            arrow_cls = "reason-label"
            effect = f"0 rentals vs typical {html.escape(weekday_name)}"
        rows.append(
            f'<div class="reason-row">'
            f'<span class="reason-label">{label}</span>'
            f'<span class="{arrow_cls}">{effect}</span>'
            f"</div>"
        )
    return "".join(rows)


def format_difference(value: int, weekday_name: str) -> str:
    if value > 0:
        return f"{value:,} rentals above a typical {weekday_name}"
    if value < 0:
        return f"{abs(value):,} rentals below a typical {weekday_name}"
    return f"about the same as a typical {weekday_name}"


# 1. Title, one-line subtitle, date picker and model selector on one row
st.markdown('<h1 class="app-title">Bike-Share Demand Planner</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="body-text">Hourly expected rentals (demand estimate) with holiday and weather context for the 28-day test period.</p>',
    unsafe_allow_html=True,
)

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

with forecast_tab:
    selected_day = pd.Timestamp(day)
    daily = forecasts[forecasts.index.normalize() == selected_day].copy()
    if daily.empty or str(day) not in explanations:
        st.warning("No forecast data is available for the selected date.")
        st.stop()

    metrics = comparison[comparison["Model"] == model].iloc[0]
    explanation = explanations[str(day)][model]
    summary = explanation["summary"]
    band = explanation["band"]
    peaks = explanation["compact_peaks"]
    weekday_name = explanation["weekday"]
    day_label = explanation["day_label"]
    confidence = explanation["confidence"]
    busy_level = explanation["busy_level"]
    pct_vs_typical = explanation["pct_vs_typical"]
    cov_info = metadata["prediction_bands"]["coverage_by_model"][model]

    peak_hours_list = [p["Hour"] for p in peaks]
    earliest_peak = min(peak_hours_list)
    top_peak = peaks[0]
    title_day = (
        f"{selected_day:%a %d %b %Y} ({day_label})"
        if day_label != weekday_name
        else f"{selected_day:%a %d %b %Y}"
    )
    pct_text = f"{abs(pct_vs_typical):.0f}% {'above' if pct_vs_typical >= 0 else 'below'} a typical {weekday_name}"

    # Short reason next to confidence tag on holidays or bad weather
    conf_reason = ""
    if explanation["warnings"]:
        conf_reason = explanation["warnings"][0]
    elif confidence == "High":
        conf_reason = "Normal calendar day and narrow prediction range."
    else:
        conf_reason = "Moderate uncertainty range for this day."

    cls_conf = f"status-{confidence.lower()}"
    icon_svg = SVG_ICONS[confidence]

    # Top 3 peak tiles
    peak_tiles_html = []
    for idx, pk in enumerate(peaks):
        top_cls = " peak-tile-top" if idx == 0 else ""
        peak_tiles_html.append(
            f'<div class="peak-tile{top_cls}">'
            f'<div class="peak-hour">{html.escape(pk["Hour"])}</div>'
            f'<div class="peak-val">{pk["Predicted"]:,} <span class="peak-unit">rentals</span></div>'
            f'<div class="peak-unit">{NOMINAL}% range: {pk["Low"]:,} to {pk["High"]:,} rentals</div>'
            f"</div>"
        )

    # Show each warning once, inside the glance card
    warnings_html = ""
    if len(explanation["warnings"]) > 1:
        items = "".join(f"<li>{html.escape(w)}</li>" for w in explanation["warnings"][1:])
        warnings_html = f'<div class="glance-warnings"><strong>Additional notices</strong><ul>{items}</ul></div>'

    rec_sentence = (
        f"Demand peaks at {top_peak['Hour']} (building from {earliest_peak}) and the day looks "
        f"{busy_level.lower()} ({pct_text}, expected rentals: {summary['predicted']:,}). "
        f"Check station stock before moving bikes."
    )

    # 2. Forecast summary card using selected date
    glance_html = f"""
    <div class="glance-panel">
      <div class="glance-header">
        <div>
          <div class="stat-label">Demand forecast summary</div>
          <div class="glance-date">Forecast for {html.escape(title_day)}</div>
        </div>
        <div class="confidence-row">
          <span class="status-pill {cls_conf}">{icon_svg}<span>{html.escape(confidence)} confidence</span></span>
          <span class="confidence-reason">{html.escape(conf_reason)}</span>
        </div>
      </div>

      <div class="glance-main-grid">
        <div class="glance-stat-card">
          <div class="stat-label">Busy level vs typical {html.escape(weekday_name)}</div>
          <div class="stat-value-md">{html.escape(busy_level)}</div>
          <div class="stat-sub">{html.escape(pct_text)}</div>
        </div>
        <div class="glance-stat-card">
          <div class="stat-label">Expected rentals (demand estimate)</div>
          <div class="stat-value-lg">{summary['predicted']:,} <span class="peak-unit">rentals</span></div>
          <div class="stat-sub">Daily {NOMINAL}% range: {band['low_total']:,} to {band['high_total']:,} rentals (from validation day-total errors)</div>
        </div>
      </div>

      <div class="stat-label">Top 3 peak hours</div>
      <div class="peaks-grid">
        {''.join(peak_tiles_html)}
      </div>

      <div class="glance-rec">{html.escape(rec_sentence)}</div>
      {warnings_html}
    </div>
    """
    st.markdown(glance_html, unsafe_allow_html=True)

    st.caption(
        f"Demand estimate only: the dataset contains hourly totals, not station stock. "
        f"Headline model uses calendar, holiday, and historical rental features only (no weather input). "
        f"Actual rentals are shown for retrospective comparison."
    )

    # 3. Chart of predicted vs actual for 24 hours
    st.markdown('<h2 class="section-title">Hourly forecast vs actual demand</h2>', unsafe_allow_html=True)

    peak_set = set(peak_hours_list)
    hours_str = daily.index.strftime("%H:%M")
    chart_df = pd.DataFrame({
        "Hour": hours_str,
        "Predicted": daily[model].to_numpy(),
        "Low": daily[f"{model}_low"].to_numpy(),
        "High": daily[f"{model}_high"].to_numpy(),
        "Actual": daily["Actual"].to_numpy(),
        "IsPeak": [h in peak_set for h in hours_str],
    })

    band_layer = (
        alt.Chart(chart_df)
        .mark_area(opacity=0.20, color="#4F9D8F")
        .encode(
            x=alt.X("Hour:O", title="Hour of day", sort=list(chart_df["Hour"])),
            y=alt.Y("Low:Q", title="Rentals (hourly count)"),
            y2="High:Q",
            tooltip=[
                alt.Tooltip("Hour:O", title="Hour"),
                alt.Tooltip("Low:Q", title="10th percentile (rentals)", format=",.0f"),
                alt.Tooltip("Predicted:Q", title="Predicted (rentals)", format=",.0f"),
                alt.Tooltip("High:Q", title="90th percentile (rentals)", format=",.0f"),
                alt.Tooltip("Actual:Q", title="Actual (rentals)", format=",.0f"),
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
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Hour:O", sort=list(chart_df["Hour"])),
            y=alt.Y("Rentals:Q"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=["Predicted", "Actual"], range=["#4F9D8F", "#C8C8C8"]),
                legend=alt.Legend(title="Series", orient="top", labelColor="#F2F2F2", titleColor="#C8C8C8"),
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

    peak_markers = (
        alt.Chart(chart_df[chart_df["IsPeak"]])
        .mark_point(filled=True, size=90, color="#4F9D8F", stroke="#F2F2F2", strokeWidth=1.5)
        .encode(
            x=alt.X("Hour:O", sort=list(chart_df["Hour"])),
            y=alt.Y("Predicted:Q"),
            tooltip=[
                alt.Tooltip("Hour:O", title="Peak hour"),
                alt.Tooltip("Predicted:Q", title="Expected rentals", format=",.0f"),
            ],
        )
    )

    full_chart = (
        (band_layer + line_layer + peak_markers)
        .properties(height=360, background="#1F1F1F")
        .configure_view(stroke="#313131")
        .configure_axis(
            labelColor="#C8C8C8",
            titleColor="#F2F2F2",
            gridColor="#313131",
            domainColor="#313131",
            labelFontSize=12,
            titleFontSize=14,
        )
    )
    st.altair_chart(full_chart, width="stretch")

    st.caption(
        f"Accent line (#4F9D8F) shows predicted rentals, circles mark the top 3 peak hours, light gray dashed "
        f"line shows actual rentals, and the shaded area shows the {NOMINAL}% prediction range (10th to 90th percentile). "
        f"Over all {N_DAYS} test days ({cov_info['evaluated_hours']} observed hours), actual rentals fell inside the "
        f"{model} range {cov_info['coverage_pct']:.2f}% of the time ({cov_info['covered_hours']}/{cov_info['evaluated_hours']} hours)."
    )
    if daily["Actual"].isna().any():
        st.caption("One or more actual hourly observations are missing in the dataset on this date.")

    # 4. "Why this forecast"
    st.markdown('<h2 class="section-title">Why this forecast</h2>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="reason-card">'
        f'<h3>Day summary: {html.escape(format_difference(summary["difference"], weekday_name))}</h3>'
        f'<p class="body-text">Expected: {summary["predicted"]:,} rentals vs typical {html.escape(weekday_name)}: {summary["typical"]:,} rentals.</p>'
        f'{format_reasons_html(summary["reasons"], weekday_name)}'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.caption(explanation["limitation"])

    with st.expander("Comparable regular days used as reference", expanded=False):
        st.write(", ".join(explanation["reference_days"]))
        st.caption("Average model forecast across four earlier non-holiday, non-holiday-week days with the same weekday.")

    st.markdown('<h3>Peak hour explanations</h3>', unsafe_allow_html=True)
    for idx, peak in enumerate(peaks):
        with st.expander(
            f"{peak['Hour']} | {peak['Predicted']:,} rentals ({NOMINAL}% range: {peak['Low']:,} to {peak['High']:,} rentals)",
            expanded=(idx == 0),
        ):
            st.write(f"Typical {weekday_name} at {peak['Hour']}: {peak['Typical']:,} rentals ({format_difference(peak['Difference'], weekday_name)}).")
            st.markdown(format_reasons_html(peak["reasons"], weekday_name), unsafe_allow_html=True)
            if "source" in peak:
                st.caption(f"Copied from actual demand on {peak['source']}.")

    # 5. "How good is this model"
    st.markdown('<h2 class="section-title">How good is this model</h2>', unsafe_allow_html=True)
    below_note = (
        f" Coverage is below the {NOMINAL}% target on this 28-day test period; treat the range as an approximate guide."
        if cov_info["daily_coverage_pct"] < NOMINAL or cov_info["coverage_pct"] < NOMINAL
        else ""
    )
    quality_html = f"""
    <div class="quality-grid">
      <div class="quality-card">
        <div class="stat-label">Average hourly error ({html.escape(model)})</div>
        <div class="stat-value-md">Average miss: about {metrics['MAE']:.0f} rentals per hour</div>
        <div class="stat-sub">Across all {N_DAYS} test days ({N_HOURS} observed hours)</div>
      </div>
      <div class="quality-card">
        <div class="stat-label">Large-error penalty ({html.escape(model)})</div>
        <div class="stat-value-md">About {metrics['RMSE']:.0f} rentals per hour</div>
        <div class="stat-sub">Weights bigger misses more heavily</div>
      </div>
      <div class="quality-card">
        <div class="stat-label">Daily {NOMINAL}% range reliability</div>
        <div class="stat-value-md">{cov_info['daily_coverage_pct']:.2f}% of days inside</div>
        <div class="stat-sub">{cov_info['covered_days']} of {cov_info['evaluated_days']} test days (hourly: {cov_info['coverage_pct']:.2f}%)</div>
      </div>
    </div>
    """
    st.markdown(quality_html, unsafe_allow_html=True)
    st.caption(
        f"Technical metrics over all {N_DAYS} test days ({N_HOURS} observed hours): "
        f"Test MAE = {metrics['MAE']:.2f} rentals per hour, Test RMSE = {metrics['RMSE']:.2f} rentals per hour, "
        f"daily {NOMINAL}% range coverage = {cov_info['daily_coverage_pct']:.2f}% ({cov_info['covered_days']}/{cov_info['evaluated_days']} days), "
        f"hourly {NOMINAL}% range coverage = {cov_info['coverage_pct']:.2f}% ({cov_info['covered_hours']}/{cov_info['evaluated_hours']} hours)."
        + below_note
    )


with comparison_tab:
    st.markdown('<h2 class="section-title">Model performance</h2>', unsafe_allow_html=True)

    selected_name = metadata["selected_model"]
    sel_row = comparison[comparison["Model"] == selected_name].iloc[0]

    st.success(
        f"Selected model: {selected_name} (chosen on pre-test validation data only). "
        f"Headline weather input: {HEADLINE['label'].replace(' (headline)', '')} "
        "(uses only information available at forecast time)."
    )

    st.markdown(f'<h3>Headline results (held-out test, {metadata["test_start"]} to {metadata["test_end"]})</h3>', unsafe_allow_html=True)
    st.caption(
        f"All {N_DAYS} test days, {N_HOURS} observed hours. Highlighted row is the selected model ({selected_name})."
    )
    comp_disp = comparison.copy()
    for col in ["MAE", "RMSE", "MAE_improvement_pct", "Band_coverage_pct", "Daily_band_coverage_pct", "Avg_band_width"]:
        if col in comp_disp.columns:
            comp_disp[col] = comp_disp[col].map(lambda v: f"{v:.2f}")
    for col in ["Training_sec", "Forecast_sec", "Total_sec"]:
        comp_disp[col] = comp_disp[col].map(lambda v: f"{v:.4f} s")
    st.markdown(render_html_table(comp_disp, highlight_col="Model", highlight_val=selected_name), unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Complete CPU evaluation time", f"{metadata['cpu_runtime']:.2f} seconds")
    c2.metric(f"{selected_name} MAE reduction vs baseline", f"{sel_row['MAE_improvement_pct']:.2f}%")
    c3.metric(f"{selected_name} daily {NOMINAL}% coverage", f"{sel_row['Daily_band_coverage_pct']:.2f}%")

    st.markdown('<h3>Weather input versions, side by side</h3>', unsafe_allow_html=True)
    st.caption(
        "Only Table A uses information available at forecast time. Calendar and holidays only was chosen "
        "as the headline strictly on validation data (MAE 45.53 vs 48.71 for previous-day weather persistence). "
        "Previous-day weather helps Christmas Day (1,274 vs 1,443), but is worse overall. Table B is an offline experiment."
    )

    show_cols = [
        "Model", "Validation_MAE", "Validation_RMSE", "Test_MAE", "Test_RMSE",
        "Band_coverage_pct", "Daily_band_coverage_pct", "Pred_24Dec", "Pred_25Dec",
    ]
    rename = {
        "Validation_MAE": "Val MAE (rentals/h)", "Validation_RMSE": "Val RMSE (rentals/h)",
        "Test_MAE": "Test MAE (rentals/h)", "Test_RMSE": "Test RMSE (rentals/h)",
        "Band_coverage_pct": "Hourly cov (%)", "Daily_band_coverage_pct": "Daily cov (%)",
        "Pred_24Dec": "24 Dec (rentals)", "Pred_25Dec": "25 Dec (rentals)",
    }

    st.markdown("**A. Uses only information available at forecast time**")
    fc_only = variants[variants["Uses_only_forecast_time_information"] == "Yes"]
    for label in fc_only["Variant"].unique():
        st.caption(label)
        tdf = fc_only[fc_only["Variant"] == label][show_cols].rename(columns=rename).round(2)
        st.markdown(render_html_table(tdf, highlight_col="Model", highlight_val=selected_name), unsafe_allow_html=True)

    st.markdown("**B. Simulated weather forecast, offline experiment (NOT available at forecast time)**")
    offline_rows = variants[variants["Uses_only_forecast_time_information"] == "No"][show_cols].rename(columns=rename).round(2)
    st.markdown(render_html_table(offline_rows, highlight_col="Model", highlight_val=selected_name), unsafe_allow_html=True)

    noise = OFFLINE["noise_spec"]
    st.warning(
        "Simulated weather forecast, offline experiment: starts from the true weather of the forecast day "
        f"and adds seeded random noise (seed {noise['seed']}; temperature SD {noise['temp_sd_norm']}, "
        f"humidity SD {noise['hum_sd_norm']}, wind speed SD {noise['windspeed_sd_norm']}, sky category "
        f"correct {int(noise['weathersit_exact_prob'] * 100)}% of the time). Shown for comparison only."
    )

    st.markdown(f'<h3>Validation results ({metadata["val_start"]} to {metadata["val_end"]})</h3>', unsafe_allow_html=True)
    val_disp = validation.round(4)
    st.markdown(render_html_table(val_disp, highlight_col="Model", highlight_val=selected_name), unsafe_allow_html=True)

    with st.expander("Pre-test holiday benchmark (13 holidays, expanding window)", expanded=False):
        st.markdown(render_html_table(holidays.round(2)), unsafe_allow_html=True)

    st.markdown('<h3>Hyperparameter tuning (validation period only)</h3>', unsafe_allow_html=True)
    st.markdown(render_html_table(tuning_summary.round(2)), unsafe_allow_html=True)

    t_meta = metadata["tuning"]
    x, y, z = st.columns(3)
    x.metric("Original validation MAE", f"{t_meta['original_mae']:.2f} rentals/h")
    y.metric("Best validation MAE", f"{t_meta['tuned_mae']:.2f} rentals/h")
    z.metric("Validation error reduction", f"{t_meta['error_reduction_pct']:.2f}%")

    with st.expander(f"View all {t_meta['num_experiments']} tuning experiments", expanded=False):
        st.markdown(render_html_table(tuning.round(4)), unsafe_allow_html=True)


with validation_tab:
    st.markdown('<h2 class="section-title">Counterfactual explanation validation</h2>', unsafe_allow_html=True)

    cf_meta = metadata["counterfactual_summary"]
    dates_str = ", ".join(cf_meta["dates_tested"])
    st.write(
        "Model inputs (holiday flags, previous-day weather, or historical demand lags) were replaced with "
        "comparable regular-day values and the trained models were run again to check that forecasts move "
        "in the direction claimed by the explanation."
    )
    st.caption(f"Tested on {len(cf_meta['dates_tested'])} dates ({dates_str}).")

    date_filter = st.selectbox("Filter by tested date", ["All tested dates"] + cf_meta["dates_tested"])
    display_checks = checks if date_filter == "All tested dates" else checks[checks["Date"] == date_filter]
    st.markdown(render_html_table(display_checks.round(2)), unsafe_allow_html=True)

    supported = int((display_checks["Result"] == "Supported").sum())
    st.metric("Supported directions", f"{supported} / {len(display_checks)} checks")
    st.caption(
        f"Across all {cf_meta['total_checks']} checks, {cf_meta['supported_checks']} supported the stated direction. "
        "These checks confirm model faithfulness, not real-world causation."
    )
