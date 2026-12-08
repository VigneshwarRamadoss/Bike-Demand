# Explanation Methodology and Validation

## Objective

Help non-technical bike-share operators understand hourly demand forecasts,
their main contributing factors (including holidays and simulated day-ahead
weather), uncertainty ranges, and conditions requiring extra caution.

## Model-Specific Explanation Methods

- **LightGBM** uses SHAP `TreeExplainer` (`tree_path_dependent`). Feature
  contributions are grouped into plain-English factors:
  - Holiday effects (`holiday`, `is_day_before_holiday`, `is_day_after_holiday`, `is_holiday_week`)
  - Forecast weather (simulated) (`fc_weathersit`, `fc_temp`, `fc_hum`, `fc_windspeed`)
  - Weekday and working-day pattern (`weekday`, `workingday`)
  - Time of day (`hr`)
  - Time of year & trend (`season`, `mnth`, `yr`)
  - Recent demand (`lag_24`, `lag_48`)
  - Weekly demand (`lag_168`, `lag_336`)
- **AutoReg** uses exact learned linear coefficients multiplied by each
  historical lag and exogenous input (holiday flags, working day, and simulated
  forecast weather).
- **Seasonal Naive** explains predictions directly using the historical rental
  count from the same hour one week earlier (or the most recent matching
  weekday/hour fallback) and its source timestamp.

All explanations update dynamically when the user switches the model or date
in `app.py`, and cite only information available before forecast time.

## Comparable-Day Reference

The reference consists of four earlier non-holiday, non-holiday-week days with
the same weekday. Their predictions are computed retrospectively using the
fixed trained model. Differences between the selected day's forecast and the
reference forecast are decomposed into model-specific contributions and
verified for exact numerical additivity.

## Prediction Ranges and Uncertainty

Every model provides a 10th–90th percentile hourly prediction range (target 80%
coverage):
- **LightGBM:** Quantile LightGBM (`alpha=0.10` and `alpha=0.90`) calibrated
  strictly on pre-test validation data using Conformalized Quantile Regression
  (`q_cal = 13.21` rentals). Empirical test coverage: **83.28%** (`558 / 670`
  observed hours).
- **AutoReg & Seasonal Naive:** Hourly 10th and 90th percentile residuals
  computed strictly on the pre-test validation period. Empirical test coverage:
  **78.81%** (`528 / 670`) for AutoReg and **84.93%** (`569 / 670`) for
  Seasonal Naive.

## Counterfactual Validation

**38 counterfactual checks** were executed across **6 different test days**
(`2012-12-04`, `2012-12-09`, `2012-12-16`, `2012-12-24`, `2012-12-25`,
`2012-12-26`) covering holiday flags, simulated forecast weather, and
historical demand lags across all three models. **38 / 38 checks supported**
the direction attributed by the explanations.

Key holiday and weather examples for LightGBM:
- **25 Dec 2012 (Christmas Day) — Holiday effects:** SHAP attributed
  `−1,288.8` rentals; switching the holiday flags off to regular-day values
  shifted the forecast by `−2,006.4` rentals (**Supported**).
- **24 Dec 2012 (Christmas Eve) — Holiday effects:** SHAP attributed
  `−734.9` rentals; switching holiday flags off shifted the forecast by
  `−961.7` rentals (**Supported**).
- **26 Dec 2012 (Rain/snow day) — Forecast weather (simulated):** SHAP
  attributed `−1,788.3` rentals; replacing forecast weather with comparable-day
  weather shifted the forecast by `−1,719.3` rentals (**Supported**).

## Known Limitations

- The UCI dataset contains observed weather, not archived historical 24-hour
  forecasts. Weather inputs therefore use a **simulated day-ahead forecast**
  (true weather plus seeded forecast error noise applied identically in
  training and forecasting).
- SHAP and linear counterfactuals verify model faithfulness, not real-world
  causation.
- Even with holiday and weather features, rare winter holidays such as
  Christmas Day (only 1 prior Christmas in the 2-year dataset) still have wide
  uncertainty and higher error than ordinary days; the planner flags these days
  as **Low confidence** and shows the wide 80% range.
- System-wide demand is forecast; station-level bike transfers require live
  station inventory data.
