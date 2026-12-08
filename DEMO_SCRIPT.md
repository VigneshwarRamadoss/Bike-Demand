# Demo Video Plan

Target duration: 4 minutes 20 seconds.
Record the running Streamlit application with voice-over.

## 00:00-00:15 — Introduction

Introduce the problem and the purpose of the planner.

## 00:15-01:10 — Normal Day

Select 4 December 2012 and LightGBM.

Show:
- 6,098 predicted daily rentals.
- Predicted versus actual hourly chart.
- Three peak hours: 08:00, 17:00 and 18:00.
- Day-level and peak-hour explanations.
- Operator summary ending with "Check station stock before moving bikes."

## 01:10-01:40 — Model Switch

Switch to Seasonal Naive.

Show:
- Daily forecast changes to 3,959 rentals.
- MAE changes to 62.88.
- Explanation references last week's actual demand.

Explain that predictions, metrics and explanations
all depend on the selected model.

## 01:40-02:20 — Unusual Day

Select LightGBM and 25 December 2012.

Show the forecast error and lower-reliability warnings.

Explain why rare holidays and unavailable day-ahead
weather information limit reliability.

## 02:20-03:00 — Model Comparison

Open the Model comparison tab.

Show all three models and the eight tuning experiments.

Explain why LightGBM was selected:
lowest validation error, low CPU runtime and
calendar-aware model explanations.

Mention that AutoReg performed nearly as well
on the held-out test.

## 03:00-03:40 — Explanation Check

Open Explanation validation.

Show the LightGBM 08:00 counterfactual check.

Original forecast: 726.77.
Modified forecast: 640.73.

Explain that replacing weekly historical inputs
reduced the prediction in the attributed direction.

Show the 12/12 supported checks.

## 03:40-04:10 — Leakage Statement

Explain that calendar information and historical rentals
were available before the forecast cutoff.

All rental lags are at least 24 hours.

Actual future weather, casual rentals and registered
rentals were excluded.

Training and tuning used only pre-test data.

Previous-day weather is used for reliability warnings,
not demand prediction.

## 04:10-04:20 — Conclusion

Summarise the benefit to the operator and acknowledge
that station-level redistribution requires inventory data.
