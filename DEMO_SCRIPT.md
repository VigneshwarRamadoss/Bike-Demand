# Demo Video Plan

Target duration: about 4 minutes.
Record the running Streamlit app with plain spoken voice-over.

## 00:00–00:20 — Intro

- Open the app on `2012-12-04` with `LightGBM` selected.
- Say what it does: rolling 24-hour demand estimates for a bike-share system using only forecast-time inputs, with plain-language explanations and uncertainty ranges.
- State the limit upfront: this dataset has hourly rental totals only, not station stock, so every number is an expected rentals (demand estimate).

## 00:20–01:10 — Normal Day (4 December 2012)

- Point to the top summary card: `Forecast for Tue 04 Dec 2012`.
- Show `4,641` expected rentals (demand estimate) and the daily 80% range `3,689 to 5,786` built from validation day-total errors.
- Show the top three peak hours: `17:00` (`551` rentals), `08:00` (`485` rentals), and `18:00` (`461` rentals).
- Scroll to the 24-hour chart: accent line for predicted, light gray dashed line for actual, soft shaded hourly range, peak circles.
- Show "Why this forecast" and the recommendation ending with "Check station stock before moving bikes."

## 01:10–01:40 — Model Switch

- Switch the model selector from `LightGBM` to `Seasonal Naive`.
- Show the forecast changes to `3,959` expected rentals, Test MAE changes from `41.50` to `62.88`, and the explanation cites last week's actual demand directly.
- Switch to `AutoReg` (Test MAE `51.61`), then back to `LightGBM`.

## 01:40–02:25 — Holiday Period (24 and 25 December 2012)

- Select `2012-12-25` (Christmas Day) with `LightGBM`.
- Show `1,443` expected rentals against `1,013` actual, with a daily 80% range of `0 to 3,635` (actual is inside the range).
- Point to the `Low confidence` tag and the notice that only `1` earlier Christmas existed in past data.
- Briefly select `2012-12-24` (Christmas Eve) and note plainly that it is still overestimated (`2,906` expected rentals vs `920` actual).

## 02:25–03:10 — Model Comparison & Weather Experiments

- Open the `Model comparison` tab.
- Show the headline table (`Calendar and holidays only`): `LightGBM` Test MAE `41.50` (RMSE `64.84`, `33.99%` below `Seasonal Naive`), `AutoReg` `51.61`, `Seasonal Naive` `62.88`.
- Explain why `Calendar and holidays only` is the headline: it won strictly on pre-test validation data (`45.53` vs `48.71` for previous-day weather persistence).
- Point to the side-by-side experiment tables: previous-day weather persistence helped Christmas Day (`1,274` vs `1,443`) but was worse overall (`45.76` test MAE); the simulated weather forecast is clearly separated as an offline experiment.
- Note daily 80% range coverage over all 28 test days: `71.43%` (`20/28` days) for `LightGBM`, which is below the 80% target.

## 03:10–03:45 — Explanation Validation

- Open the `Explanation validation` tab.
- Show `26 / 26` supported checks across 6 test dates (`4, 9, 16, 24, 25, 26 December 2012`).
- Filter to `2012-12-04` and point to `LightGBM` at `17:00` (`Recent rental demand`): original `551.07`, modified `521.64`, attributed `+21.40`, measured `+29.43` (`Supported`).
- Filter to `2012-12-25` and point to `LightGBM` `Daily total` (`Holiday effects`): original `1,442.87`, modified `3,936.42`, attributed `-1,751.19`, measured `-2,493.55` (`Supported`).

## 03:45–04:05 — Leakage & Closing

- Summarize the leakage checks: all inputs are known before midnight, all rental lags are at least 24 hours, and automated tests verify that mutating future rentals or future weather never changes a day's forecast.
- Remind viewers that station-level stock data is needed before moving bikes.
