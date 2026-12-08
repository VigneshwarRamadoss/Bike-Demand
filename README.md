# Bike-Share Demand Planner with Explainable Forecasts

## Overview

A CPU-based forecasting and decision-support application that estimates hourly bike rentals for the next 24 hours and explains the estimate in plain language. It helps bike-share operators see when demand is likely to build and how uncertain the estimate is.

The forecast is an **expected rentals (demand estimate)**. The dataset contains hourly rental totals only, not station inventory, so the application does not say how many bikes to stock, prepare, move or rebalance.

The Streamlit application provides a historical evaluation of the final 28 days of the UCI Bike Sharing Dataset (4 to 31 December 2012). It displays precomputed rolling forecasts, 10th to 90th percentile prediction ranges, actual rental counts for retrospective comparison, model-specific explanations and a clear summary for each day.

## Which weather input do the headline results use?

**The headline MAE, RMSE and range coverage use only information that is available at forecast time:**

- calendar and holiday flags (known in advance),
- rental counts that are at least 24 hours old, plus a normal-day baseline and last normal-day lag,
- learned past holiday ratios from earlier dates only, and
- **previous-day weather persistence**: the last weather observed before midnight is carried forward as the weather input for the whole target day. There is no real weather forecast in this dataset, so this is the only weather a real operator would have.

A second version, **"simulated weather forecast, offline experiment"**, adds seeded random noise to the **true** weather of the forecast day. A real operator would not have the true weather in advance, so this version is **not** available at forecast time. It is run for comparison only and is shown in a **separate table**; it is never used for headline numbers.

### Side by side (held-out test, 4 to 31 December 2012, 670 observed hours)

| Weather input | Available at forecast time? | LightGBM MAE | LightGBM RMSE | LightGBM range coverage | AutoReg MAE | AutoReg RMSE | AutoReg range coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| **Previous-day weather persistence (headline)** | Yes | **45.76** | **74.26** | 78.06% | **50.95** | **83.60** | 81.34% |
| Calendar and holidays only (no weather) | Yes | 41.50 | 64.84 | 74.33% | 51.61 | 84.59 | 80.30% |
| *Simulated weather forecast, offline experiment* | **No** (starts from true weather) | *36.14* | *57.05* | *77.16%* | *49.50* | *79.12* | *79.40%* |

Validation period (6 November to 3 December 2012), same three versions:

| Weather input | LightGBM MAE | LightGBM RMSE | AutoReg MAE | AutoReg RMSE |
|---|---:|---:|---:|---:|
| Previous-day weather persistence (headline) | 48.71 | 83.75 | 57.58 | 90.32 |
| Calendar and holidays only (no weather) | 45.53 | 80.17 | 57.87 | 90.75 |
| *Simulated weather forecast, offline experiment* | *40.96* | *66.81* | *58.20* | *88.96* |

Noise sizes used by the offline experiment (dataset's 0 to 1 scales, seed 42): temperature SD 0.05 (about 2 °C), humidity SD 0.10 (about 10 percentage points), wind speed SD 0.09 (about 6 km/h), sky category correct 82% of the time and one category off 9% each way.

## Dataset and Evaluation Split

**Source:** [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), hourly records (`hour.csv`) and daily calendar (`day.csv`) from 2011 to 2012.

| Item | Details |
|---|---|
| Original hourly records | 17,379 |
| Missing hourly timestamps | 165 |
| Initial training period | 1 January 2011 to 5 November 2012 |
| Validation period | 6 November to 3 December 2012 |
| Final training period | 1 January 2011 to 3 December 2012 |
| Held-out test period | 4 to 31 December 2012 (28 days) |
| Forecast horizon | 24 hours, rolling |
| Test predictions per model | 672 |
| Observed test hours evaluated | 670 |

## Forecasting Models

| Model | Method |
|---|---|
| Seasonal Naive (unchanged baseline) | Copies the same hour's rental count from the previous week (168-hour lag). If unavailable, uses the most recent matching weekday and hour. |
| LightGBM | Gradient-boosted trees trained on `log1p(rentals)` with holiday sample weights, calendar and holiday features, holiday-aware lags, learned past holiday ratios and previous-day weather. |
| Seasonal AutoReg | Autoregression on rental counts 24, 48, 168 and 336 hours earlier, plus holiday flags, working day and previous-day weather as extra inputs. |

### Holiday fix (Phase 1)

On a holiday, "same hour last week" is a normal day, and trees trained on raw rental counts struggled to scale a holiday far below recent weeks. On validation and pre-test holidays only, we added:
1. Multiplicative target (`log1p(rentals)`), converted back with `expm1`.
2. Holiday-aware lags: whether the prior day or prior week was a holiday, plus a last-normal-day lag and 4-day normal-day baseline.
3. Learned past holiday ratios computed strictly from earlier dates via expanding time-based cross validation.
4. Higher sample weight on holidays (3.0) and holiday weeks (1.8).
5. Rarity-scaled prediction ranges that widen automatically when fewer than 8 similar calendar days existed in past data.

## Model Comparison and Selection

### Validation results (headline version)

| Model | MAE | RMSE |
|---|---:|---:|
| Seasonal Naive | 80.53 | 126.89 |
| LightGBM | **48.71** | **83.75** |
| AutoReg | 57.58 | 90.32 |

### Held-out test results, all 28 days (headline version)

| Model | MAE | RMSE | 80% range coverage | Avg. hourly range width | CPU time | MAE reduction vs. baseline |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal Naive | 62.88 | 110.18 | 86.27% (578/670) | 243.01 | 0.0856 s | — |
| LightGBM | **45.76** | **74.26** | 78.06% (523/670) | 124.89 | 2.9806 s | **27.22%** |
| AutoReg | 50.95 | 83.60 | 81.34% (545/670) | 171.96 | 0.3341 s | 18.96% |

**Selected model: LightGBM.** Selected on pre-test validation data before test evaluation. Total CPU time for training plus 28-day rolling forecasts across all 3 models is 3.40 s (well under the 600 s limit).

See [model_comparison.csv](model_comparison.csv), [validation_comparison.csv](validation_comparison.csv), [weather_variant_comparison.csv](weather_variant_comparison.csv) and [holiday_evaluation.csv](holiday_evaluation.csv).

## Forecast Reliability and Christmas Results

Christmas week is the hardest period. LightGBM (headline) forecasts around Christmas:

| Date | Actual rentals (23 of 24 hours observed) | Original project | Before Phase 1 | **After Phase 1** | After Phase 1: 80% daily range |
|---|---:|---:|---:|---:|---|
| 24 Dec 2012 (Christmas Eve) | 920 | 4,582 | 3,071 | **2,605** | 1,673 to 4,540 |
| 25 Dec 2012 (Christmas Day) | 1,013 | 2,636 | 2,009 | **1,274** | 370 to 6,681 |

Christmas Day improved sharply from 2,009 (2.0 times actual) to **1,274** (1.26 times actual), with the actual well inside the 80% range. Christmas Eve improved from 3,071 to 2,605, though the actual (920) remains below the range because only one earlier Christmas Eve existed in past data. Both days keep a **Low** confidence tag and show the exact count of similar days seen in training.

## Explainability and Validation

Explanations come from SHAP TreeExplainer (LightGBM), learned coefficients (AutoReg) and source timestamps (Seasonal Naive). 38 counterfactual checks across 6 days (including 24, 25 and 26 December) all supported the stated direction (38 of 38). [test_leakage.py](test_leakage.py), [test_consistency.py](test_consistency.py) and [test_app.py](test_app.py) verify zero future leakage, file consistency and app stability.

## Run the Application

```bash
git clone https://github.com/VigneshwarRamadoss/Bike-Demand.git
cd Bike-Demand
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Reproduce the Forecasting Pipeline and Tests

```bash
python -m pip install -r requirements-training.txt -r requirements.txt
python forecast_pipeline.py
python -m pytest -v
```

## Demo Video

**Video:** [REPLACE WITH FINAL VIDEO LINK OR MP4 FILENAME]

The 3–5 minute demonstration covers a normal day, model switching, an unusual day, model comparison and tuning, explanation validation, and the leakage-prevention strategy.

See [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for the recording plan.
