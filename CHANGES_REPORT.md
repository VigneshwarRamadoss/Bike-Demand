# Changes Report — Calendar-Only Headline, Empirical Daily Ranges, and Holiday Fix

Every number in this report comes from one run of `forecast_pipeline.py` (verified against the CSV/JSON files by `test_consistency.py` and `reproduce.py`).

## 1. Headline Model Selection (Validation-Driven)

On the pre-test validation period (`6 Nov to 3 Dec 2012`), LightGBM using **calendar and holidays only** beat previous-day weather persistence (**45.53 vs 48.71 validation MAE**). Therefore, **Calendar and holidays only** is the headline model everywhere (app, README, metadata, reports, and tests).

Previous-day weather persistence is retained as a clearly labelled **forecast-time experiment**: it brings Christmas Day closer (`1,274` vs `1,443` against `1,013` actual), but is worse overall on both validation (`48.71` vs `45.53`) and held-out test (`45.76` vs `41.50`).

## 2. Empirical Daily 80% Prediction Range

Instead of summing hourly lower and upper bounds (which overestimates daily spread when hourly errors cancel out), the **daily 80% range** is now built from each model's own empirical 10th and 90th percentile **day-total errors** on the validation period, widened by `1 + 0.5 * (sqrt(8 / max(similar_days, 1)) - 1)` on rare calendar days (`< 8` similar days in past data).

Over the full 28-day untouched test period (`4 to 31 Dec 2012`):
- **LightGBM:** Daily coverage **71.43%** (`20/28` days), Hourly coverage **74.33%** (`498/670` hours). Coverage is below the 80% target on this 28-day test period; treat the range as an approximate guide.
- **AutoReg:** Daily coverage **78.57%** (`22/28` days), Hourly coverage **80.30%** (`538/670` hours).
- **Seasonal Naive:** Daily coverage **82.14%** (`23/28` days), Hourly coverage **86.27%** (`578/670` hours).

## 3. Holiday Fix & Pre-Test 13-Holiday Benchmark

The holiday fix combines `log1p(rentals)` target transform, holiday-aware lags, learned past holiday ratios from earlier dates only, and holiday sample weights (`3.0` holiday, `1.8` holiday week).

Across the 13 pre-test holidays ([holiday_evaluation.csv](holiday_evaluation.csv), expanding window), LightGBM mean MAE improved from **64.74 to 55.31** and mean forecast-over-actual ratio moved from **1.20 to 0.96**.

- **Tradeoff note:** On the previous-day weather experiment, the Christmas fix slightly worsened overall RMSE (`72.48` to `74.26`) while improving MAE (`46.20` to `45.76`). On the calendar-and-holidays headline model, both MAE (`41.50`) and RMSE (`64.84`) improved.
- **Christmas Eve limit:** Christmas Eve (`24 Dec 2012`, actual `920`) is still overestimated at **2,906** (headline) and **2,605** (previous-day weather experiment), with actual demand below the daily 80% range (`1,954 to 4,051`).

## 4. Held-Out Test Results (4 to 31 Dec 2012, 670 Observed Hours)

### Headline (Calendar and holidays only, forecast-time information only)

| Model | Val MAE | Test MAE | Test RMSE | Hourly coverage | Daily coverage | MAE vs. baseline | CPU time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (selected)** | **45.53** | **41.50** | **64.84** | 74.33% (498/670) | 71.43% (20/28) | **+33.99%** | 4.01 s |
| AutoReg | 57.87 | 51.61 | 84.59 | 80.30% (538/670) | 78.57% (22/28) | +17.91% | 0.33 s |
| Seasonal Naive (unchanged) | 80.53 | 62.88 | 110.18 | 86.27% (578/670) | 82.14% (23/28) | 0.00% | 0.11 s |

### Weather Versions Side by Side

| Weather input | Forecast-time only? | LightGBM Val MAE | LightGBM Test MAE | LightGBM Test RMSE | LightGBM 24 Dec | LightGBM 25 Dec |
|---|---|---:|---:|---:|---:|---:|
| **Calendar and holidays only (headline)** | Yes | **45.53** | **41.50** | **64.84** | 2,906 | 1,443 |
| Previous-day weather persistence (experiment) | Yes | 48.71 | 45.76 | 74.26 | 2,605 | 1,274 |
| *Simulated weather forecast, offline experiment* | **No** | *40.96* | *36.14* | *57.05* | *2,274* | *1,357* |

### Christmas Eve & Christmas Day (LightGBM Headline)

| Date | Actual (23 of 24 hours) | Original project | **Headline now** | Daily 80% range |
|---|---:|---:|---:|---|
| 24 Dec 2012 (Christmas Eve) | 920 | 4,582 | **2,906** | 1,954 to 4,051 |
| 25 Dec 2012 (Christmas Day) | 1,013 | 2,636 | **1,443** | 0 to 3,635 |

## 5. Tuning, Counterfactuals, and Reproducibility

- **Tuning ([tuning_summary.csv](tuning_summary.csv)):** Experiment 2 (`31 leaves, lr 0.05, 2 lags [24, 168]`) achieved the lowest validation MAE (`45.53` vs `45.62` for Exp 1). Added a `Note` column and explicit `Selected combination (Exp 2)` row so the table clearly shows what won.
- **Counterfactuals ([counterfactual_validation.csv](counterfactual_validation.csv)):** **26 of 26 supported** across 6 days (`4, 9, 16, 24, 25, 26 Dec 2012`), including holiday on/off checks on 24, 25, and 26 Dec.
- **Reproducibility:** Added [reproduce.py](reproduce.py) (reruns the pipeline in a temp directory and exits non-zero on any mismatch) and MIT [LICENSE](LICENSE).
- **Wording & App copy:** Fixed duplicate `"rentals"` text, replaced `"Tomorrow at a glance"` with `"Forecast for <date>"`, and kept `"expected rentals (demand estimate)"` and `"Check station stock before moving bikes."`
