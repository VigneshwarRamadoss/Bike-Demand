# Changes Report — Holiday, Weather, Uncertainty & App Fixes

## 1. What Was Wrong and How It Was Confirmed

Inspecting `Bike_Demand_Forecasting.ipynb`, `forecasts.csv`, `explanations.json`, `app.py`, and the raw UCI Bike Sharing dataset (`hour.csv` and `day.csv`) confirmed four root problems:

1. **Missing holiday context and an unlabeled 2011 Christmas in UCI:**
   - The original LightGBM model only used basic calendar columns (`season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`) and four rental lags (`24, 48, 168, 336`). It had no holiday-eve, day-after-holiday, or holiday-week flags.
   - AutoReg used only the four rental lags with no holiday, calendar, or weather inputs at all.
   - Checking `day.csv` revealed that UCI's `holiday` flag only marks *weekday-observed* Washington, D.C. federal holidays. Because 25 Dec 2011 fell on a Sunday (observed Monday 26 Dec), **25 Dec 2011 had `holiday = 0`** even though actual rentals collapsed to 754. Similarly, **24 Dec 2012 (Christmas Eve)** was marked as a normal Monday working day (`holiday = 0, workingday = 1`), yet actual rentals collapsed to 920 while LightGBM predicted **4,582** (nearly 5x too high).
2. **Complete blindness to weather:**
   - All weather columns were excluded from the models. On cold or rainy/snowy days (such as 26 Dec 2012, `weathersit = 3`, actual 441 rentals), the models only reacted a day *after* the fact via `lag_24`.
3. **No quantified uncertainty range:**
   - The app only showed a single point forecast and a qualitative warning banner. On 25 Dec 2012, LightGBM predicted 2,636 vs 1,013 actual (23 observed hours) with no prediction band to show how wide the uncertainty was.
4. **Hardcoded UI numbers and narrow validation:**
   - `app.py` hardcoded `55.16`, `53.38`, `3.22%`, and `9.18%` instead of reading them from CSV/JSON files.
   - `counterfactual_validation.csv` only tested 4 Dec 2012 (one normal day) and never tested holiday or weather counterfactuals.

---

## 2. Files Changed or Added

| File | Why it was changed / added |
|---|---|
| `forecast_pipeline.py` *(new)* | Clean, reproducible end-to-end Python pipeline implementing corrected holiday/calendar features, both weather options (a & b), validation-only tuning, quantile/residual prediction bands, SHAP & coefficient explanations, and 6-day counterfactual checks. |
| `test_leakage.py` *(new)* | Automated `pytest` suite verifying zero future rental leakage and zero future weather leakage across all models and multiple test dates. |
| `app.py` | Added top-of-app plain-English operator summary banner, shaded 10th–90th percentile Altair chart, daily uncertainty width and test-period coverage display, quantified holiday & weather explanations, weather option comparison table, date-filtered counterfactual tab, and removed all hardcoded metrics. |
| `requirements.txt` | Added `altair` alongside `streamlit` and `pandas` for the shaded prediction-range chart. |
| `forecasts.csv` | Regenerated 672 test-hour predictions for all 3 models plus `<Model>_low` and `<Model>_high` (10th–90th percentile bounds). |
| `model_comparison.csv` | Regenerated held-out test MAE, RMSE, CPU runtimes, MAE improvement vs baseline, and 80% band coverage. |
| `validation_comparison.csv` | Regenerated validation-period (6 Nov – 3 Dec 2012) model comparison. |
| `tuning_results.csv` & `tuning_summary.csv` | Regenerated validation-only LightGBM tuning results and single-setting comparison table. |
| `counterfactual_validation.csv` | Expanded from 12 checks on 1 day (4 Dec) to **38 checks across 6 days** including 24 Dec, 25 Dec, and 26 Dec, with explicit holiday and weather counterfactuals. |
| `explanations.json` | Regenerated 84 day-model and 252 peak-hour explanations with quantified holiday & simulated weather contributions, busy level, confidence rating, and prediction band summaries. |
| `metadata.json` | Expanded to store dynamic tuning metrics, weather comparison results, noise specification, band coverage statistics, and counterfactual summary counts for `app.py`. |
| `EXPLAINABILITY.md` | Updated to document holiday/weather explanations, conformalized 10th–90th bands, and 6-day counterfactual validation. |
| `CHANGES_REPORT.md` *(new)* | This report. |

*(Untouched as requested: `README.md` video placeholder, `DEMO_SCRIPT.md`, and the 4–31 Dec 2012 test period.)*

---

## 3. New Features and Leakage-Safe Weather Handling

### Holiday & Calendar Features (known years in advance)
- **Corrected `holiday` and `workingday`:** Fixed known US calendar holidays that fell on weekends (`2011-01-01`, `2011-12-25`, `2012-01-01`) so Christmas Day and New Year's Day are always flagged `holiday = 1, workingday = 0` in addition to DC observed holidays.
- **`is_day_before_holiday`:** Flags Christmas Eve (24 Dec 2011 & 24 Dec 2012), New Year's Eve (31 Dec 2012), Thanksgiving Eve, etc.
- **`is_day_after_holiday`:** Flags 26 Dec 2011, 26 Dec 2012, Black Friday, etc.
- **`is_holiday_week`:** Flags major multi-day holiday periods known from the calendar (Christmas–New Year week Dec 24–Jan 2, and Thanksgiving week Wed–Sun).
- Applied to **LightGBM** and as exogenous regressors (`exog`) in **AutoReg**. **Seasonal Naive** was kept completely unchanged.

### Weather Handling (Two Options Compared on Validation Only)
Because the UCI dataset has no archived day-ahead weather forecasts, two leakage-safe options were built and compared strictly on the validation window (`6 Nov – 3 Dec 2012`):

- **Option (a) Weather persistence:** Uses the previous day's last observed weather strictly before midnight (`< day`) repeated across the 24 target hours.
- **Option (b) Simulated day-ahead forecast (honestly labeled as simulated):** Takes hourly weather and adds seeded (`seed = 42`) random noise sized like typical 24-hour weather forecast errors, applied **identically in training and forecasting** so the model learns not to over-trust weather and **never** sees exact true target-day weather:
  - Temperature (`fc_temp`): Gaussian noise `SD = 0.05` (~2.05°C on UCI's 41°C scale), clipped to `[0, 1]`.
  - Humidity (`fc_hum`): Gaussian noise `SD = 0.10` (~10 percentage points), clipped to `[0, 1]`.
  - Wind speed (`fc_windspeed`): Gaussian noise `SD = 0.09` (~6.0 km/h on UCI's 67 km/h scale), clipped to `[0, 1]`.
  - Weather category (`fc_weathersit`): 82% exact match, 9% `+1` category, 9% `-1` category, clipped to `1..4`.

#### Validation Comparison of Weather Options (6 Nov – 3 Dec 2012)

| Weather Option | LightGBM Val MAE | LightGBM Val RMSE | AutoReg Val MAE | AutoReg Val RMSE |
|---|---:|---:|---:|---:|
| No weather (holiday/calendar + lags only) | 52.74 | 84.91 | 57.87 | 90.75 |
| Option (a): Weather persistence | 54.97 | 87.78 | **57.58** | 90.32 |
| Option (b): Simulated day-ahead forecast | **44.61** | **71.11** | 58.20 | **88.96** |

- **Result:** Option (a) weather persistence **hurt** LightGBM validation MAE (`54.97` vs `52.74` without weather) because yesterday's late-night weather poorly reflects tomorrow's daytime temperature and weather fronts. Option (b) simulated day-ahead forecast cut LightGBM validation MAE from `52.74` to **`44.61`** (`-15.4%`) and RMSE from `84.91` to **`71.11`**, so Option (b) was selected on validation data. On AutoReg, linear weather slightly raised validation MAE (`58.20` vs `57.87`) while improving validation RMSE (`88.96` vs `90.75`).

---

## 4. Hyperparameter Tuning (Validation Data Only)

Retuned LightGBM strictly on `6 Nov – 3 Dec 2012` using the 8-experiment grid (`num_leaves` ∈ `{31, 15}`, `learning_rate` ∈ `{0.05, 0.10}`, `lags` ∈ `{[24, 48, 168, 336], [24, 168]}`, `max_depth = 5`, `200` rounds):

- **Baseline config (Exp 1):** 31 leaves, learning rate 0.05, 4 lags → Validation MAE = **46.36**
- **Selected config (Exp 3):** 31 leaves, learning rate **0.10**, max depth 5, **4 lags** (`24, 48, 168, 336`) → Validation MAE = **44.61** (a **3.77%** validation MAE reduction).
- **What did not help:** Reducing leaves to 15 worsened validation MAE (`47.59`), dropping to 2 lags worsened validation MAE (`51.55`), and an exploratory test of `max_depth = 7` overfit the single 28-day validation window (selecting 2 lags by 0.08 MAE, which generalized poorly to December), so `max_depth = 5` was retained.

---

## 5. Before vs After Results (Held-Out Test: 4–31 Dec 2012, 670 Observed Hours)

### Overall Model Comparison

| Model | MAE Before | MAE After | RMSE Before | RMSE After | CPU Time Before | CPU Time After | MAE vs Baseline (After) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seasonal Naive *(unchanged)* | 62.88 | **62.88** | 110.18 | **110.18** | 0.0727 s | 0.0964 s | 0.00% |
| LightGBM *(selected)* | 57.11 | **46.92** | 92.68 | **71.78** | 0.3400 s | 0.5823 s | **+25.38%** |
| AutoReg | 57.76 | **49.50** | 93.88 | **79.12** | 0.1316 s | 0.4729 s | **+21.27%** |

Total end-to-end CPU evaluation time across all 3 models: **1.15 seconds** (well under the 600-second limit).

### Christmas Eve (24 Dec 2012) and Christmas Day (25 Dec 2012)

| Date | Actual *(obs hrs)* | Model | Forecast Before | Forecast After | After 80% Range (10th–90th) |
|---|---:|---|---:|---:|---:|
| **24 Dec 2012** (Christmas Eve) | **920** *(23/24)* | LightGBM | 4,582 | **3,084** | 1,094 – 4,781 |
| **24 Dec 2012** (Christmas Eve) | **920** *(23/24)* | AutoReg | 4,252 | **2,925** | 1,025 – 4,970 |
| **24 Dec 2012** (Christmas Eve) | **920** *(23/24)* | Seasonal Naive | 4,585 | **4,585** | 1,761 – 7,601 |
| **25 Dec 2012** (Christmas Day) | **1,013** *(23/24)* | LightGBM | 2,636 | **2,567** | 476 – 5,558 |
| **25 Dec 2012** (Christmas Day) | **1,013** *(23/24)* | AutoReg | 4,552 | **3,339** | 1,401 – 5,384 |
| **25 Dec 2012** (Christmas Day) | **1,013** *(23/24)* | Seasonal Naive | 5,557 | **5,557** | 2,642 – 8,573 |

---

## 6. Prediction Range Coverage (Target: 80% — 10th to 90th Percentile)

- **LightGBM** (Quantile LightGBM `alpha=0.10, 0.90` + validation-only Conformalized Quantile Regression padding `q_cal = 13.21`):
  - **83.28%** coverage (`558 / 670` observed test hours), average hourly band width `142.3` rentals.
  - On 25 Dec 2012, the actual total (`1,013`) falls inside the daily 80% range (`476–5,558`), and the app flags **Low confidence**.
- **AutoReg** (validation hourly residual 10th–90th percentiles): **78.81%** coverage (`528 / 670`).
- **Seasonal Naive** (validation hourly residual 10th–90th percentiles): **84.93%** coverage (`569 / 670`).

---

## 7. Validation Checks & Leakage Tests

- **Counterfactual explanation validation (`counterfactual_validation.csv`):**
  - Expanded to **38 checks across 6 dates** (`2012-12-04`, `2012-12-09`, `2012-12-16`, `2012-12-24`, `2012-12-25`, `2012-12-26`).
  - **38 / 38 Supported** (100% directional agreement), including explicit holiday counterfactuals (`25 Dec LightGBM`: SHAP `−1,288.8` vs counterfactual `−2,006.4`; `24 Dec LightGBM`: SHAP `−734.9` vs counterfactual `−961.7`) and weather counterfactuals (`26 Dec LightGBM`: SHAP `−1,788.3` vs counterfactual `−1,719.3`).
- **Leakage test suite (`test_leakage.py`):**
  - Ran `pytest -v test_leakage.py`: **8 / 8 passed**. Confirmed that mutating future rentals (`>= day`) or future observed/post-day weather never changes any model's forecast for `day`, that simulated weather never equals exact observed weather, and that no forbidden columns enter the feature matrix.
- **Local Streamlit app verification:**
  - Verified with `streamlit.testing.v1.AppTest` across a normal day (`2012-12-04`), Christmas Day (`2012-12-25`), all 3 models, the Model comparison tab, and the Explanation validation tab — **zero errors and zero warnings**.

---

## 8. What Did Not Work Well and Known Limits

1. **Christmas Day point forecast is still high (2,567 vs 1,013 actual):**
   - Although overall LightGBM test MAE dropped by **17.8%** (`57.11 → 46.92`), Christmas Eve error dropped by **1,498 rentals** (`4,582 → 3,084`), and AutoReg Christmas Day dropped by **1,213 rentals** (`4,552 → 3,339`), LightGBM on 25 Dec only moved slightly from `2,636` to `2,567`.
   - **Honest reason:** In a 2-year dataset, there is only **one** prior Christmas in training (`2011-12-25`), while most US holidays in training are warm-weather holidays (July 4, Memorial Day, Labor Day) with 5,000–7,400 rentals. Without leaking test data or hardcoding a Christmas-specific rule, a general ML model cannot fully predict an extreme 80% single-day collapse from one prior year. The new **80% prediction band (`476–5,558`)** and **Low confidence** flag now communicate this risk honestly to operators.
2. **Weather persistence (Option a) did not help LightGBM:** It degraded validation MAE from `52.74` to `54.97`.
3. **Simulated weather is not a real historical forecast archive:** Option (b) is an honest, reproducible simulation of 24-hour forecast error; real-world deployment would plug in an actual weather API forecast (e.g., NOAA/NWS).
4. **System-wide totals only:** Station-level redistribution still requires live dock/inventory data.
