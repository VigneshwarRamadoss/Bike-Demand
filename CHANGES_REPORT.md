# Changes Report — Holiday and Weather Inputs, Prediction Ranges, Honest Labelling

Every number in this report comes from one run of `forecast_pipeline.py` (run id in `metadata.json`) and is checked against the output files by `test_consistency.py`.

## 0. Latest update: setup fixes and honest weather labelling

**A correction to the previous version of this report.** The previous version used a "simulated weather forecast" (true weather of the forecast day plus random noise) for the headline MAE and RMSE. A real operator would not have that information in advance, so it was not a fair headline. The headline now uses **only information available at forecast time**, and the simulated version is shown as **"simulated weather forecast, offline experiment"** in a separate table. As a result the headline LightGBM numbers changed slightly (MAE 46.92 → 46.20, RMSE 71.78 → 72.48, range coverage 83.28% → 78.21%). The LightGBM forecast for 25 Dec moved from 2,567 to 2,009 (actual 1,013) and for 24 Dec from 3,084 to 3,071 (actual 920); see section 6. In this run the simulated version did not beat the forecast-time version on the test period.

What was fixed in this update:

| Item | Result |
|---|---|
| Editor errors "Cannot find module lightgbm, shap, statsmodels" | Cause: no project environment. Created `.venv` in the project folder, installed `requirements-training.txt` and `requirements.txt`, and set `.vscode/settings.json` → `python.defaultInterpreterPath`. All imports resolve in that interpreter. |
| `shap==0.54.1` would not install | It needs Python 3.12 or newer; this machine has 3.11. Changed to `shap==0.51.0` (newest that installs on 3.11). Other pins unchanged. Added `pytest==9.2.0`. |
| Download URL bug in my pipeline | The UCI link had a typo; fixed. The dataset is cached in `data/` (not committed). |
| Tests pointed at a file in my scratch folder | Removed; tests now use `data/` (auto-download). |
| Headline weather | Now previous-day persistence (forecast-time information only). Simulated version moved to a separate table. |
| "How many bikes" wording | Replaced everywhere with "expected rentals (demand estimate)". |
| MAE, RMSE and range coverage | Reported over the full 28 days (section 5). |
| Stale files | All outputs regenerated in one run and fingerprinted in `metadata.json`; `test_consistency.py` fails if any file is stale. README was stale (still showed the original numbers) and is now updated. |

## 1. What was wrong originally and how it was confirmed

1. **Holiday blindness.** The original LightGBM had only basic calendar columns and four rental lags; AutoReg had only lags. UCI marks only weekday-observed holidays, so 25 Dec 2011 (a Sunday) had `holiday = 0` although rentals fell to 754, and Christmas Eve 2012 looked like a normal working Monday: LightGBM forecast 4,582 against 920 actual. Confirmed by reading `day.csv` and the original `forecasts.csv`.
2. **No weather.** All weather was excluded; the models only reacted a day late through `lag_24`.
3. **No uncertainty.** The app showed a single number and a warning banner. On 25 Dec 2012 LightGBM forecast 2,636 against 1,013 actual.
4. **Hardcoded numbers and thin validation.** `app.py` hardcoded the tuning MAE values and percentages, and the counterfactual checks covered only 4 Dec.

## 2. Files changed

| File | What and why |
|---|---|
| `forecast_pipeline.py` | New. One reproducible pipeline: features, three weather versions, validation-only tuning, ranges, explanations, counterfactual checks, all output files. |
| `app.py` | One-line summary at the top; shaded range chart; weather labels; separate offline-experiment table; no hardcoded numbers; 28-day MAE, RMSE and coverage; new wording. |
| `test_leakage.py` | New. Future rental and future weather tests (headline), plus a test that documents why the simulated version is offline only. |
| `test_consistency.py` | New. Checks that all files come from the same run and agree, and that the docs quote the same numbers. |
| `test_app.py` | New. App smoke tests (normal day, 25 Dec, all models, all tabs, wording). |
| `forecasts.csv`, `model_comparison.csv`, `validation_comparison.csv`, `tuning_results.csv`, `tuning_summary.csv`, `counterfactual_validation.csv`, `explanations.json`, `metadata.json` | Regenerated in one run. |
| `weather_variant_comparison.csv` | New. Weather versions side by side. |
| `README.md`, `EXPLAINABILITY.md`, `CHANGES_REPORT.md` | Rewritten to match the run. The README video placeholder was not touched. |
| `requirements.txt`, `requirements-training.txt` | Added altair; pinned pytest; changed shap pin (above). |
| `.gitignore`, `.vscode/settings.json` | `.venv/` and `data/` ignored; editor uses `.venv`. |

Not touched: `DEMO_SCRIPT.md` (its numbers are from the original project), the README video placeholder, the old notebook, the 4–31 Dec test period, and the Seasonal Naive baseline.

## 3. Features and how weather is handled without leaking

**Holiday and calendar inputs (known in advance):** holiday, working day, day before a holiday, day after a holiday, holiday week (24 Dec–2 Jan and Thanksgiving Wed–Sun). Fixed-date holidays on weekends were corrected. Checked: 24 Dec 2012 is day-before-holiday and holiday-week; 25 Dec 2012 is holiday and holiday-week. Used by LightGBM and AutoReg.

**Weather, three versions compared (the dataset has no historical forecasts):**

| Version | Available at forecast time? | Used for |
|---|---|---|
| **Previous-day weather persistence**: last weather observed before midnight, carried across the day | **Yes** | **Headline** |
| Calendar and holidays only (no weather) | Yes | Reference row |
| **Simulated weather forecast, offline experiment**: true weather of the forecast day plus seeded noise (seed 42; temperature SD 0.05, humidity SD 0.10, wind SD 0.09 on 0–1 scales; sky category 82% exact, ±1 category 9% each way). Same noise in training. | **No** (starts from true target-day weather) | Separate table only |

Leakage tests: changing rentals or weather at or after the forecast time does not change the headline forecast; persistence weather equals the last observation before midnight; the simulated version does change when target-day truth changes (confirming it must not be a headline).

## 4. Tuning (validation period only, headline inputs)

Eight settings tried (leaves 31 or 15; learning rate 0.05 or 0.10; 4 lags or 2 lags). **Tuning did not help:** the original settings were best (validation MAE 52.54). Alternatives scored 55.30 (15 leaves), 54.97 (learning rate 0.10) and 58.03 (2 lags). Original settings kept. The test period was never used for tuning or model selection.

## 5. Results over the full 28-day test period (4–31 Dec 2012, 670 observed hours)

### Headline (forecast-time information only) versus the original project

| Model | MAE before | **MAE now** | RMSE before | **RMSE now** | Range coverage now | CPU time before | CPU time now |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seasonal Naive (unchanged) | 62.88 | **62.88** | 110.18 | **110.18** | 84.93% (569/670) | 0.0727 s | 0.1010 s |
| LightGBM (selected on validation) | 57.11 | **46.20** | 92.68 | **72.48** | 78.21% (524/670) | 0.3400 s | 0.6921 s |
| AutoReg | 57.76 | **50.95** | 93.88 | **83.60** | 80.45% (539/670) | 0.1316 s | 0.4628 s |

LightGBM is 26.52% better than Seasonal Naive on MAE (was 9.18%); AutoReg 18.96% (was 8.14%). "Before" had no prediction range. Average hourly range width: 144.63 (LightGBM), 167.70 (AutoReg), 236.10 (Seasonal Naive).

Validation (6 Nov–3 Dec): LightGBM 52.54 MAE / 83.72 RMSE; AutoReg 57.58 / 90.32; Seasonal Naive 80.53 / 126.89.

### Runtime

Training plus rolling 28-day forecasts for all three models: **1.26 s** CPU. Whole `forecast_pipeline.py` (three weather versions, tuning, SHAP, 38 counterfactual checks, writing files): about 37 s inside the script, 44.8 s wall clock including Python start-up on this machine. Limit: 10 minutes.

### Weather versions side by side (test; the offline experiment is a separate row group)

| Weather input | Forecast-time only? | LightGBM MAE | LightGBM RMSE | LightGBM coverage | AutoReg MAE | AutoReg RMSE | AutoReg coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| **Previous-day persistence (headline)** | Yes | **46.20** | **72.48** | 78.21% | **50.95** | **83.60** | 80.45% |
| Calendar and holidays only | Yes | 50.99 | 83.11 | 82.54% | 51.61 | 84.59 | 79.55% |
| *Simulated weather forecast, offline experiment* | **No** | *46.92* | *71.78* | *83.28%* | *49.50* | *79.12* | *78.81%* |

Validation MAE for the same rows (LightGBM / AutoReg): persistence 52.54 / 57.58; calendar only 52.74 / 57.87; simulated 44.61 / 58.20. On validation the simulated forecast looked far better for LightGBM, but on the test period it was no better than persistence (MAE 46.92 vs 46.20). Persistence beat "no weather" clearly on the test period (46.20 vs 50.99) but only slightly on validation (52.54 vs 52.74), so the weather benefit is real on test but small and not proven on this short validation window.

## 6. Christmas Eve and Christmas Day (LightGBM headline unless stated)

| Date | Actual (23 of 24 hours observed) | Original project | **Now** | Now: 80% daily range |
|---|---:|---:|---:|---|
| 24 Dec 2012 | 920 | 4,582 | **3,071** | 1,632–5,458 |
| 25 Dec 2012 | 1,013 | 2,636 | **2,009** | 949–5,925 |

Other models on 24 / 25 Dec (24-hour totals): AutoReg 3,586 / 3,431 (original 4,252 / 4,552); Seasonal Naive 4,585 / 5,557 (unchanged). Offline experiment, LightGBM: 3,084 / 2,567.

The 25 Dec forecast is now about 2.0 times the actual (was 2.6 times) and the actual lies inside the range. The 24 Dec forecast is still more than 3 times the actual, and the actual is **below** the daily range. LightGBM's 25 Dec hourly MAE is 45.86 and RMSE 64.08 (23 hours), against 71.83 and 98.26 originally. This is one day each, not a general result.

## 7. Prediction range coverage (10th–90th percentile, target 80%)

Over all 28 days (670 observed hours): LightGBM 78.21% (524/670), AutoReg 80.45% (539/670), Seasonal Naive 84.93% (569/670). LightGBM is slightly under the 80% target.

## 8. Validation checks and test results

- **Counterfactual explanation checks:** 38 checks on 6 days (4, 9, 16, 24, 25, 26 Dec), including holiday and weather factors. **38 of 38 supported** the stated direction. Example: LightGBM on 25 Dec attributed −1,444 rentals to the holiday; switching the holiday flags off raised the forecast by 1,877.
- **Leakage tests, consistency tests, app tests:** see the pytest result in section 9.
- **Consistency:** `metadata.json` holds a fingerprint of every output file; `test_consistency.py` fails if any file was changed or is stale, recomputes MAE, RMSE and coverage from `forecasts.csv`, checks the explanation totals against the forecasts, and checks that the docs quote the same numbers. AutoReg's hand-written forecast also equals statsmodels' own forecast.

## 9. Environment and run results

| Step | Result |
|---|---|
| `.venv` and install of both requirements files | Passed (`pandas 2.2.3`, `numpy 2.4.6`, `lightgbm 4.6.0`, `statsmodels 0.15.0`, `shap 0.51.0`, `streamlit 1.68.0`, `altair 6.4.0`, `pytest 9.2.0`) |
| `python forecast_pipeline.py` | Passed, no errors; 1.26 s CPU for 28-day train+forecast (3 models), 44.8 s wall clock |
| `python -m pytest` | **31 passed, 0 failed, 0 skipped** in 15.25 s (`test_app.py`, `test_consistency.py`, `test_leakage.py`) |
| `streamlit run app.py` | Passed (`/_stcore/health` HTTP 200 `ok`, home page HTTP 200) |

## 10. What did not work and known limits

1. **Christmas is still poorly forecast.** Only one earlier Christmas exists in the data. 24 Dec is still over 3× the actual and below the range.
2. **Tuning did not help** with forecast-time inputs; the original settings stayed.
3. **Weather adds a modest gain.** The test-period gain from persistence weather (46.20 vs 50.99 MAE) was not matched on validation (52.54 vs 52.74). A real weather forecast could help more; the simulated experiment suggests it would on validation but not on test.
4. **Range coverage is approximate** (LightGBM 78.21% vs 80% target).
5. **`shap` is pinned to 0.51.0**, not 0.54.1 (needs Python 3.12). The earlier notebook run used other library versions; `forecast_pipeline.py` results were identical when re-run on the pinned versions for the simulated variant.
6. **Demand estimate only.** No station inventory exists in the data, so nothing here says how many bikes to stock or move.
7. **Not updated:** `DEMO_SCRIPT.md` still quotes the original project's numbers, and the old notebook still holds the original pipeline.
8. **Small wording issue:** a caution line can read "1 historical rental inputs were missing" (singular/plural).
