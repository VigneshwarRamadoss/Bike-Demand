# Bike-Share Demand Planner with Explainable Forecasts

## Overview

A CPU-based forecasting and decision-support application that estimates hourly bike rentals for the next 24 hours and explains the estimate in plain language. It helps bike-share operators see when demand is likely to build and how uncertain the estimate is.

The forecast is an **expected rentals (demand estimate)**. The dataset contains hourly rental totals only, not station inventory, so the application does not say how many bikes to stock or move.

The Streamlit application provides a historical evaluation of the final 28 days of the UCI Bike Sharing Dataset (4–31 December 2012). It displays precomputed rolling forecasts, 10th–90th percentile prediction ranges, actual rental counts for retrospective comparison, model-specific explanations and a one-line summary for each day.

## Which weather input do the headline results use?

**The headline MAE, RMSE and range coverage use only information that is available at forecast time:**

- calendar and holiday flags (known in advance),
- rental counts that are at least 24 hours old, and
- **previous-day weather persistence**: the last weather observed before midnight is carried forward as the weather input for the whole target day. There is no real weather forecast in this dataset, so this is the only weather a real operator would have.

A second version, **"simulated weather forecast, offline experiment"**, adds seeded random noise to the **true** weather of the forecast day. A real operator would not have the true weather in advance, so this version is **not** available at forecast time. It is run for comparison only and is shown in a **separate table**; it is never used for headline numbers.

### Side by side (held-out test, 4–31 December 2012, 670 observed hours)

| Weather input | Available at forecast time? | LightGBM MAE | LightGBM RMSE | LightGBM range coverage | AutoReg MAE | AutoReg RMSE | AutoReg range coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| **Previous-day weather persistence (headline)** | Yes | **46.20** | **72.48** | 78.21% | **50.95** | **83.60** | 80.45% |
| Calendar and holidays only (no weather) | Yes | 50.99 | 83.11 | 82.54% | 51.61 | 84.59 | 79.55% |
| *Simulated weather forecast, offline experiment* | **No** (starts from true weather) | *46.92* | *71.78* | *83.28%* | *49.50* | *79.12* | *78.81%* |

Validation period (6 November – 3 December 2012), same three versions:

| Weather input | LightGBM MAE | LightGBM RMSE | AutoReg MAE | AutoReg RMSE |
|---|---:|---:|---:|---:|
| Previous-day weather persistence (headline) | 52.54 | 83.72 | 57.58 | 90.32 |
| Calendar and holidays only (no weather) | 52.74 | 84.91 | 57.87 | 90.75 |
| *Simulated weather forecast, offline experiment* | *44.61* | *71.11* | *58.20* | *88.96* |

Honest reading: on validation the simulated forecast looked much better for LightGBM (44.61 vs 52.54 MAE), but that advantage did not carry over to the test period (46.92 vs 46.20 MAE, RMSE 71.78 vs 72.48). Persistence weather helps LightGBM clearly on the test period compared with no weather (46.20 vs 50.99) but only marginally on validation (52.54 vs 52.74). Seasonal Naive uses no weather and is identical in every row (MAE 62.88, RMSE 110.18).

Noise sizes used by the offline experiment (dataset's 0–1 scales, seed 42): temperature SD 0.05 (about 2 °C), humidity SD 0.10 (about 10 percentage points), wind speed SD 0.09 (about 6 km/h), sky category correct 82% of the time and one category off 9% + 9%.

## Dataset and Evaluation Split

**Source:** [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), hourly records (`hour.csv`) and daily calendar (`day.csv`) from 2011–2012.

| Item | Details |
|---|---|
| Original hourly records | 17,379 |
| Missing hourly timestamps | 165 |
| Initial training period | 1 January 2011 – 5 November 2012 |
| Validation period | 6 November – 3 December 2012 |
| Final training period | 1 January 2011 – 3 December 2012 |
| Held-out test period | 4–31 December 2012 (28 days) |
| Forecast horizon | 24 hours, rolling |
| Test predictions per model | 672 |
| Observed test hours evaluated | 670 |

A complete hourly timeline is reconstructed before generating lag features. Missing actual rental counts remain unknown rather than being treated as zero. Two missing test observations are excluded from error calculations for all models.

## Forecasting Models

| Model | Method |
|---|---|
| Seasonal Naive (unchanged baseline) | Copies the same hour's rental count from the previous week (168-hour lag). If unavailable, uses the most recent matching weekday and hour. |
| LightGBM | Gradient-boosted trees using calendar and holiday features, previous-day weather and rental lags. |
| Seasonal AutoReg | Autoregression on rental counts 24, 48, 168 and 336 hours earlier, plus holiday flags, working day and previous-day weather as extra inputs. |

LightGBM and AutoReg predictions are clipped at zero. AutoReg fills missing historical values using earlier weekly or daily observations.

### Holiday and calendar inputs (all known in advance)

`holiday`, `workingday`, **day before a holiday**, **day after a holiday** and **holiday week** (Christmas–New Year, 24 Dec–2 Jan, and Thanksgiving Wednesday–Sunday). UCI marks only weekday-observed holidays, so fixed-date holidays that fall on a weekend (25 Dec 2011, 1 Jan 2011, 1 Jan 2012) were corrected to `holiday = 1`. Christmas Eve and Christmas Day 2012 are flagged correctly (24 Dec: day before a holiday, holiday week; 25 Dec: holiday, holiday week).

## Inputs Available at Forecast Time

Forecasts are issued at midnight at the start of the target day, assuming all previous-day hourly observations are available by then.

| Input | Available at forecast time? | Usage |
|---|---|---|
| Calendar, hour, weekday, month, year and season | Yes | Forecasting |
| Holiday, working-day, day-before / day-after-holiday and holiday-week flags | Yes | Forecasting |
| Rental counts at least 24 hours earlier | Yes | Forecasting |
| Previous day's last observed weather (persistence) | Yes | Forecasting (headline) |
| True weather of the target day | **No** | Excluded from headline results |
| Simulated forecast = true target-day weather + noise | **No** | Offline experiment only, separate table |
| Target-hour casual and registered rentals | No | Excluded |
| Target-hour total rentals | No | Training target and retrospective evaluation only |

### Rolling forecast protocol

1. Train and tune using only pre-test data.
2. Select the model and its settings using validation results.
3. Fit the final models using data before 4 December 2012.
4. Generate 24 predictions at each daily cutoff across the 28-day test period.
5. Allow completed test-day observations to become historical inputs for later forecasts, while keeping the trained model parameters fixed.
6. Compare predictions against available actual observations after forecasting.

[test_leakage.py](test_leakage.py) checks that changing any rental or weather value at or after the forecast time does not change the headline forecast for that day, that the persistence weather equals the last weather observed before midnight, and that the simulated version does depend on target-day truth (which is why it is offline only).

## Model Comparison and Selection

### Validation results (headline version)

| Model | MAE | RMSE |
|---|---:|---:|
| Seasonal Naive | 80.53 | 126.89 |
| LightGBM | **52.54** | **83.72** |
| AutoReg | 57.58 | 90.32 |

### Held-out test results, all 28 days (headline version)

| Model | MAE | RMSE | 80% range coverage | Avg. hourly range width | CPU time | MAE reduction vs. baseline |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal Naive | 62.88 | 110.18 | 84.93% (569/670) | 236.10 | 0.1010 s | — |
| LightGBM | **46.20** | **72.48** | 78.21% (524/670) | 144.63 | 0.6921 s | **26.52%** |
| AutoReg | 50.95 | 83.60 | 80.45% (539/670) | 167.70 | 0.4628 s | 18.96% |

For comparison, the original project (before holiday and weather inputs) scored MAE 62.88 / 57.11 / 57.76 and RMSE 110.18 / 92.68 / 93.88 for Seasonal Naive / LightGBM / AutoReg.

**Selected model: LightGBM.** It had the lowest validation MAE and RMSE and was selected before test evaluation. All metrics are over the same 670 observed hours of the full 28-day test period.

**Measured CPU time:** training plus rolling 28-day forecasts for all three models took 1.26 s (the whole pipeline, including tuning, three weather versions, SHAP and counterfactual checks, takes about 40 s; the limit is 600 s). Runtime varies by machine.

See [model_comparison.csv](model_comparison.csv), [validation_comparison.csv](validation_comparison.csv) and [weather_variant_comparison.csv](weather_variant_comparison.csv).

## Prediction Ranges

Each model gives a 10th–90th percentile range (target 80% coverage) for every hour:

- **LightGBM:** quantile LightGBM models, widened by a small padding calibrated on validation data only.
- **AutoReg and Seasonal Naive:** the 10th and 90th percentile of each hour's validation errors.

Coverage over the full test period is in the table above. LightGBM's range (78.21%) is slightly narrower than its 80% target: the range is a guide, not a guarantee. The app shows the range on the chart and says how wide it is for the selected day.

## Hyperparameter Tuning

Eight LightGBM configurations were compared on the validation period only, using the headline inputs (leaves 31 or 15, learning rate 0.05 or 0.10, 4 lags or 2 lags).

| Setting changed | Original value | Alternative | Validation MAE before | Validation MAE after |
|---|---|---|---:|---:|
| Number of leaves | 31 | 15 | 52.54 | 55.30 |
| Learning rate | 0.05 | 0.10 | 52.54 | 54.97 |
| Historical lags | 24, 48, 168, 336 | 24, 168 | 52.54 | 58.03 |

**Tuning did not help:** every change made validation MAE worse, so the original settings (31 leaves, learning rate 0.05, maximum depth 5, 200 rounds, lags 24, 48, 168, 336) were kept. See [tuning_results.csv](tuning_results.csv) and [tuning_summary.csv](tuning_summary.csv).

## Explainability

Explanations come from the selected model's actual behaviour, not an external language model, and update when the date or model changes.

| Model | Explanation method |
|---|---|
| LightGBM | SHAP TreeExplainer, with related features grouped into plain-language reasons, including holiday effects and previous-day weather. |
| Seasonal Naive | Historical rental counts and their source timestamps. |
| AutoReg | Learned coefficients multiplied by the model inputs. |

Reasons are expressed in rentals, for example "Christmas Day & holiday period: about 1,444 fewer rentals than a typical Tuesday". The comparable-day reference is the average forecast of four earlier non-holiday, non-holiday-week days with the same weekday. See [EXPLAINABILITY.md](EXPLAINABILITY.md).

## Explanation Validation

38 counterfactual checks on 6 days (4, 9, 16, 24, 25 and 26 December 2012) switch a cited factor (holiday flags, previous-day weather, or historical demand) to comparable regular-day values and re-run the models. All 38 moved the forecast in the direction the explanation stated. Example, LightGBM on 25 December: the model attributed −1,444 rentals to the holiday effect; switching the holiday flags off raised the forecast by 1,877 rentals. See [counterfactual_validation.csv](counterfactual_validation.csv).

These checks show the explanations match what the model does, not forecast accuracy or real-world causation.

## Forecast Reliability and Failure Case

Christmas week is the hardest period. LightGBM (headline) forecasts for the two days around Christmas:

| Date | Actual rentals (23 of 24 hours observed) | Original project | Now (headline) | Now: 80% daily range |
|---|---:|---:|---:|---|
| 24 Dec 2012 | 920 | 4,582 | 3,071 | 1,632–5,458 |
| 25 Dec 2012 | 1,013 | 2,636 | 2,009 | 949–5,925 |

The forecast for 25 December is now about 2.0 times the actual (it was 2.6 times) and the actual falls inside the range. On 24 December the forecast is still more than three times the actual and the actual is **below** the daily range. With only one earlier Christmas in the data, the model cannot fully learn the holiday drop. The app marks both days **Low confidence**.

## Streamlit Application

- A one-line summary at the top: busy or quiet compared with a typical day of the same weekday, peak hours, expected rentals (demand estimate) with its range, and confidence.
- Date picker covering 4–31 December 2012 and a model selector.
- Predicted versus actual hourly chart with the 10th–90th percentile range shaded, and how wide the range is for the day.
- MAE, RMSE and range coverage over the full 28-day test period.
- Top three peak hours, quantified reasons (holidays, previous-day weather, recent demand) and warnings for unusual days.
- Model comparison tab: headline table, weather versions side by side (offline experiment in a separate table), validation results and tuning.
- Explanation validation tab, filterable by date.

The app loads precomputed files; changing the date or model does not retrain anything.

## Run the Application

```bash
git clone https://github.com/VigneshwarRamadoss/Bike-Demand.git
cd Bike-Demand
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). The app runs directly from the committed CSV and JSON files.

## Reproduce the Forecasting Pipeline and Tests

```bash
python -m pip install -r requirements-training.txt -r requirements.txt
python forecast_pipeline.py     # regenerates every CSV/JSON the app reads (about 40 s on CPU)
python -m pytest -v             # leakage, consistency and app tests
```

`forecast_pipeline.py` downloads the UCI dataset to `data/` on first use. The older notebook [Bike_Demand_Forecasting.ipynb](Bike_Demand_Forecasting.ipynb) is the original exploratory version (calendar and lag features only); its results are superseded by `forecast_pipeline.py`. `requirements-training.txt` pins the library versions used for the results. `shap` is pinned to 0.51.0 (the newest release that installs on Python 3.11).

## Repository Structure

```text
Bike-Demand/
├── forecast_pipeline.py             # Training, evaluation, explanations (source of all results)
├── app.py                           # Streamlit application
├── test_leakage.py                  # Future-data leakage tests
├── test_consistency.py              # Files-agree and number-consistency tests
├── test_app.py                      # App smoke tests
├── forecasts.csv                    # 672 hourly rows; 3 models, ranges and actuals
├── explanations.json                # 84 day-model and 252 peak explanations
├── metadata.json                    # Selected model, settings, runtimes, file fingerprints
├── model_comparison.csv             # Held-out test results (headline)
├── validation_comparison.csv        # Validation and model selection results
├── weather_variant_comparison.csv   # Weather versions side by side
├── tuning_results.csv               # Eight tuning experiments
├── tuning_summary.csv               # Single-setting tuning changes
├── counterfactual_validation.csv    # Explanation validation evidence
├── requirements.txt                 # Application dependencies
├── requirements-training.txt        # Pipeline and test dependencies (pinned)
├── CHANGES_REPORT.md                # What changed, before/after, known limits
├── EXPLAINABILITY.md                # Explanation methodology and limitations
├── DEMO_SCRIPT.md                   # Demo recording plan
├── Bike_Demand_Forecasting.ipynb    # Original exploratory notebook
└── README.md                        # Project documentation
```

## Limitations

- The dataset has no archived weather forecasts. The headline uses previous-day weather carried forward, so unexpected weather changes cannot be detected in advance. The simulated weather forecast is an offline experiment only.
- Holiday and rare-day forecasts are still much less accurate than ordinary days (see Christmas above).
- The 80% ranges are approximate: LightGBM covered 78.21% of observed test hours.
- Tuning found no improvement over the original settings; the validation window is only 28 days.
- Missing historical observations require model-specific handling; imputation may add error.
- SHAP attributions describe model behaviour, not real-world causation.
- The four-day reference is a heuristic.
- The dataset holds system-wide hourly totals, not station inventory. The output is a demand estimate (expected rentals), not an instruction on how many bikes to stock or move.
- The application is a historical demonstration for the 28-day test period, not a live forecasting service.

## Demo Video

**Video:** [REPLACE WITH FINAL VIDEO LINK OR MP4 FILENAME]

The 3–5 minute demonstration covers a normal day, model switching, an unusual day, model comparison and tuning, explanation validation, and the leakage-prevention strategy.

See [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for the recording plan.

## References

- [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
- [Forecasting: Principles and Practice — Simple methods](https://otexts.com/fpp3/simple-methods.html)
- [Forecasting: Principles and Practice — Time series cross-validation](https://otexts.com/fpp3/tscv.html)
- [LightGBM — Parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
- [LightGBM — Parameter tuning](https://lightgbm.readthedocs.io/en/stable/Parameters-Tuning.html)
- [LightGBM — Python introduction](https://lightgbm.readthedocs.io/en/stable/Python-Intro.html)
- [Statsmodels — AutoReg](https://www.statsmodels.org/stable/generated/statsmodels.tsa.ar_model.AutoReg.html)
- [SHAP — TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)
- [Interpretable Machine Learning — SHAP](https://christophm.github.io/interpretable-ml-book/shap.html)
- [Interpretable Machine Learning — Counterfactual explanations](https://christophm.github.io/interpretable-ml-book/counterfactual.html)
- [Streamlit — Date input](https://docs.streamlit.io/develop/api-reference/widgets/st.date_input)
- [Streamlit — Caching](https://docs.streamlit.io/develop/concepts/architecture/caching)
