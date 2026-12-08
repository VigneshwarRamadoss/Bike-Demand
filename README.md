# Bike-Share Demand Planner with Explainable Forecasts

## Overview

A CPU-based forecasting and decision-support application that predicts hourly bike rentals for the next 24 hours and explains the predictions in plain language. It helps bike-share operators prepare for demand peaks and decide when to review station inventories.

The Streamlit application provides a historical evaluation of the final 28 days of the UCI Bike Sharing Dataset. It displays precomputed rolling forecasts, actual rental counts for retrospective comparison, model-specific explanations and operational recommendations.

## Dataset and Evaluation Split

**Source:** [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), hourly records (`hour.csv`) from 2011–2012. Calendar information from `day.csv` is used to restore calendar features for missing hourly timestamps; daily rental counts and observed weather are not used as forecasting inputs.

| Item | Details |
|---|---|
| Original hourly records | 17,379 |
| Missing hourly timestamps | 165 |
| Initial training period | 1 January 2011 – 5 November 2012 |
| Validation period | 6 November – 3 December 2012 |
| Final training period | 1 January 2011 – 3 December 2012 |
| Held-out test period | 4–31 December 2012 |
| Forecast horizon | 24 hours |
| Test predictions per model | 672 |
| Observed test hours evaluated | 670 |

A complete hourly timeline is reconstructed before generating lag features. Missing actual rental counts remain unknown rather than being treated as zero. Two missing test observations are excluded from error calculations for all models.

## Forecasting Models

| Model | Method |
|---|---|
| Seasonal Naive | Copies the same hour's rental count from the previous week (168-hour lag). If unavailable, uses the most recent available matching weekday and hour. |
| LightGBM | Gradient-boosted regression trees using calendar features and historical rental demand. |
| Seasonal AutoReg | Classical autoregression using learned weights for rental counts 24, 48, 168 and 336 hours earlier. |

LightGBM handles missing input values natively. AutoReg fills missing historical values using earlier weekly or daily observations, then forward-filling if necessary. Predictions from the learned models are clipped at zero to prevent negative rental counts.

## Inputs Available at Forecast Time

Forecasts are issued at midnight at the start of the target day, assuming all previous-day hourly observations are available by then. All 24 hourly predictions are generated using information available before that cutoff.

| Input | Available at forecast time? | Usage |
|---|---|---|
| Calendar, hour, weekday, month, year and season | Yes | Forecasting |
| Holiday and working-day status | Yes | Forecasting |
| Rental counts at least 24 hours earlier | Yes | Forecasting |
| Previous-day observed weather | Yes | Reliability warnings only |
| Target-day observed weather, temperature, humidity and wind speed | No | Excluded |
| Target-hour casual and registered rentals | No | Excluded |
| Target-hour total rentals | No | Training target and retrospective evaluation only |
| Record identifier | Not needed | Excluded |

Casual and registered rental counts are excluded because their sum directly reveals the target rental count (`cnt`). The dataset contains observed weather, not archived day-ahead weather forecasts, so future observed weather is never used in predictions or forecast-time warnings.

### Rolling forecast protocol

1. Train and tune using only pre-test data.
2. Select the model and its configuration using validation results.
3. Fit the final models using data before 4 December 2012.
4. Generate 24 predictions at each daily cutoff across the 28-day test period.
5. Allow completed test-day observations to become historical inputs for later forecasts, while keeping the trained model parameters fixed.
6. Compare predictions against available actual observations after forecasting.

The notebook includes checks that modifying future rental observations does not change forecasts at the first test cutoff, and that modifying future observed weather does not change the corresponding reliability assessment.

## Model Comparison and Selection

### Validation results

| Model | MAE | RMSE |
|---|---:|---:|
| Seasonal Naive | 80.53 | 126.89 |
| LightGBM | **53.38** | **84.18** |
| AutoReg | 60.44 | 95.04 |

### Held-out test results

| Model | MAE | RMSE | Total CPU time | MAE reduction vs. baseline |
|---|---:|---:|---:|---:|
| Seasonal Naive | 62.88 | 110.18 | 0.0727 s | — |
| LightGBM | **57.11** | **92.68** | 0.3400 s | **9.18%** |
| AutoReg | 57.76 | 93.88 | 0.1316 s | 8.14% |

MAE measures average absolute hourly prediction error in rental units. RMSE penalizes larger errors more heavily. Lower values are better for both metrics. All test metrics are calculated over the same 670 observed hours.

**Selected model: LightGBM.** It achieved the lowest validation MAE and RMSE and was selected before final test evaluation. It also achieved the lowest test errors, reducing MAE by 9.18% relative to Seasonal Naive.

AutoReg was faster and nearly as accurate on the test period. LightGBM is more complex, but its low runtime, ability to use calendar information and support for model-specific explanations justify its selection for the planner.

**Measured total CPU evaluation time: 0.5495 seconds**, including final model training and rolling forecast evaluation for all three models, within the 600-second constraint. This recorded Colab runtime excludes hyperparameter tuning, SHAP computations and application export. Runtime may vary across machines.

See [model_comparison.csv](model_comparison.csv) and [validation_comparison.csv](validation_comparison.csv) for full results.

## Hyperparameter Tuning

Eight LightGBM configurations were compared using rolling forecasts on the validation period only.

| Setting changed | Original value | Alternative | MAE before | MAE after |
|---|---|---|---:|---:|
| Number of leaves | 31 | 15 | 55.16 | 54.35 |
| Learning rate | 0.05 | 0.10 | 55.16 | 53.38 |
| Historical lags | 24, 48, 168, 336 | 24, 168 | 55.16 | 56.57 |

Each row compares one change against the original configuration. The final configuration was selected from all eight combinations, ranked by validation MAE, then RMSE and runtime.

**Selected configuration:** 31 leaves, learning rate 0.10, maximum depth 5, 200 boosting rounds, and rental lags of 24, 48, 168 and 336 hours.

Validation MAE improved from 55.16 to 53.38, a reduction of approximately **3.22%**. The configuration with the lowest MAE did not have the lowest RMSE among all tuning experiments; MAE was the primary selection metric.

See [tuning_results.csv](tuning_results.csv) for all eight experiments and [tuning_summary.csv](tuning_summary.csv) for the single-setting comparisons.

## Explainability

Explanations are derived from the selected model's actual behavior, rather than generated by an external language model.

| Model | Explanation method |
|---|---|
| LightGBM | SHAP TreeExplainer, with related features grouped into plain-language reasons. |
| Seasonal Naive | Historical rental counts and their source timestamps. |
| AutoReg | Learned coefficients multiplied by historical rental inputs. |

Four earlier non-holiday days with the same weekday form the comparable-day reference. Their predictions are calculated retrospectively using the fixed model. Differences in model contributions explain why the selected day's forecast is above or below this reference.

Hourly contribution differences are aggregated for the daily explanation. The three highest predicted hours receive individual explanations and quantified reasons. Numerical consistency checks verify that contribution differences reconstruct the corresponding forecast differences, including any adjustment for clipping negative predictions.

Python templates present these results using operator-friendly labels such as recent demand, weekly demand, calendar and working days, and time of year and trend. All explanations update when the date or model changes.

See [EXPLAINABILITY.md](EXPLAINABILITY.md) for methodology, validation and limitations.

## Explanation Validation

Twelve counterfactual sensitivity checks were performed on 4 December 2012, covering selected historical-demand factors for the daily total and three peak hours across all three models. All 12 supported the direction of the tested attributions.

Example — LightGBM, 4 December at 08:00:

| Measurement | Rentals |
|---|---:|
| Original prediction | 726.77 |
| Prediction after replacing weekly historical inputs | 640.73 |
| Attributed SHAP contribution | +63.61 |
| Measured counterfactual effect | +86.05 |

Replacing weekly demand inputs with comparable historical values reduced the forecast in the attributed direction. SHAP contributions and counterfactual effects are different measurements, and their magnitudes need not match. Values are rounded independently.

These checks support selected explanation directions, not forecast accuracy, causation or the validity of every explanation. Full results are available in [counterfactual_validation.csv](counterfactual_validation.csv).

## Forecast Reliability and Failure Case

The planner displays a caution warning when it detects a public holiday, a rare calendar combination, missing historical inputs or adverse weather observed before the forecast cutoff. A calendar combination is flagged as rare when fewer than eight matching training days are available. These are qualitative heuristics, not calibrated confidence probabilities.

On Christmas Day (25 December 2012), LightGBM predicted approximately 2,636 rentals across 24 hours. The dataset recorded 1,013 rentals across 23 observed hours. The hourly MAE was 71.83 and RMSE was 98.26, both higher than the overall test errors.

The planner warned that no training days matched the exact weekday, holiday and working-day combination, one historical rental input was missing, and adverse weather had been observed the previous day. These are possible limitations, not proven causes of the error. The 24-hour predicted total and 23-hour observed total cannot be treated as an exact daily error.

## Streamlit Application

The application includes:

- Date picker covering 4–31 December 2012.
- Model selector for LightGBM, Seasonal Naive and AutoReg.
- Expected daily rentals, peak hourly demand, MAE and RMSE.
- Operator recommendation immediately below the summary metrics.
- Predicted versus actual hourly demand chart.
- Top three predicted peak hours.
- Compact day-level explanations and expandable peak-hour explanations.
- Quantified positive and negative contributions and warnings for unusual days.
- Model comparison view with validation and test errors, CPU runtime and tuning results.
- Explanation validation view showing the recorded counterfactual checks.

The app loads precomputed forecasts and explanations using Streamlit's cached data loading. Changing the date or model does not retrain the models or repeat the SHAP calculations.

## Run the Application

### 1. Download the repository

Clone the repository:

```bash
git clone https://github.com/DivyaShree-03/Bike_Demand_Forecasting.git
cd Bike_Demand_Forecasting
```

Alternatively, download the repository ZIP, extract it and open a terminal in the folder containing `app.py`.

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Launch Streamlit

```bash
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

The app can run directly using the committed CSV and JSON files. Google Colab, model training, API keys and a GPU are not required to launch it.

## Reproduce the Forecasting Pipeline

1. Open [Bike_Share_Demand_Planner.ipynb](Bike_Share_Demand_Planner.ipynb) in Google Colab.
2. Select a Python 3 runtime with CPU acceleration (no GPU or TPU).
3. Check the ML package versions recorded in [requirements-training.txt](requirements-training.txt). Install any missing dependencies in the notebook environment before running the pipeline.
4. Run all 14 existing code cells in order, including the UI refinement cell between the application export and documentation cells.
5. Download the generated `bike_demand_submission.zip`, which contains the application, result files and documentation.

The notebook downloads the official dataset, prepares features, trains models, performs rolling evaluation, generates and validates explanations, and exports the refined Streamlit application. The notebook itself is supplied separately in this repository.

## Repository Structure

```text
Bike_Demand_Forecasting/
├── Bike_Share_Demand_Planner.ipynb  # Training and evaluation pipeline
├── app.py                          # Streamlit application
├── forecasts.csv                   # 672 hourly rows; three model predictions
├── explanations.json               # 84 day-model and 252 peak explanations
├── metadata.json                   # Selected model, dates and runtime
├── model_comparison.csv             # Held-out test results
├── validation_comparison.csv        # Validation and model selection results
├── tuning_results.csv              # Eight tuning experiments
├── tuning_summary.csv              # Main tuning changes
├── counterfactual_validation.csv    # Explanation validation evidence
├── requirements.txt                # Application dependencies
├── requirements-training.txt       # Recorded training library versions
├── EXPLAINABILITY.md               # Explanation methodology and limitations
├── DEMO_SCRIPT.md                  # Demo recording plan
└── README.md                       # Project documentation
```

## Limitations

- No archived day-ahead weather forecasts are provided by the dataset. Unexpected target-day weather cannot be detected in advance by the application.
- Holiday and rare-day predictions can have higher errors. Reliability warnings do not guarantee forecast accuracy.
- Missing historical observations require model-specific handling; imputation may introduce additional error.
- SHAP attributions describe model behavior, not real-world causation, and can be influenced by correlated features.
- The four-day reference is a heuristic. It represents a typical model forecast, not the average observed rental count.
- Peak explanations quantify differences from comparable hours rather than independently proving why an hour is busier than every other hour.
- Only the main contributions are shown, so displayed rounded values may not sum exactly to the forecast difference.
- Counterfactual validation covers selected factors on one day, not every prediction.
- The dataset contains system-wide demand rather than station-level inventory. The planner recommends when to prepare for peak demand; exact station-to-station transfers require additional information. The one-hour preparation buffer is a planning heuristic.
- The application is a historical forecasting demonstration for the 28-day test period, not a live forecasting service for arbitrary future dates.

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
