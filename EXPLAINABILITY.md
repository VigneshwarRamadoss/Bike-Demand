# Explanation Methodology and Validation

## Objective

Help non-technical bike-share operators understand hourly demand estimates, their main contributing factors (including holidays and historical demand), the empirical daily uncertainty range, and conditions that require extra caution.

The output is **expected rentals (demand estimate)**. The dataset has hourly totals only, not station inventory, so nothing here says how many bikes to stock or move.

## Which Inputs Are Explained?

The explanations describe the **headline** model (**Calendar and holidays only**, chosen strictly on pre-test validation data where it beat previous-day weather persistence: `45.53` vs `48.71` MAE). All inputs are known before midnight of the forecast day: calendar and holiday flags, rentals at least 24 hours old, normal-day baselines, and learned past holiday ratios from earlier dates only.

Two weather experiments are kept separate in [weather_variant_comparison.csv](weather_variant_comparison.csv):
- **Previous-day weather persistence (forecast-time experiment):** helps Christmas Day (`1,274` vs `1,443`) but is worse overall (`45.76` vs `41.50` test MAE).
- **Simulated weather forecast, offline experiment:** uses true target-day weather plus seeded noise, so it is not available at forecast time and is never used for headline numbers or these explanations.

## Model-Specific Explanation Methods

- **LightGBM** is trained on `log1p(rentals)` and uses SHAP TreeExplainer. Log-space contributions are mapped proportionally onto rental-unit differences so that factor contributions sum exactly to the rental difference from the comparable-day reference:
  - Holiday effects (holiday, day before a holiday, day after a holiday, holiday week, and learned past holiday ratios)
  - Weekday and working-day pattern
  - Time of day
  - Time of year and trend
  - Recent demand (24 and 48 hours earlier)
  - Weekly demand (168 and 336 hours earlier, plus last normal comparable day)
- **AutoReg** uses exact learned coefficients multiplied by each lag and holiday/working-day input.
- **Seasonal Naive** explains a forecast by the historical rental count it copies and that count's source timestamp.

## Prediction Ranges

- **Daily 80% range:** Built from each model's own empirical 10th and 90th percentile **day-total residuals** on the validation period (not by summing hourly bounds), widened by `1 + 0.5 * (sqrt(8 / max(similar_days, 1)) - 1)` when fewer than 8 similar calendar days existed in past data.
- **Hourly 80% range (chart):** Quantile LightGBM (`alpha = 0.10, 0.90`) with validation CQR calibration, and hourly validation residual quantiles for AutoReg and Seasonal Naive.
- **Coverage over the full 28-day test period:**
  - **LightGBM:** Daily `71.43%` (`20/28` days), Hourly `74.33%` (`498/670` hours). Coverage is below the 80% target on this 28-day test period; treat the range as an approximate guide.
  - **AutoReg:** Daily `78.57%` (`22/28` days), Hourly `80.30%` (`538/670` hours).
  - **Seasonal Naive:** Daily `82.14%` (`23/28` days), Hourly `86.27%` (`578/670` hours).

## Counterfactual Validation

**26 counterfactual checks** across **6 test dates** (`4, 9, 16, 24, 25, 26 December 2012`) switch a cited factor (holiday flags or historical demand) to comparable regular-day values and re-run the model. **26 of 26 supported** the stated direction, including holiday on/off checks across 3 holiday-period days (24, 25, 26 December). See [counterfactual_validation.csv](counterfactual_validation.csv).

## Leakage Checks & Limits

- [test_leakage.py](test_leakage.py) verifies that mutating future rentals or future weather never changes a day's forecast.
- SHAP and counterfactual checks confirm model faithfulness, not real-world causation.
- Only 1 earlier Christmas existed in past data; Christmas Eve (`2,906` vs `920` actual) remains overestimated and below the daily range (`1,954 to 4,051`). Both 24 Dec and 25 Dec keep a **Low confidence** tag.
