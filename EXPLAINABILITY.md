# Explanation Methodology and Validation

## Objective

Help non-technical bike-share operators understand hourly demand estimates, their main contributing factors (including holidays and weather), the uncertainty range and the conditions that call for extra caution.

The output is **expected rentals (demand estimate)**. The dataset has hourly totals only, not station inventory, so nothing here says how many bikes to stock, prepare, move or rebalance.

## Which weather input is explained?

The explanations describe the **headline** model, which uses only information available at forecast time: calendar and holiday flags, rentals that are at least 24 hours old, learned past holiday ratios from earlier dates and **previous-day weather persistence** (the last weather observed before midnight, carried forward for the whole day). In the app this reason is labelled "Previous-day weather (assumed to continue)".

The **"simulated weather forecast, offline experiment"** (true target-day weather plus seeded random noise) is not available at forecast time. It is never used for the headline results or for these explanations; it appears only in a separate comparison table.

## Model-Specific Explanation Methods

- **LightGBM** is trained on `log1p(rentals)` and uses SHAP TreeExplainer. Log-space contributions are mapped proportionally onto rental-unit differences so that factor contributions sum exactly to the rental difference from the comparable-day reference. Contributions are grouped into plain-English factors:
  - Holiday effects (holiday, day before a holiday, day after a holiday, holiday week and learned past holiday ratios)
  - Previous-day weather (assumed to continue)
  - Weekday and working-day pattern
  - Time of day
  - Time of year and trend
  - Recent demand (24 and 48 hours earlier)
  - Weekly demand (168 and 336 hours earlier, plus last normal comparable day)
- **AutoReg** uses the learned coefficients multiplied by each input (rental lags, holiday flags, working day and previous-day weather).
- **Seasonal Naive** explains a forecast by the historical rental count it copies and that count's source timestamp.

Explanations update when the model or date changes and use only information available before the forecast time.

## Comparable-Day Reference

The reference is the average forecast for four earlier non-holiday, non-holiday-week days with the same weekday, computed with the same fixed model. The differences between the selected day and the reference are split into the factors above, and a numerical check confirms they add up exactly to the forecast difference.

## Prediction Ranges

Every model gives a 10th to 90th percentile range for each hour (target 80% coverage):

- **LightGBM:** quantile LightGBM trained on `log1p(rentals)`, widened by a small padding calibrated on validation data only.
- **AutoReg and Seasonal Naive:** the 10th and 90th percentile of each hour's validation errors.
- **Rarity widening:** when fewer than 8 similar calendar days existed in past data, the range is widened by one general formula (`1 + 0.5 * (sqrt(8 / max(similar_days, 1)) - 1)`).

Coverage over all 28 test days (670 observed hours): LightGBM 78.06% (523/670), AutoReg 81.34% (545/670), Seasonal Naive 86.27% (578/670).

Confidence on the app is **High**, **Medium** or **Low**. Holiday and holiday eve days always keep a **Low** confidence tag, and the caution text states how many similar days were seen in past data (computed directly from the training calendar).

## Counterfactual Validation

38 checks on 6 days (4, 9, 16, 24, 25 and 26 December 2012) switch a cited factor to comparable regular-day values and re-run the model. All 38 moved the forecast in the stated direction. These checks cover holiday on and off across 3 holiday-period days (24, 25 and 26 December). See [counterfactual_validation.csv](counterfactual_validation.csv).

## Leakage Checks

[test_leakage.py](test_leakage.py) changes rental or weather values at or after the forecast time and confirms the headline forecast for that day does not change. It also confirms the simulated weather forecast does depend on target-day truth, which is why it is offline only.

## Limitations

- Previous-day weather is not a weather forecast; unexpected weather changes are not captured.
- SHAP and counterfactual checks show what the model does, not real-world causation.
- Rare holidays remain hard: only 1 earlier Christmas existed in past data. LightGBM forecasts 25 Dec at 1,274 rentals (80% range 370 to 6,681) against 1,013 actual, and 24 Dec at 2,605 (range 1,673 to 4,540) against 920 actual (below the range). Both days are marked Low confidence.
- System-wide demand only; the dataset has no station inventory.
