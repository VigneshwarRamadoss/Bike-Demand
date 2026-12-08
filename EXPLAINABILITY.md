# Explanation Methodology and Validation

## Objective

Help non-technical bike-share operators understand hourly demand estimates, their main contributing factors (including holidays and weather), the uncertainty range and the conditions that call for extra caution.

The output is **expected rentals (demand estimate)**. The dataset has hourly totals only, not station inventory, so nothing here says how many bikes to stock or move.

## Which weather input is explained?

The explanations describe the **headline** model, which uses only information available at forecast time: calendar and holiday flags, rentals that are at least 24 hours old, and **previous-day weather persistence** (the last weather observed before midnight, carried forward for the whole day). In the app this reason is labelled "Previous-day weather (assumed to continue)".

The **"simulated weather forecast, offline experiment"** (true target-day weather plus seeded random noise) is not available at forecast time. It is never used for the headline results or for these explanations; it appears only in a separate comparison table.

## Model-Specific Explanation Methods

- **LightGBM** uses SHAP TreeExplainer. Feature contributions are grouped into plain-English factors:
  - Holiday effects (holiday, day before a holiday, day after a holiday, holiday week)
  - Previous-day weather (assumed to continue)
  - Weekday and working-day pattern
  - Time of day
  - Time of year and trend
  - Recent demand (24 and 48 hours earlier)
  - Weekly demand (168 and 336 hours earlier)
- **AutoReg** uses the learned coefficients multiplied by each input (rental lags, holiday flags, working day and previous-day weather).
- **Seasonal Naive** explains a forecast by the historical rental count it copies and that count's source timestamp.

Explanations update when the model or date changes and use only information available before the forecast time.

## Quantified Reasons

Each reason is expressed as a number of rentals compared with a typical day of the same weekday, for example:

> Christmas Day & holiday period: about 1,444 fewer rentals than a typical Tuesday.
> Previous-day weather (assumed to continue): about 407 fewer rentals than a typical Tuesday.

## Comparable-Day Reference

The reference is the average forecast for four earlier non-holiday, non-holiday-week days with the same weekday, computed with the same fixed model. The differences between the selected day and the reference are split into the factors above, and a numerical check confirms they add up exactly to the forecast difference.

## Prediction Ranges

Every model gives a 10th–90th percentile range for each hour (target 80% coverage):

- **LightGBM:** quantile LightGBM, widened by a small padding calibrated on validation data only.
- **AutoReg and Seasonal Naive:** the 10th and 90th percentile of each hour's validation errors.

Coverage over all 28 test days (670 observed hours): LightGBM 78.21% (524/670), AutoReg 80.45% (539/670), Seasonal Naive 84.93% (569/670). LightGBM's range is slightly narrower than the 80% target.

Confidence on the app is **High**, **Medium** or **Low**. It is Low on holidays and holiday weeks, when the last observed weather was rain or snow, or when the range is very wide compared with the forecast.

## Counterfactual Validation

38 checks on 6 days (4, 9, 16, 24, 25 and 26 December 2012) switch a cited factor to comparable regular-day values and re-run the model. All 38 moved the forecast in the stated direction.

LightGBM examples:

| Day | Factor | Attributed | Measured when switched off |
|---|---|---:|---:|
| 24 Dec (Christmas Eve) | Holiday effects | −963 | −1,262 |
| 25 Dec (Christmas Day) | Holiday effects | −1,444 | −1,877 |
| 25 Dec (Christmas Day) | Previous-day weather | −407 | −696 |
| 26 Dec | Holiday effects | −1,190 | −1,627 |

Attributions and counterfactual effects are different measurements, so their sizes differ even when the direction agrees. See [counterfactual_validation.csv](counterfactual_validation.csv).

## Leakage Checks

[test_leakage.py](test_leakage.py) changes rental or weather values at or after the forecast time and confirms the headline forecast for that day does not change. It also confirms the simulated weather forecast does depend on target-day truth, which is why it is offline only.

## Limitations

- Previous-day weather is not a weather forecast; unexpected weather changes are not captured.
- SHAP and counterfactual checks show what the model does, not real-world causation.
- Rare holidays remain hard: only one earlier Christmas exists in the data. LightGBM forecasts 25 Dec at 2,009 rentals (80% range 949–5,925) against 1,013 actual, and 24 Dec at 3,071 (range 1,632–5,458) against 920 actual, which is below the range. Both days are marked Low confidence.
- The four-day reference and the confidence thresholds are heuristics.
- The 80% ranges are approximate (LightGBM covered 78.21%).
- System-wide demand only; the dataset has no station inventory.
