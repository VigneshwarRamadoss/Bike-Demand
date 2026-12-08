# Changes Report — Holiday Fix, Weather Labelling, and Validation

Every number in this report comes from one run of `forecast_pipeline.py` (run id in `metadata.json`) and is checked against the output files by `test_consistency.py`.

## 1. Holiday fix (Phase 1)

### What was tried on validation and pre-test data only
On a holiday, "same hour last week" is a normal day, and a tree model trained on raw rental counts struggled to scale a holiday far below recent weeks. Using only pre-test data (validation window 6 Nov to 3 Dec 2012, plus an expanding-window check across 13 earlier holidays in 2011 and 2012 where each holiday is trained strictly on dates before it), we tested five ideas:

1. **Multiplicative target (`log1p(rentals)`):** allows tree splits to scale demand down proportionally on holidays. (A direct ratio-to-normal-baseline target was also tested on validation and rejected because it exploded on low-volume night hours and hurt 13-holiday MAE from 59.62 to 64.02.)
2. **Holiday-aware lags:** whether 24 hours ago or 168 hours ago was a holiday, plus a "last normal comparable day" lag and 4-day normal-day baseline that skip holidays and holiday weeks.
3. **Learned past holiday ratios:** average ratio of a holiday, holiday eve, day after a holiday and holiday week to a normal comparable day, computed strictly from earlier dates so a holiday's own ratio is never in its own features.
4. **Higher sample weight on holidays:** weight 3.0 on holidays and 1.8 on holiday weeks.
5. **Rarity-scaled prediction range:** one general formula (`1 + 0.5 * (sqrt(8 / max(similar_days, 1)) - 1)`) that widens the range when fewer than 8 similar calendar days existed in past data.

On validation, combining `log1p`, holiday-aware lags, learned past holiday ratios and holiday weights improved validation MAE from 52.54 to 48.88, improved normal-day validation MAE from 44.01 to 41.93 (no degradation), and improved 13-holiday expanding-window MAE from 59.62 to 54.34. Tuning on validation selected 15 leaves, learning rate 0.05 and 2 lags (validation MAE 48.71).

### Pre-test holiday benchmark (13 holidays, expanding window)
Overall across the 13 pre-test holidays, LightGBM mean MAE improved from **59.95 to 56.45** and mean forecast-over-actual ratio moved from 1.15 to 0.90.

| Date | Holiday | Actual | Before pred | After pred | Before MAE | After MAE | Before F/A | After F/A |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2011-12-25 | Christmas 2011 | 754 | 1,391 | 770 | 29.38 | 11.12 | 1.84 | 1.02 |
| 2011-12-26 | Christmas 2011 (observed) | 1,317 | 2,156 | 1,098 | 39.13 | 19.42 | 1.64 | 0.83 |
| 2012-01-01 | New Year's Day 2012 | 2,294 | 1,981 | 1,543 | 28.47 | 34.43 | 0.86 | 0.67 |
| 2012-01-02 | New Year's Day 2012 (observed) | 1,951 | 2,830 | 1,690 | 46.82 | 21.13 | 1.45 | 0.87 |
| 2012-01-16 | MLK Day 2012 | 2,298 | 2,195 | 2,004 | 23.66 | 22.66 | 0.96 | 0.87 |
| 2012-02-20 | Presidents Day 2012 | 3,129 | 2,404 | 2,239 | 42.10 | 41.49 | 0.77 | 0.72 |
| 2012-04-16 | Emancipation Day 2012 | 6,370 | 5,512 | 4,171 | 73.70 | 100.64 | 0.87 | 0.65 |
| 2012-05-28 | Memorial Day 2012 | 6,043 | 5,218 | 4,856 | 84.55 | 80.93 | 0.86 | 0.80 |
| 2012-07-04 | Independence Day 2012 | 7,403 | 6,579 | 5,940 | 155.43 | 143.10 | 0.89 | 0.80 |
| 2012-09-03 | Labor Day 2012 | 6,034 | 6,308 | 4,672 | 83.90 | 75.22 | 1.05 | 0.77 |
| 2012-10-08 | Columbus Day 2012 | 5,478 | 6,218 | 4,690 | 49.53 | 43.44 | 1.14 | 0.86 |
| 2012-11-12 | Veterans Day 2012 | 6,269 | 5,852 | 5,270 | 45.33 | 54.02 | 0.93 | 0.84 |
| 2012-11-22 | Thanksgiving 2012 | 2,425 | 4,579 | 4,210 | 97.37 | 87.37 | 1.89 | 1.74 |

## 2. Held-out test results (4 to 31 Dec 2012, 670 observed hours)

### Headline (forecast-time information only: previous-day weather persistence)

| Model | MAE before Phase 1 | **MAE now** | RMSE before Phase 1 | **RMSE now** | Range coverage now | CPU time |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal Naive (unchanged) | 62.88 | **62.88** | 110.18 | **110.18** | 86.27% (578/670) | 0.0856 s |
| LightGBM (selected on validation) | 46.20 | **45.76** | 72.48 | **74.26** | 78.06% (523/670) | 2.9806 s |
| AutoReg | 50.95 | **50.95** | 83.60 | **83.60** | 81.34% (545/670) | 0.3341 s |

LightGBM reduces test MAE by **27.22%** compared with Seasonal Naive. Training plus 28-day rolling forecasts for all three models took **3.40 s** CPU (full pipeline wall time 173.6 s, under the 600 s limit).

### Christmas Eve and Christmas Day (LightGBM headline)

| Date | Actual (23 of 24 hours) | Original project | Before Phase 1 | **After Phase 1** | After Phase 1: 80% daily range |
|---|---:|---:|---:|---:|---|
| 24 Dec 2012 (Christmas Eve) | 920 | 4,582 | 3,071 | **2,605** | 1,673 to 4,540 |
| 25 Dec 2012 (Christmas Day) | 1,013 | 2,636 | 2,009 | **1,274** | 370 to 6,681 |

Christmas Day improved from 2,009 to **1,274** (about 1.26 times actual) and actual demand sits well inside the 80% range. Christmas Eve improved from 3,071 to 2,605, though actual demand (920) is still below the 80% range because only 1 earlier Christmas Eve existed in past data. Both days keep a **Low** confidence tag and state how many similar days existed in past data.

## 3. Weather versions side by side (held-out test, 670 observed hours)

| Weather input | Forecast-time only? | LightGBM MAE | LightGBM RMSE | LightGBM coverage | AutoReg MAE | AutoReg RMSE | AutoReg coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| **Previous-day persistence (headline)** | Yes | **45.76** | **74.26** | 78.06% | **50.95** | **83.60** | 81.34% |
| Calendar and holidays only | Yes | 41.50 | 64.84 | 74.33% | 51.61 | 84.59 | 80.30% |
| *Simulated weather forecast, offline experiment* | **No** | *36.14* | *57.05* | *77.16%* | *49.50* | *79.12* | *79.40%* |

## 4. Validation checks, consistency and limits

- **Counterfactual explanation checks:** 38 checks across 6 days (including holiday on and off on 24, 25 and 26 December), **38 of 38 supported**.
- **Tests:** `test_leakage.py`, `test_consistency.py` and `test_app.py` pass after the final run.
- **Known limits:** Only 1 earlier Christmas existed in past data, so 24 Dec remains overpredicted (2,605 vs 920). Previous-day weather is not a live forecast. The dataset has hourly totals only, not station inventory, so the output is an **expected rentals (demand estimate)**, not an instruction on how many bikes to stock, prepare, move or rebalance.
