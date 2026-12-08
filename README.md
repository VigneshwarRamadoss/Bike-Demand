# Bike-Share Demand Planner

Rolling 24-hour bike-share expected rentals (demand estimate) with plain-language explanations, empirical daily uncertainty ranges, and strict no-leakage evaluation on the UCI Bike Sharing dataset.

[**Live demo**](https://bikedemandforecasting.streamlit.app/) &nbsp;|&nbsp; ![Tests Passing](https://img.shields.io/badge/tests-35%20passing-5FB37A) &nbsp;|&nbsp; ![License: MIT](https://img.shields.io/badge/license-MIT-4F9D8F)

| Normal day (`2012-12-04`) | Christmas Day (`2012-12-25`, Low confidence) | Mobile (`390 px`) |
|---|---|---|
| ![Normal day forecast card](docs/screenshots/glance_normal_day.png) | ![Christmas Day low confidence card](docs/screenshots/glance_25dec.png) | ![Mobile 390px view](docs/screenshots/mobile_390px.png) |

> **Demand estimate only:** The UCI dataset contains hourly system-wide rental totals, not station inventory. Every forecast is an **expected rentals (demand estimate)**, never an instruction on how many bikes to stock or move.

---

## Headline Results (Held-Out Test: 4 to 31 December 2012, 28 Days / 670 Observed Hours)

The headline model uses **calendar, holiday, and historical rental features only** (no weather input). This choice was made strictly on pre-test validation data (6 Nov to 3 Dec 2012), where LightGBM calendar-and-holidays beat previous-day weather persistence (**45.53 vs 48.71 validation MAE**).

| Model | Val MAE | Test MAE | Test RMSE | Hourly 80% coverage | Daily 80% coverage | MAE vs. baseline | CPU time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (selected)** | **45.53** | **41.50** | **64.84** | 74.33% (498/670) | 71.43% (20/28) | **+33.99%** | 4.01 s |
| AutoReg | 57.87 | 51.61 | 84.59 | 80.30% (538/670) | 78.57% (22/28) | +17.91% | 0.33 s |
| Seasonal Naive (baseline) | 80.53 | 62.88 | 110.18 | 86.27% (578/670) | 82.14% (23/28) | 0.00% | 0.11 s |

- **Daily 80% range:** Built from each model's own empirical 10th and 90th percentile **day-total residuals** on the validation period (not by summing hourly bounds), widened when fewer than 8 similar calendar days existed in past data.
- **Honest coverage note:** LightGBM's daily coverage (71.43%, 20/28 days) and hourly coverage (74.33%, 498/670 hours) are below the 80% target on this 28-day test period, so treat the range as an approximate guide.

### Weather Experiments Side by Side

| Weather input | Forecast-time only? | LightGBM Val MAE | LightGBM Test MAE | LightGBM Test RMSE | LightGBM 24 Dec | LightGBM 25 Dec |
|---|---|---:|---:|---:|---:|---:|
| **Calendar and holidays only (headline)** | Yes | **45.53** | **41.50** | **64.84** | 2,906 | 1,443 |
| Previous-day weather persistence (experiment) | Yes | 48.71 | 45.76 | 74.26 | 2,605 | 1,274 |
| *Simulated weather forecast, offline experiment* | **No** (uses true weather + noise) | *40.96* | *36.14* | *57.05* | *2,274* | *1,357* |

- **Previous-day weather persistence** helps Christmas Day (`1,274` vs `1,443` against `1,013` actual), but is worse overall on both validation (`48.71` vs `45.53`) and held-out test (`45.76` vs `41.50`).
- **Simulated weather forecast (offline experiment)** starts from true target-day weather plus seeded 24-hour forecast noise (`seed = 42`; temp SD `0.05`, hum SD `0.10`, wind SD `0.09`, sky exact `82%`). It is not available at forecast time and is never used for headline numbers.

### Holiday Benchmark & Christmas Results

- **13 pre-test holidays (expanding window, [holiday_evaluation.csv](holiday_evaluation.csv)):** The holiday fix (`log1p` target, holiday-aware lags, learned past holiday ratios, and holiday sample weights) reduced LightGBM mean holiday MAE from **64.74 to 55.31** and moved mean forecast-over-actual ratio from **1.20 to 0.96**.
- **Christmas Day (25 Dec 2012, actual 1,013):** Headline LightGBM predicts **1,443** (daily 80% range `0 to 3,635`, actual inside the range, tagged `Low confidence` with only `1` earlier Christmas in past data).
- **Christmas Eve (24 Dec 2012, actual 920):** Still overestimated at **2,906** (headline) and **2,605** (previous-day weather experiment), with actual demand below the daily 80% range (`1,954 to 4,051`).
- **Tradeoff note:** On the previous-day weather experiment, the Christmas fix slightly worsened overall RMSE (`72.48` to `74.26`) while improving MAE (`46.20` to `45.76`). On the calendar-and-holidays headline model, both MAE (`41.50`) and RMSE (`64.84`) improved.
- **Counterfactual explanation validation ([counterfactual_validation.csv](counterfactual_validation.csv)):** **26 / 26** checks supported across 6 test dates (`4, 9, 16, 24, 25, 26 December 2012`), verifying holiday and historical-demand attribution directions.

---

## How to Run and Reproduce

```bash
git clone https://github.com/VigneshwarRamadoss/Bike-Demand.git
cd Bike-Demand
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To rerun the full pipeline, verify exact metric reproducibility, and run all automated tests:

```bash
python -m pip install -r requirements-training.txt -r requirements.txt
python reproduce.py             # reruns pipeline in a temp dir and prints PASS/FAIL per metric
python -m pytest -v             # leakage, consistency, and app smoke tests
```

---

## Honest Limits

- **No live weather forecast:** The UCI dataset has no archived historical weather forecasts, so the headline model uses calendar, holiday, and historical rental features only. Unexpected storms or heatwaves are not captured in advance.
- **Rare holidays remain hard:** Only 1 earlier Christmas and 1 earlier Christmas Eve existed in past data. Christmas Eve (`2,906` vs `920` actual) is still overestimated.
- **Range coverage is below 80%:** LightGBM's daily range covered `71.43%` (`20/28` days) and hourly range covered `74.33%` (`498/670` hours) over the 28-day test period.
- **Demand estimate only:** No station-level inventory exists in the data. Check station stock before moving bikes.

## Demo Video

**Video:** [REPLACE WITH FINAL VIDEO LINK OR MP4 FILENAME]

See [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for the spoken walkthrough plan.

## License

Released under the [MIT License](LICENSE).
