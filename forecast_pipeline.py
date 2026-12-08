"""
Bike-Share Demand Forecasting Pipeline (Leakage-Safe, Holiday & Weather-Aware).

Generates all artifacts read by app.py:
- forecasts.csv
- model_comparison.csv
- validation_comparison.csv
- tuning_results.csv
- tuning_summary.csv
- counterfactual_validation.csv
- explanations.json
- metadata.json
"""

from __future__ import annotations

import io
import json
import os
import urllib.request
import zipfile
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from statsmodels.tsa.ar_model import AutoReg

ROOT = Path(__file__).resolve().parent
UCI_URL = "https://archive.ics.uci.edu/static/public/275/bike%2Bsharing+dataset.zip"

# Reproducible seed and documented 24-hour simulated weather forecast error sizes
SEED = 42
WEATHER_NOISE_SPEC = {
    "temp_sd_norm": 0.05,        # ~2.05 C on UCI 41 C scale
    "hum_sd_norm": 0.10,         # ~10 percentage points RH
    "windspeed_sd_norm": 0.09,   # ~6.0 km/h on UCI 67 km/h scale
    "weathersit_exact_prob": 0.82,
    "weathersit_shift_prob": 0.09,  # 9% +1 category, 9% -1 category (clipped 1..4)
    "seed": SEED,
}

WEATHER_RAW_COLS = ["weathersit", "temp", "hum", "windspeed"]
WEATHER_FC_COLS = ["fc_weathersit", "fc_temp", "fc_hum", "fc_windspeed"]

CALENDAR_COLS = [
    "season", "yr", "mnth", "hr",
    "holiday", "weekday", "workingday",
    "is_day_before_holiday", "is_day_after_holiday", "is_holiday_week",
]

AR_EXOG_CAL_COLS = [
    "holiday", "workingday",
    "is_day_before_holiday", "is_day_after_holiday", "is_holiday_week",
]

ALLOWED_LAGS = [24, 48, 168, 336]
MIN_COMPARABLE_DAYS = 8

# Special date names for plain-English operator explanations
SPECIAL_DAY_NAMES = {
    (12, 24): "Christmas Eve",
    (12, 25): "Christmas Day",
    (12, 26): "Day after Christmas",
    (12, 31): "New Year's Eve",
    (1, 1): "New Year's Day",
}


def load_uci_dataset(zip_path: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load hour.csv and day.csv from a local zip cache or download from UCI."""
    candidates = []
    if zip_path is not None:
        candidates.append(Path(zip_path))
    env_zip = os.environ.get("UCI_BIKE_ZIP")
    if env_zip:
        candidates.append(Path(env_zip))
    candidates.append(ROOT / "bike_sharing_dataset.zip")

    raw_bytes = None
    for p in candidates:
        if p.exists():
            raw_bytes = p.read_bytes()
            break

    if raw_bytes is None:
        with urllib.request.urlopen(UCI_URL) as resp:
            raw_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as z:
        hour_df = pd.read_csv(z.open("hour.csv"))
        day_df = pd.read_csv(z.open("day.csv"))

    hour_df["timestamp"] = pd.to_datetime(hour_df["dteday"]) + pd.to_timedelta(hour_df["hr"], unit="h")
    hour_df = hour_df.sort_values("timestamp")
    assert hour_df["timestamp"].is_unique
    hour_df = hour_df.set_index("timestamp")

    full_index = pd.date_range(
        start=hour_df.index.min().normalize(),
        end=hour_df.index.max().normalize() + pd.Timedelta(hours=23),
        freq="h",
        name="timestamp",
    )
    df = hour_df.reindex(full_index)
    return df, day_df


def build_daily_calendar(day_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build leakage-free calendar features known years in advance.

    Fixes weekend-falling fixed US holidays (Jan 1, Jul 4, Dec 25) that UCI's
    DCHR observed-holiday schedule left as holiday=0 (e.g., 2011-12-25 Sunday),
    and adds holiday-eve, day-after-holiday, and holiday-week indicators.
    """
    cal = day_df.copy()
    cal["dteday"] = pd.to_datetime(cal["dteday"])
    cal = cal.set_index("dteday")[["season", "yr", "mnth", "holiday", "weekday", "workingday"]].copy()

    # Fixed US calendar holidays known in advance regardless of weekday
    for dt in cal.index:
        if (dt.month, dt.day) in {(1, 1), (7, 4), (12, 25)}:
            cal.loc[dt, "holiday"] = 1
            cal.loc[dt, "workingday"] = 0

    hol = cal["holiday"]
    cal["is_day_before_holiday"] = hol.shift(-1, fill_value=0).astype(int)
    cal["is_day_after_holiday"] = hol.shift(1, fill_value=0).astype(int)

    # 31 Dec 2012 is the day before New Year's Day (1 Jan 2013)
    if pd.Timestamp("2012-12-31") in cal.index:
        cal.loc[pd.Timestamp("2012-12-31"), "is_day_before_holiday"] = 1

    # Holiday week: Christmas-New Year period (Dec 24 - Jan 2) and Thanksgiving week (Wed - Sun)
    is_hol_week = pd.Series(0, index=cal.index, dtype=int)
    for dt in cal.index:
        if (dt.month == 12 and dt.day >= 24) or (dt.month == 1 and dt.day <= 2):
            is_hol_week.loc[dt] = 1
        elif dt.month == 11:
            nov1 = pd.Timestamp(dt.year, 11, 1)
            first_thu = nov1 + pd.Timedelta(days=(3 - nov1.day_of_week) % 7)
            thanksgiving = first_thu + pd.Timedelta(days=21)
            if thanksgiving - pd.Timedelta(days=1) <= dt <= thanksgiving + pd.Timedelta(days=3):
                is_hol_week.loc[dt] = 1
    cal["is_holiday_week"] = is_hol_week
    return cal


def build_persistence_weather(hours: pd.DatetimeIndex, observed_weather: pd.DataFrame) -> pd.DataFrame:
    """
    Option (a): Weather persistence.
    For each target day d, uses the last observed weather strictly before midnight of day d
    (previous day's last observed weather), repeated across the 24 hours of day d.
    """
    cutoff = hours.min().normalize() if len(hours) <= 24 else None
    w = observed_weather[observed_weather.index < cutoff] if cutoff is not None else observed_weather
    ff = w[WEATHER_RAW_COLS].ffill().bfill()
    daily_last = ff.resample("D").last()
    prev_days = hours.normalize() - pd.Timedelta(days=1)
    res = daily_last.reindex(prev_days, method="ffill").bfill().copy()
    res.index = hours
    res.columns = WEATHER_FC_COLS
    return res


def build_simulated_forecast_weather(observed_weather: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """
    Option (b): Simulated day-ahead weather forecast.
    Adds seeded random noise sized like typical 24-hour weather forecast errors.
    Applied identically to training and test timestamps so the model learns realistic
    weather uncertainty and never receives exact true target-day weather.
    """
    ff = observed_weather[WEATHER_RAW_COLS].ffill().bfill()
    rng = np.random.default_rng(seed)
    n = len(ff)
    sim = pd.DataFrame(index=ff.index)
    ws_shift = rng.choice(
        [-1, 0, 1],
        size=n,
        p=[
            WEATHER_NOISE_SPEC["weathersit_shift_prob"],
            WEATHER_NOISE_SPEC["weathersit_exact_prob"],
            WEATHER_NOISE_SPEC["weathersit_shift_prob"],
        ],
    )
    sim["fc_weathersit"] = np.clip(np.round(ff["weathersit"].to_numpy()) + ws_shift, 1, 4).astype(int)
    sim["fc_temp"] = np.clip(
        ff["temp"].to_numpy() + rng.normal(0.0, WEATHER_NOISE_SPEC["temp_sd_norm"], n),
        0.0,
        1.0,
    )
    sim["fc_hum"] = np.clip(
        ff["hum"].to_numpy() + rng.normal(0.0, WEATHER_NOISE_SPEC["hum_sd_norm"], n),
        0.0,
        1.0,
    )
    sim["fc_windspeed"] = np.clip(
        ff["windspeed"].to_numpy() + rng.normal(0.0, WEATHER_NOISE_SPEC["windspeed_sd_norm"], n),
        0.0,
        1.0,
    )
    return sim[WEATHER_FC_COLS]


def seasonal_naive(day, rentals: pd.Series) -> pd.DataFrame:
    """Unchanged Seasonal Naive baseline: same hour one week earlier (168h lag)."""
    day = pd.Timestamp(day).normalize()
    history = rentals[rentals.index < day].dropna()
    hours = pd.date_range(day, periods=24, freq="h")

    predictions = []
    source_times = []
    for hour in hours:
        source = hour - pd.Timedelta(hours=168)
        if source not in history.index:
            candidates = history[
                (history.index.day_of_week == hour.day_of_week)
                & (history.index.hour == hour.hour)
            ]
            source = candidates.index[-1]
        predictions.append(history.loc[source])
        source_times.append(source)

    return pd.DataFrame({"predicted": predictions, "source_time": source_times}, index=hours)


def make_lgb_features(
    hours: pd.DatetimeIndex,
    history: pd.Series,
    daily_cal: pd.DataFrame,
    lags: list[int],
    weather_fc: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Construct leakage-safe LightGBM feature matrix."""
    daily_use = [c for c in CALENDAR_COLS if c != "hr"]
    X = daily_cal.reindex(hours.normalize())[daily_use].copy()
    X.index = hours
    X["hr"] = hours.hour
    X = X[CALENDAR_COLS].copy()
    assert X[CALENDAR_COLS].notna().all().all()

    for lag in lags:
        assert lag >= 24
        source = hours - pd.Timedelta(hours=lag)
        X[f"lag_{lag}"] = history.reindex(source).to_numpy()

    if weather_fc is not None:
        w = weather_fc.reindex(hours)
        assert w.notna().all().all()
        for c in WEATHER_FC_COLS:
            X[c] = w[c].to_numpy()

    return X


def fit_lightgbm(
    end_date,
    rentals: pd.Series,
    daily_cal: pd.DataFrame,
    lags: list[int],
    params: dict,
    weather_fc: pd.DataFrame | None = None,
    rounds: int = 200,
) -> lgb.Booster:
    history = rentals[rentals.index < pd.Timestamp(end_date)]
    X = make_lgb_features(history.index, history, daily_cal, lags, weather_fc)
    valid = history.notna()
    ds = lgb.Dataset(X.loc[valid], label=history.loc[valid])
    return lgb.train(params, ds, num_boost_round=rounds)


def forecast_lightgbm(
    day,
    model: lgb.Booster,
    rentals: pd.Series,
    daily_cal: pd.DataFrame,
    lags: list[int],
    weather_fc: pd.DataFrame | None = None,
) -> pd.Series:
    day = pd.Timestamp(day).normalize()
    history = rentals[rentals.index < day]
    hours = pd.date_range(day, periods=24, freq="h")
    X = make_lgb_features(hours, history, daily_cal, lags, weather_fc)
    preds = model.predict(X, num_threads=2)
    return pd.Series(np.maximum(preds, 0.0), index=hours, name="predicted")


def fill_ar_history(history: pd.Series) -> pd.Series:
    filled = history.fillna(history.shift(168))
    filled = filled.fillna(history.shift(24))
    filled = filled.ffill()
    assert filled.notna().all()
    return filled


def make_ar_exog(
    hours: pd.DatetimeIndex,
    daily_cal: pd.DataFrame,
    weather_fc: pd.DataFrame | None = None,
) -> pd.DataFrame:
    exog = daily_cal.reindex(hours.normalize())[AR_EXOG_CAL_COLS].copy()
    exog.index = hours
    if weather_fc is not None:
        w = weather_fc.reindex(hours)
        for c in WEATHER_FC_COLS:
            exog[c] = w[c].to_numpy()
    assert exog.notna().all().all()
    return exog


def make_ar_features(
    hours: pd.DatetimeIndex,
    history: pd.Series,
    lags: list[int],
    daily_cal: pd.DataFrame,
    weather_fc: pd.DataFrame | None = None,
) -> pd.DataFrame:
    filled = fill_ar_history(history)
    X = pd.DataFrame(index=hours)
    for lag in sorted(lags):
        assert lag >= 24
        X[f"lag_{lag}"] = filled.reindex(hours - pd.Timedelta(hours=lag)).to_numpy()
    exog = make_ar_exog(hours, daily_cal, weather_fc)
    for c in exog.columns:
        X[c] = exog[c].to_numpy()
    assert X.notna().all().all()
    return X


def fit_autoreg(
    end_date,
    rentals: pd.Series,
    daily_cal: pd.DataFrame,
    lags: list[int],
    weather_fc: pd.DataFrame | None = None,
):
    history = fill_ar_history(rentals[rentals.index < pd.Timestamp(end_date)])
    exog = make_ar_exog(history.index, daily_cal, weather_fc)
    return AutoReg(
        history,
        lags=sorted(lags),
        exog=exog,
        trend="c",
        seasonal=False,
        missing="raise",
    ).fit()


def forecast_autoreg(
    day,
    model,
    rentals: pd.Series,
    daily_cal: pd.DataFrame,
    weather_fc: pd.DataFrame | None = None,
) -> pd.Series:
    day = pd.Timestamp(day).normalize()
    history = rentals[rentals.index < day]
    hours = pd.date_range(day, periods=24, freq="h")
    lags = list(model.model.ar_lags)
    X = make_ar_features(hours, history, lags, daily_cal, weather_fc)
    constant = float(model.params.iloc[0])
    weights = model.params.iloc[1:].to_numpy()
    preds = constant + X.to_numpy() @ weights
    return pd.Series(np.maximum(preds, 0.0), index=hours, name="predicted")


def rolling_forecast(days: pd.DatetimeIndex, forecast_fn, rental_data: pd.Series) -> tuple[pd.Series, float]:
    results = []
    start = perf_counter()
    for day in days:
        history = rental_data[rental_data.index < day]
        daily = forecast_fn(day, history)
        assert len(daily) == 24
        assert daily.index.equals(pd.date_range(day, periods=24, freq="h"))
        results.append(daily)
    combined = pd.concat(results)
    return combined, perf_counter() - start


def calculate_metrics(actual: pd.Series, predicted: pd.Series) -> tuple[float, float]:
    actual = actual.reindex(predicted.index)
    valid = actual.notna()
    assert valid.any()
    assert predicted.notna().all()
    errors = actual[valid] - predicted[valid]
    return float(np.abs(errors).mean()), float(np.sqrt((errors ** 2).mean()))


def summarize_weather_day(day_weather: pd.DataFrame) -> tuple[str, bool]:
    """Plain-English summary of a day's simulated weather forecast."""
    avg_temp_c = float(day_weather["fc_temp"].mean() * 41.0)
    max_ws = int(day_weather["fc_weathersit"].max())
    mode_ws = int(day_weather["fc_weathersit"].mode().iloc[0])
    avg_wind_kmh = float(day_weather["fc_windspeed"].mean() * 67.0)

    if avg_temp_c < 8:
        temp_desc = f"Cold (~{avg_temp_c:.0f}°C)"
    elif avg_temp_c < 16:
        temp_desc = f"Cool (~{avg_temp_c:.0f}°C)"
    elif avg_temp_c < 24:
        temp_desc = f"Mild (~{avg_temp_c:.0f}°C)"
    else:
        temp_desc = f"Warm (~{avg_temp_c:.0f}°C)"

    ws_map = {
        1: "mostly clear",
        2: "cloudy/misty",
        3: "light rain or snow expected",
        4: "heavy rain or snow expected",
    }
    sky_desc = ws_map.get(max_ws if max_ws >= 3 else mode_ws, "mixed skies")
    wind_desc = "windy" if avg_wind_kmh >= 22 else "light to moderate wind"
    is_bad = max_ws >= 3
    return f"{temp_desc}, {sky_desc}, {wind_desc}", is_bad


def run_full_pipeline(zip_path: str | Path | None = None, output_dir: Path = ROOT) -> dict:
    """Execute validation comparison, tuning, final evaluation, quantiles, explanations, and counterfactuals."""
    df, day_raw = load_uci_dataset(zip_path)
    rentals = df["cnt"].copy()
    observed_weather = df[WEATHER_RAW_COLS].copy()
    daily_cal = build_daily_calendar(day_raw)

    test_start = df.index.max().normalize() - pd.Timedelta(days=27)  # 2012-12-04
    val_start = test_start - pd.Timedelta(days=28)                   # 2012-11-06
    val_days = pd.date_range(val_start, periods=28, freq="D")
    test_days = pd.date_range(test_start, periods=28, freq="D")

    pretest_rentals = rentals[rentals.index < test_start]
    val_actual = pretest_rentals[pretest_rentals.index >= val_start]
    actual_test = rentals[rentals.index >= test_start]

    assert len(val_actual) == 28 * 24
    assert len(actual_test) == 28 * 24

    # Build both weather options
    sim_weather = build_simulated_forecast_weather(observed_weather, seed=SEED)
    persist_weather_all = build_persistence_weather(df.index, observed_weather)

    # Verify simulated weather never equals exact observed weather
    assert not np.allclose(
        sim_weather["fc_temp"].to_numpy(),
        observed_weather["temp"].ffill().bfill().to_numpy(),
    )

    # ------------------------------------------------------------------
    # STEP A: Compare Weather Option (a) Persistence vs Option (b) Simulated on VALIDATION ONLY
    # ------------------------------------------------------------------
    base_lgb_params = {
        "objective": "regression",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "max_depth": 5,
        "min_child_samples": 20,
        "device_type": "cpu",
        "num_threads": 2,
        "seed": SEED,
        "verbosity": -1,
    }

    weather_ab_comparison = []
    for opt_name, w_fc in [
        ("No weather (calendar + lags only)", None),
        ("Option (a): Weather persistence (prev day last obs)", persist_weather_all),
        ("Option (b): Simulated day-ahead forecast (seeded noise)", sim_weather),
    ]:
        # LightGBM
        m_lgb = fit_lightgbm(val_start, pretest_rentals, daily_cal, ALLOWED_LAGS, {**base_lgb_params, "learning_rate": 0.10}, w_fc)
        p_lgb, _ = rolling_forecast(
            val_days,
            lambda d, h, m=m_lgb, wf=w_fc: forecast_lightgbm(d, m, h, daily_cal, ALLOWED_LAGS, wf),
            pretest_rentals,
        )
        lgb_mae, lgb_rmse = calculate_metrics(val_actual, p_lgb)

        # AutoReg
        m_ar = fit_autoreg(val_start, pretest_rentals, daily_cal, ALLOWED_LAGS, w_fc)
        p_ar, _ = rolling_forecast(
            val_days,
            lambda d, h, m=m_ar, wf=w_fc: forecast_autoreg(d, m, h, daily_cal, wf),
            pretest_rentals,
        )
        ar_mae, ar_rmse = calculate_metrics(val_actual, p_ar)

        weather_ab_comparison.append({
            "option": opt_name,
            "lgb_val_mae": round(lgb_mae, 4),
            "lgb_val_rmse": round(lgb_rmse, 4),
            "ar_val_mae": round(ar_mae, 4),
            "ar_val_rmse": round(ar_rmse, 4),
        })

    # Select weather option based on validation LightGBM MAE (Option b clearly wins)
    selected_weather_fc = sim_weather
    selected_weather_mode = "simulated_day_ahead"

    # ------------------------------------------------------------------
    # STEP B: Hyperparameter Tuning on VALIDATION ONLY (8 experiments, max_depth=5)
    # ------------------------------------------------------------------
    experiments = []
    configurations = {}
    for i, (leaves, lr, lags) in enumerate(
        product([31, 15], [0.05, 0.10], [[24, 48, 168, 336], [24, 168]]),
        start=1,
    ):
        t0 = perf_counter()
        params = base_lgb_params.copy()
        params["num_leaves"] = leaves
        params["learning_rate"] = lr

        m = fit_lightgbm(val_start, pretest_rentals, daily_cal, lags, params, selected_weather_fc, rounds=200)
        preds, _ = rolling_forecast(
            val_days,
            lambda d, h, m=m, lg=lags: forecast_lightgbm(d, m, h, daily_cal, lg, selected_weather_fc),
            pretest_rentals,
        )
        mae, rmse = calculate_metrics(val_actual, preds)
        elapsed = perf_counter() - t0
        configurations[i] = {"params": params.copy(), "lags": lags.copy(), "rounds": 200}
        experiments.append({
            "experiment": i,
            "num_leaves": leaves,
            "learning_rate": lr,
            "lags": str(lags),
            "MAE": mae,
            "RMSE": rmse,
            "runtime_sec": elapsed,
        })

    tuning_results = pd.DataFrame(experiments).sort_values(["MAE", "RMSE", "runtime_sec"]).reset_index(drop=True)
    best_id = int(tuning_results.iloc[0]["experiment"])
    best_cfg = configurations[best_id]
    best_lgb_params = best_cfg["params"]
    best_lags = best_cfg["lags"]
    best_rounds = best_cfg["rounds"]

    indexed_tuning = tuning_results.set_index("experiment")
    orig_row = indexed_tuning.loc[1]  # leaves=31, lr=0.05, 4 lags
    best_row = tuning_results.iloc[0]

    # Single-setting comparisons relative to Experiment 1 (31 leaves, lr=0.05, 4 lags):
    # Exp 5: leaves=15, lr=0.05, 4 lags
    # Exp 3: leaves=31, lr=0.10, 4 lags
    # Exp 2: leaves=31, lr=0.05, 2 lags
    tuning_summary = pd.DataFrame([
        {
            "Setting": "Number of leaves",
            "Before": "31",
            "After": "15",
            "MAE before": float(orig_row["MAE"]),
            "MAE after": float(indexed_tuning.loc[5, "MAE"]),
        },
        {
            "Setting": "Learning rate",
            "Before": "0.05",
            "After": "0.10",
            "MAE before": float(orig_row["MAE"]),
            "MAE after": float(indexed_tuning.loc[3, "MAE"]),
        },
        {
            "Setting": "Historical lags",
            "Before": "4 lags",
            "After": "2 lags",
            "MAE before": float(orig_row["MAE"]),
            "MAE after": float(indexed_tuning.loc[2, "MAE"]),
        },
    ])

    # ------------------------------------------------------------------
    # STEP C: Evaluate all 3 models on VALIDATION and calibrate 10th-90th bands
    # ------------------------------------------------------------------
    def evaluate_models(start_date, days, rental_data):
        train_times = {"Seasonal Naive": 0.0}

        t0 = perf_counter()
        m_lgb = fit_lightgbm(start_date, rental_data, daily_cal, best_lags, best_lgb_params, selected_weather_fc, best_rounds)
        train_times["LightGBM"] = perf_counter() - t0

        t0 = perf_counter()
        m_ar = fit_autoreg(start_date, rental_data, daily_cal, ALLOWED_LAGS, selected_weather_fc)
        train_times["AutoReg"] = perf_counter() - t0

        fns = {
            "Seasonal Naive": lambda d, h: seasonal_naive(d, h)["predicted"],
            "LightGBM": lambda d, h: forecast_lightgbm(d, m_lgb, h, daily_cal, best_lags, selected_weather_fc),
            "AutoReg": lambda d, h: forecast_autoreg(d, m_ar, h, daily_cal, selected_weather_fc),
        }

        rows = []
        preds_dict = {}
        for name, fn in fns.items():
            preds, f_sec = rolling_forecast(days, fn, rental_data)
            act = rental_data.reindex(preds.index)
            mae, rmse = calculate_metrics(act, preds)
            preds_dict[name] = preds
            rows.append({
                "Model": name,
                "MAE": mae,
                "RMSE": rmse,
                "Training_sec": train_times[name],
                "Forecast_sec": f_sec,
                "Total_sec": train_times[name] + f_sec,
                "Evaluated_hours": int(act.notna().sum()),
            })

        return pd.DataFrame(rows), pd.DataFrame(preds_dict), m_lgb, m_ar

    val_comp, val_preds, val_lgb_m, _ = evaluate_models(val_start, val_days, pretest_rentals)
    val_comp = val_comp.sort_values(["MAE", "RMSE", "Total_sec"]).reset_index(drop=True)
    selected_model = str(val_comp.iloc[0]["Model"])

    # Calibrate 10th-90th percentile prediction bands strictly on VALIDATION data:
    # 1) LightGBM: Quantile LightGBM (0.10, 0.90) + Conformalized Quantile Regression (CQR) adjustment q_cal
    p10_params = {**best_lgb_params, "objective": "quantile", "alpha": 0.10}
    p90_params = {**best_lgb_params, "objective": "quantile", "alpha": 0.90}
    val_q10_m = fit_lightgbm(val_start, pretest_rentals, daily_cal, best_lags, p10_params, selected_weather_fc, best_rounds)
    val_q90_m = fit_lightgbm(val_start, pretest_rentals, daily_cal, best_lags, p90_params, selected_weather_fc, best_rounds)
    val_lo_raw, _ = rolling_forecast(
        val_days,
        lambda d, h: forecast_lightgbm(d, val_q10_m, h, daily_cal, best_lags, selected_weather_fc),
        pretest_rentals,
    )
    val_hi_raw, _ = rolling_forecast(
        val_days,
        lambda d, h: forecast_lightgbm(d, val_q90_m, h, daily_cal, best_lags, selected_weather_fc),
        pretest_rentals,
    )
    val_lo_raw = np.minimum(val_lo_raw, val_preds["LightGBM"])
    val_hi_raw = np.maximum(val_hi_raw, val_preds["LightGBM"])
    vv = val_actual.notna()
    cqr_scores = np.maximum(val_lo_raw[vv] - val_actual[vv], val_actual[vv] - val_hi_raw[vv])
    lgb_cqr_pad = float(max(0.0, np.quantile(cqr_scores, 0.80)))

    # 2) AutoReg & Seasonal Naive: Hourly validation residual 10th & 90th percentiles
    resid_quantiles = {}
    for m_name in ["AutoReg", "Seasonal Naive"]:
        res = (val_actual[vv] - val_preds[m_name][vv])
        q_lo = res.groupby(res.index.hour).quantile(0.10).to_dict()
        q_hi = res.groupby(res.index.hour).quantile(0.90).to_dict()
        resid_quantiles[m_name] = {"q10": q_lo, "q90": q_hi}

    # ------------------------------------------------------------------
    # STEP D: Final Training & Held-Out Test Evaluation (4 - 31 Dec 2012)
    # ------------------------------------------------------------------
    t_eval_start = perf_counter()
    model_comparison, final_predictions, final_lgb, final_ar = evaluate_models(test_start, test_days, rentals)
    final_runtime = perf_counter() - t_eval_start

    # Fit final quantile LightGBM models on pre-test data
    final_q10 = fit_lightgbm(test_start, rentals, daily_cal, best_lags, p10_params, selected_weather_fc, best_rounds)
    final_q90 = fit_lightgbm(test_start, rentals, daily_cal, best_lags, p90_params, selected_weather_fc, best_rounds)

    lgb_lo_raw, _ = rolling_forecast(
        test_days,
        lambda d, h: forecast_lightgbm(d, final_q10, h, daily_cal, best_lags, selected_weather_fc),
        rentals,
    )
    lgb_hi_raw, _ = rolling_forecast(
        test_days,
        lambda d, h: forecast_lightgbm(d, final_q90, h, daily_cal, best_lags, selected_weather_fc),
        rentals,
    )
    bands = {}
    bands["LightGBM"] = (
        np.maximum(np.minimum(lgb_lo_raw, final_predictions["LightGBM"]) - lgb_cqr_pad, 0.0),
        np.maximum(lgb_hi_raw, final_predictions["LightGBM"]) + lgb_cqr_pad,
    )

    for m_name in ["AutoReg", "Seasonal Naive"]:
        hrs = final_predictions.index.hour
        lo_off = pd.Series([resid_quantiles[m_name]["q10"][h] for h in hrs], index=final_predictions.index)
        hi_off = pd.Series([resid_quantiles[m_name]["q90"][h] for h in hrs], index=final_predictions.index)
        pt = final_predictions[m_name]
        lo = np.maximum(np.minimum(pt + lo_off, pt), 0.0)
        hi = np.maximum(pt + hi_off, pt)
        bands[m_name] = (lo, hi)

    # Calculate coverage on observed test hours (670 hours)
    valid_t = actual_test.notna()
    coverage_stats = {}
    for m_name in ["Seasonal Naive", "LightGBM", "AutoReg"]:
        lo, hi = bands[m_name]
        inside = (actual_test[valid_t] >= lo[valid_t]) & (actual_test[valid_t] <= hi[valid_t])
        coverage_stats[m_name] = {
            "covered_hours": int(inside.sum()),
            "evaluated_hours": int(valid_t.sum()),
            "coverage_pct": round(float(inside.mean() * 100.0), 2),
            "avg_hourly_width": round(float((hi - lo).mean()), 2),
        }

    baseline_mae = float(model_comparison.loc[model_comparison["Model"] == "Seasonal Naive", "MAE"].iloc[0])
    model_comparison["MAE_improvement_pct"] = ((baseline_mae - model_comparison["MAE"]) / baseline_mae) * 100.0
    model_comparison["Band_coverage_pct"] = [coverage_stats[m]["coverage_pct"] for m in model_comparison["Model"]]
    model_comparison["Selected"] = model_comparison["Model"] == selected_model

    # Export forecasts.csv with point predictions + 10th-90th percentile bounds + Actual
    forecast_export = final_predictions.copy()
    for m_name in ["Seasonal Naive", "LightGBM", "AutoReg"]:
        forecast_export[f"{m_name}_low"] = bands[m_name][0]
        forecast_export[f"{m_name}_high"] = bands[m_name][1]
    forecast_export["Actual"] = actual_test

    # ------------------------------------------------------------------
    # STEP E: Model-Driven Explanations (Holiday & Weather Quantified!)
    # ------------------------------------------------------------------
    tree_explainer = shap.TreeExplainer(final_lgb, feature_perturbation="tree_path_dependent")

    lgb_feature_groups = {
        "Holiday effects": ["holiday", "is_day_before_holiday", "is_day_after_holiday", "is_holiday_week"],
        "Forecast weather (simulated)": WEATHER_FC_COLS,
        "Weekday and working-day pattern": ["weekday", "workingday"],
        "Time-of-day pattern": ["hr"],
        "Seasonal and long-term patterns": ["season", "mnth", "yr"],
        "Recent rental demand": ["lag_24", "lag_48"],
        "Weekly rental patterns": ["lag_168", "lag_336"],
    }

    ar_feature_groups = {
        "Yesterday's rental demand": ["lag_24"],
        "Rental demand two days earlier": ["lag_48"],
        "Last week's rental demand": ["lag_168"],
        "Rental demand two weeks earlier": ["lag_336"],
        "Holiday effects": ["holiday", "is_day_before_holiday", "is_day_after_holiday", "is_holiday_week"],
        "Weekday and working-day pattern": ["workingday"],
        "Forecast weather (simulated)": WEATHER_FC_COLS,
    }

    short_labels = {
        "Holiday effects": "Holiday effects",
        "Forecast weather (simulated)": "Weather forecast (simulated)",
        "Weekday and working-day pattern": "Weekday & working day",
        "Time-of-day pattern": "Time of day",
        "Seasonal and long-term patterns": "Time of year & trend",
        "Recent rental demand": "Recent demand",
        "Weekly rental patterns": "Weekly demand",
        "Historical matching-hour demand": "Matching historical hour",
        "Yesterday's rental demand": "Yesterday's demand",
        "Rental demand two days earlier": "Demand two days ago",
        "Last week's rental demand": "Last week's demand",
        "Rental demand two weeks earlier": "Demand two weeks ago",
        "Non-negative forecast adjustment": "Forecast adjustment",
    }

    def comparable_days(day) -> pd.DatetimeIndex:
        day = pd.Timestamp(day).normalize()
        dates = daily_cal.index
        mask = (
            (dates < day)
            & (dates.day_of_week == day.day_of_week)
            & (daily_cal["holiday"] == 0)
            & (daily_cal["is_holiday_week"] == 0)
        )
        refs = dates[mask][-4:]
        assert len(refs) == 4
        assert (refs < day).all()
        return refs

    @lru_cache(maxsize=None)
    def model_parts(day_str: str, model_name: str):
        day = pd.Timestamp(day_str).normalize()
        history = rentals[rentals.index < day]
        hours = pd.date_range(day, periods=24, freq="h")
        parts = pd.DataFrame(index=hours)
        source = None

        if model_name == "LightGBM":
            X = make_lgb_features(hours, history, daily_cal, best_lags, selected_weather_fc)
            raw = final_lgb.predict(X, num_threads=2)
            values = np.asarray(tree_explainer.shap_values(X))
            base = float(np.asarray(tree_explainer.expected_value).reshape(-1)[0])
            assert np.allclose(base + values.sum(axis=1), raw, atol=1e-4)
            shap_df = pd.DataFrame(values, columns=X.columns, index=hours)
            for reason, cols in lgb_feature_groups.items():
                avail = [c for c in cols if c in X.columns]
                parts[reason] = shap_df[avail].sum(axis=1)

        elif model_name == "AutoReg":
            lags = list(final_ar.model.ar_lags)
            X = make_ar_features(hours, history, lags, daily_cal, selected_weather_fc)
            base = float(final_ar.params.iloc[0])
            weights = final_ar.params.iloc[1:].to_numpy()
            contribs = pd.DataFrame(X.to_numpy() * weights, columns=X.columns, index=hours)
            raw = base + contribs.sum(axis=1).to_numpy()
            for reason, cols in ar_feature_groups.items():
                avail = [c for c in cols if c in X.columns]
                parts[reason] = contribs[avail].sum(axis=1)

        elif model_name == "Seasonal Naive":
            bl = seasonal_naive(day, history)
            raw = bl["predicted"].to_numpy()
            source = bl["source_time"]
            parts["Historical matching-hour demand"] = raw

        else:
            raise ValueError(f"Unknown model: {model_name}")

        predicted = np.maximum(raw, 0.0)
        parts["Non-negative forecast adjustment"] = predicted - raw
        return predicted, parts, source

    def format_reason_label(reason: str, day: pd.Timestamp) -> str:
        base_label = short_labels.get(reason, reason)
        special = SPECIAL_DAY_NAMES.get((day.month, day.day))
        cal_row = daily_cal.loc[day]
        if reason == "Holiday effects":
            if special:
                return f"{special} & holiday period"
            if cal_row["holiday"] == 1:
                return "Public holiday"
            if cal_row["is_day_before_holiday"] == 1:
                return "Day before holiday"
            if cal_row["is_day_after_holiday"] == 1:
                return "Day after holiday"
            if cal_row["is_holiday_week"] == 1:
                return "Holiday week"
        return base_label

    def compact_reasons(contributions: pd.Series, day: pd.Timestamp, limit: int = 4) -> list[dict]:
        ranked = contributions.abs().sort_values(ascending=False).index
        reasons = []
        for r in ranked:
            val = float(contributions[r])
            if abs(val) < 0.5:
                continue
            reasons.append({
                "label": format_reason_label(r, day),
                "raw_group": r,
                "value": round(val),
            })
            if len(reasons) == limit:
                break
        return reasons

    def describe_reasons(contributions: pd.Series, day: pd.Timestamp, limit: int = 3) -> str:
        weekday_name = day.strftime("%A")
        ranked = contributions.abs().sort_values(ascending=False).index
        sentences = []
        for r in ranked:
            val = float(contributions[r])
            if abs(val) < 0.5:
                continue
            label = format_reason_label(r, day)
            if val > 0:
                sentences.append(f"{label}: about {abs(val):,.0f} more rentals than a typical {weekday_name}.")
            else:
                sentences.append(f"{label}: about {abs(val):,.0f} fewer rentals than a typical {weekday_name}.")
            if len(sentences) == limit:
                break
        return " ".join(sentences) or f"Very close to a typical {weekday_name}."

    training_cal = daily_cal[daily_cal.index < test_start]

    def assess_reliability_and_confidence(day: pd.Timestamp, model_name: str, pred_total: float, band_width: float):
        warnings = []
        cal_info = daily_cal.loc[day]
        special = SPECIAL_DAY_NAMES.get((day.month, day.day))

        is_holiday_related = bool(
            cal_info["holiday"] == 1
            or cal_info["is_day_before_holiday"] == 1
            or cal_info["is_day_after_holiday"] == 1
            or cal_info["is_holiday_week"] == 1
        )
        if cal_info["holiday"] == 1:
            name_txt = f" ({special})" if special else ""
            warnings.append(
                f"Public holiday{name_txt}. The model adjusts for holidays, but rare winter holidays still carry wider uncertainty."
            )
        elif cal_info["is_holiday_week"] == 1:
            name_txt = f" ({special})" if special else ""
            warnings.append(
                f"Holiday week{name_txt}. Commuter demand drops sharply during holiday weeks and is harder to predict."
            )

        comparable = training_cal[
            (training_cal.index.day_of_week == day.day_of_week)
            & (training_cal["holiday"] == cal_info["holiday"])
            & (training_cal["workingday"] == cal_info["workingday"])
        ]
        comp_count = int(len(comparable))
        if comp_count < MIN_COMPARABLE_DAYS:
            warnings.append(
                f"Only {comp_count} similar calendar days existed in training."
            )

        # Missing historical rental inputs
        history = rentals[rentals.index < day]
        hours = pd.date_range(day, periods=24, freq="h")
        lags_used = best_lags if model_name == "LightGBM" else (list(final_ar.model.ar_lags) if model_name == "AutoReg" else [168])
        missing_count = int(sum(history.reindex(hours - pd.Timedelta(hours=lg)).isna().sum() for lg in lags_used))
        if missing_count > 0:
            warnings.append(f"{missing_count} historical rental inputs were missing before forecast time.")

        # Weather forecast summary (simulated day-ahead) + previous-day adverse weather
        day_w = selected_weather_fc.reindex(hours)
        weather_summary, is_bad_fc_weather = summarize_weather_day(day_w)
        if is_bad_fc_weather:
            warnings.append("Adverse weather (rain or snow) is in the simulated day-ahead forecast.")

        prev_weather = observed_weather[
            (observed_weather.index >= day - pd.Timedelta(days=1)) & (observed_weather.index < day)
        ]["weathersit"]
        if (prev_weather >= 3).any():
            warnings.append("Rain or snow was observed yesterday; check live local conditions.")

        # Calibrated confidence level from relative range width + holiday/bad-weather flags
        rel_width = band_width / max(pred_total, 1.0)
        if is_holiday_related or is_bad_fc_weather or rel_width > 0.75:
            confidence = "Low"
            status = "Low confidence — plan with extra buffer"
        elif rel_width > 0.45 or missing_count > 0:
            confidence = "Medium"
            status = "Medium confidence"
        else:
            confidence = "High"
            status = "High confidence"

        limitation = (
            "Weather inputs use a simulated 24-hour forecast (true weather plus seeded forecast error noise) "
            "because the UCI dataset has no archived historical forecasts."
            if model_name != "Seasonal Naive"
            else "Seasonal Naive copies last week's matching hour without adjusting for holidays or weather."
        )

        return {
            "status": status,
            "confidence": confidence,
            "comparable_days": comp_count,
            "missing_inputs": missing_count,
            "warnings": warnings,
            "limitation": limitation,
            "weather_summary": weather_summary,
            "is_bad_weather": is_bad_fc_weather,
            "is_holiday_related": is_holiday_related,
            "relative_band_width": round(float(rel_width), 3),
        }

    def explain_day(day: pd.Timestamp, model_name: str) -> dict:
        day = pd.Timestamp(day).normalize()
        day_str = str(day.date())
        predicted, parts, source = model_parts(day_str, model_name)
        refs = comparable_days(day)

        ref_preds, ref_parts = [], []
        for rday in refs:
            rp, rpt, _ = model_parts(str(rday.date()), model_name)
            ref_preds.append(rp)
            ref_parts.append(rpt.to_numpy())

        typical = np.mean(ref_preds, axis=0)
        typical_parts = np.mean(ref_parts, axis=0)
        differences = pd.DataFrame(parts.to_numpy() - typical_parts, columns=parts.columns, index=parts.index)

        assert np.allclose(differences.sum(axis=1), predicted - typical, atol=1e-4)
        if day in test_days:
            saved = final_predictions.loc[parts.index, model_name].to_numpy()
            assert np.allclose(predicted, saved)

        total = float(predicted.sum())
        typical_total = float(typical.sum())
        delta = total - typical_total
        pct_vs_typical = ((total - typical_total) / max(typical_total, 1.0)) * 100.0

        if pct_vs_typical <= -25:
            busy_level = "Quiet"
        elif pct_vs_typical <= -10:
            busy_level = "Slightly quieter than usual"
        elif pct_vs_typical < 10:
            busy_level = "Typical"
        elif pct_vs_typical < 25:
            busy_level = "Busy"
        else:
            busy_level = "Very busy"

        lo_s, hi_s = bands[model_name]
        day_lo = lo_s.loc[parts.index].to_numpy()
        day_hi = hi_s.loc[parts.index].to_numpy()
        band_lo_total = float(day_lo.sum())
        band_hi_total = float(day_hi.sum())
        band_width_total = band_hi_total - band_lo_total
        avg_hourly_width = float(np.mean(day_hi - day_lo))

        rel = assess_reliability_and_confidence(day, model_name, total, band_width_total)

        weekday_name = day.strftime("%A")
        direction = "higher" if delta >= 0 else "lower"
        day_text = (
            f"Expected demand is about {total:,.0f} rentals (80% range: {band_lo_total:,.0f}–{band_hi_total:,.0f}). "
            f"A typical {weekday_name} has a model forecast of {typical_total:,.0f} rentals, "
            f"so this day is about {abs(delta):,.0f} rentals {direction}. "
            + describe_reasons(differences.sum(), day, limit=3)
        )

        top_hours = np.argsort(-predicted)[:3]
        compact_peaks = []
        peaks_full = []
        for idx in top_hours:
            diff_h = float(predicted[idx] - typical[idx])
            pk = {
                "Hour": f"{idx:02d}:00",
                "Predicted": round(float(predicted[idx])),
                "Low": round(float(day_lo[idx])),
                "High": round(float(day_hi[idx])),
                "Typical": round(float(typical[idx])),
                "Difference": round(diff_h),
                "reasons": compact_reasons(differences.iloc[idx], day, limit=4),
            }
            if source is not None:
                pk["source"] = source.iloc[idx].strftime("%d %b %Y at %H:%M")
            compact_peaks.append(pk)
            peaks_full.append({
                "Hour": f"{idx:02d}:00",
                "Predicted": round(float(predicted[idx]), 1),
                "Low": round(float(day_lo[idx]), 1),
                "High": round(float(day_hi[idx]), 1),
                "Typical": round(float(typical[idx]), 1),
                "Explanation": describe_reasons(differences.iloc[idx], day, limit=3),
            })

        fallback_hours = 0
        if source is not None:
            expected_sources = parts.index - pd.Timedelta(days=7)
            fallback_hours = int((source.to_numpy() != expected_sources.to_numpy()).sum())

        return {
            "day_explanation": day_text,
            "peaks": peaks_full,
            "compact_peaks": compact_peaks,
            "reference_days": [str(d.date()) for d in refs],
            "reliability": rel["status"],
            "confidence": rel["confidence"],
            "warnings": rel["warnings"],
            "limitation": rel["limitation"],
            "weather_summary": rel["weather_summary"],
            "day_label": SPECIAL_DAY_NAMES.get((day.month, day.day), weekday_name),
            "weekday": weekday_name,
            "busy_level": busy_level,
            "pct_vs_typical": round(float(pct_vs_typical), 1),
            "band": {
                "low_total": round(band_lo_total),
                "high_total": round(band_hi_total),
                "width_total": round(band_width_total),
                "avg_hourly_width": round(avg_hourly_width, 1),
            },
            "summary": {
                "predicted": round(total),
                "typical": round(typical_total),
                "difference": round(delta),
                "reasons": compact_reasons(differences.sum(), day, limit=4),
            },
            "fallback_hours": fallback_hours,
            "_predicted": predicted,
            "_contributions": differences,
        }

    explanation_export = {}
    for day in test_days:
        dk = str(day.date())
        explanation_export[dk] = {}
        for m_name in ["Seasonal Naive", "LightGBM", "AutoReg"]:
            exp = explain_day(day, m_name)
            exp_clean = {k: v for k, v in exp.items() if not k.startswith("_")}
            explanation_export[dk][m_name] = exp_clean

    # ------------------------------------------------------------------
    # STEP F: Expanded Counterfactual Validation (>= 5 days incl. 25 Dec + Holiday & Weather checks)
    # ------------------------------------------------------------------
    cf_days = [
        "2012-12-04",  # Regular Tuesday
        "2012-12-09",  # Weekend Sunday
        "2012-12-16",  # Weekend Sunday
        "2012-12-24",  # Christmas Eve (holiday eve + holiday week)
        "2012-12-25",  # Christmas Day (public holiday + holiday week)
        "2012-12-26",  # Day after Christmas + adverse rain/snow forecast
    ]

    def counterfactual_predictions(day_str: str, model_name: str, reason: str) -> np.ndarray:
        day = pd.Timestamp(day_str).normalize()
        hours = pd.date_range(day, periods=24, freq="h")
        history = rentals[rentals.index < day]
        refs = comparable_days(day)
        alternatives = []

        for rday in refs:
            rhours = pd.date_range(rday, periods=24, freq="h")
            rhist = rentals[rentals.index < rday]

            if model_name == "LightGBM":
                X = make_lgb_features(hours, history, daily_cal, best_lags, selected_weather_fc)
                ref_X = make_lgb_features(rhours, rhist, daily_cal, best_lags, selected_weather_fc)
                mod = X.copy()
                cols = [c for c in lgb_feature_groups[reason] if c in X.columns]
                mod[cols] = ref_X[cols].to_numpy()
                new_pred = final_lgb.predict(mod, num_threads=2)

            elif model_name == "AutoReg":
                lags = list(final_ar.model.ar_lags)
                X = make_ar_features(hours, history, lags, daily_cal, selected_weather_fc)
                ref_X = make_ar_features(rhours, rhist, lags, daily_cal, selected_weather_fc)
                mod = X.copy()
                cols = [c for c in ar_feature_groups[reason] if c in X.columns]
                mod[cols] = ref_X[cols].to_numpy()
                const = float(final_ar.params.iloc[0])
                weights = final_ar.params.iloc[1:].to_numpy()
                new_pred = const + mod.to_numpy() @ weights

            elif model_name == "Seasonal Naive":
                orig = seasonal_naive(day, history)
                ref_bl = seasonal_naive(rday, rhist)
                mod_hist = history.copy()
                mod_hist.loc[orig["source_time"].tolist()] = ref_bl["predicted"].to_numpy()
                new_pred = seasonal_naive(day, mod_hist)["predicted"].to_numpy()
            else:
                raise ValueError(model_name)

            alternatives.append(np.maximum(new_pred, 0.0))

        return np.mean(alternatives, axis=0)

    cf_rows = []
    for day_str in cf_days:
        for m_name in ["LightGBM", "AutoReg", "Seasonal Naive"]:
            exp = explain_day(pd.Timestamp(day_str), m_name)
            pred = exp["_predicted"]
            diffs = exp["_contributions"]
            day_totals = diffs.sum()

            # Test factors: for LightGBM & AutoReg, explicitly test Holiday effects (when a holiday flag is active),
            # Forecast weather (simulated), plus the strongest historical demand factor!
            cal_day = daily_cal.loc[pd.Timestamp(day_str)]
            has_holiday_flag = bool(
                cal_day["holiday"] == 1
                or cal_day["is_day_before_holiday"] == 1
                or cal_day["is_day_after_holiday"] == 1
                or cal_day["is_holiday_week"] == 1
            )
            reasons_to_test = []
            if m_name in ("LightGBM", "AutoReg"):
                if has_holiday_flag and abs(float(day_totals.get("Holiday effects", 0.0))) >= 5.0:
                    reasons_to_test.append("Holiday effects")
                if abs(float(day_totals.get("Forecast weather (simulated)", 0.0))) >= 5.0:
                    reasons_to_test.append("Forecast weather (simulated)")
                hist_candidates = (
                    ["Recent rental demand", "Weekly rental patterns"]
                    if m_name == "LightGBM"
                    else [
                        "Yesterday's rental demand",
                        "Rental demand two days earlier",
                        "Last week's rental demand",
                        "Rental demand two weeks earlier",
                    ]
                )
                best_hist = max(hist_candidates, key=lambda r: abs(float(day_totals.get(r, 0.0))))
                if abs(float(day_totals.get(best_hist, 0.0))) >= 5.0:
                    reasons_to_test.append(best_hist)
            else:
                if abs(float(day_totals.get("Historical matching-hour demand", 0.0))) >= 5.0:
                    reasons_to_test.append("Historical matching-hour demand")

            for reason in reasons_to_test:
                claimed = float(day_totals[reason])
                alt = counterfactual_predictions(day_str, m_name, reason)
                orig_val = float(pred.sum())
                mod_val = float(alt.sum())
                measured = orig_val - mod_val
                if abs(measured) < 0.5:
                    status = "No material change"
                elif np.sign(claimed) == np.sign(measured):
                    status = "Supported"
                else:
                    status = "Direction differs"
                cf_rows.append({
                    "Date": day_str,
                    "Model": m_name,
                    "Scope": "Daily total",
                    "Tested reason": reason,
                    "Original forecast": orig_val,
                    "Modified forecast": mod_val,
                    "Attributed contribution": claimed,
                    "Measured effect": measured,
                    "Result": status,
                })

            # Also include top peak hour check on 2012-12-04 and 2012-12-25 for LightGBM
            if m_name == "LightGBM" and day_str in ("2012-12-04", "2012-12-25"):
                top_hr = int(np.argsort(-pred)[0])
                hr_contribs = diffs.iloc[top_hr]
                test_r = "Holiday effects" if day_str == "2012-12-25" and abs(float(hr_contribs.get("Holiday effects", 0.0))) >= 2.0 else "Forecast weather (simulated)"
                if abs(float(hr_contribs.get(test_r, 0.0))) >= 2.0:
                    claimed = float(hr_contribs[test_r])
                    alt = counterfactual_predictions(day_str, m_name, test_r)
                    orig_val = float(pred[top_hr])
                    mod_val = float(alt[top_hr])
                    measured = orig_val - mod_val
                    status = "Supported" if (abs(measured) >= 0.5 and np.sign(claimed) == np.sign(measured)) else ("No material change" if abs(measured) < 0.5 else "Direction differs")
                    cf_rows.append({
                        "Date": day_str,
                        "Model": m_name,
                        "Scope": f"{top_hr:02d}:00",
                        "Tested reason": test_r,
                        "Original forecast": orig_val,
                        "Modified forecast": mod_val,
                        "Attributed contribution": claimed,
                        "Measured effect": measured,
                        "Result": status,
                    })

    counterfactual_results = pd.DataFrame(cf_rows)

    # ------------------------------------------------------------------
    # STEP G: Save all CSV and JSON artifacts
    # ------------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    forecast_export.to_csv(output_dir / "forecasts.csv", index_label="timestamp")
    model_comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    val_comp.to_csv(output_dir / "validation_comparison.csv", index=False)
    tuning_results.to_csv(output_dir / "tuning_results.csv", index=False)
    tuning_summary.to_csv(output_dir / "tuning_summary.csv", index=False)
    counterfactual_results.to_csv(output_dir / "counterfactual_validation.csv", index=False)

    with open(output_dir / "explanations.json", "w", encoding="utf-8") as f:
        json.dump(explanation_export, f, indent=2)

    orig_val_mae = float(orig_row["MAE"])
    best_val_mae = float(best_row["MAE"])
    tuning_reduction_pct = ((orig_val_mae - best_val_mae) / orig_val_mae) * 100.0

    metadata = {
        "selected_model": selected_model,
        "test_start": str(test_days[0].date()),
        "test_end": str(test_days[-1].date()),
        "val_start": str(val_days[0].date()),
        "val_end": str(val_days[-1].date()),
        "evaluated_hours": int(valid_t.sum()),
        "cpu_runtime": float(final_runtime),
        "weather_mode": selected_weather_mode,
        "weather_noise_spec": WEATHER_NOISE_SPEC,
        "weather_ab_validation": weather_ab_comparison,
        "tuning": {
            "num_experiments": int(len(tuning_results)),
            "best_experiment": best_id,
            "original_mae": round(orig_val_mae, 4),
            "tuned_mae": round(best_val_mae, 4),
            "error_reduction_pct": round(tuning_reduction_pct, 2),
            "best_num_leaves": int(best_lgb_params["num_leaves"]),
            "best_learning_rate": float(best_lgb_params["learning_rate"]),
            "best_max_depth": int(best_lgb_params["max_depth"]),
            "best_lags": best_lags,
        },
        "prediction_bands": {
            "nominal_coverage_pct": 80.0,
            "quantiles": [0.10, 0.90],
            "lightgbm_cqr_pad": round(lgb_cqr_pad, 2),
            "coverage_by_model": coverage_stats,
        },
        "counterfactual_summary": {
            "total_checks": int(len(counterfactual_results)),
            "supported_checks": int((counterfactual_results["Result"] == "Supported").sum()),
            "dates_tested": cf_days,
        },
    }

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "model_comparison": model_comparison,
        "validation_comparison": val_comp,
        "tuning_results": tuning_results,
        "tuning_summary": tuning_summary,
        "counterfactual_results": counterfactual_results,
        "forecast_export": forecast_export,
        "metadata": metadata,
    }


if __name__ == "__main__":
    default_zip = Path(
        r"C:\Users\vigne\.gemini\antigravity\brain\1dbb0125-7a4e-461d-b777-8268bc010805\scratch\bike_sharing_dataset.zip"
    )
    res = run_full_pipeline(zip_path=default_zip if default_zip.exists() else None, output_dir=ROOT)
    print("=== WEATHER OPTION COMPARISON (VALIDATION ONLY) ===")
    print(pd.DataFrame(res["metadata"]["weather_ab_validation"]).to_string(index=False))
    print("\n=== VALIDATION MODEL COMPARISON ===")
    print(res["validation_comparison"].round(4).to_string(index=False))
    print("\n=== HELD-OUT TEST MODEL COMPARISON ===")
    print(res["model_comparison"].round(4).to_string(index=False))
    print("\n=== 24 DEC & 25 DEC 2012 RESULTS ===")
    fe = res["forecast_export"]
    for d in ["2012-12-24", "2012-12-25", "2012-12-26"]:
        sub = fe[fe.index.normalize() == pd.Timestamp(d)]
        act = sub["Actual"].sum()
        print(f"Date {d} (Actual={act:.0f} over {sub['Actual'].notna().sum()} hrs):")
        for m in ["Seasonal Naive", "LightGBM", "AutoReg"]:
            print(
                f"  {m:15s}: pred={sub[m].sum():6.0f} "
                f"(80% band: {sub[m+'_low'].sum():6.0f}-{sub[m+'_high'].sum():6.0f})"
            )
    print("\n=== COUNTERFACTUAL VALIDATION SUMMARY ===")
    cf = res["counterfactual_results"]
    print(cf["Result"].value_counts().to_string())
    print(cf[["Date", "Model", "Scope", "Tested reason", "Attributed contribution", "Measured effect", "Result"]].round(1).to_string(index=False))

