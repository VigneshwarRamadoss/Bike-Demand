"""
Bike-Share Demand Forecasting Pipeline (leakage-safe, holiday- and weather-aware).

HEADLINE RESULTS use only information that is available at forecast time:
  * holiday / calendar flags (known in advance),
  * rental counts at least 24 hours old,
  * the previous day's last observed weather carried forward ("weather persistence").

Two other versions are run for comparison only and written to a SEPARATE table
(weather_variant_comparison.csv):
  * "Calendar and holidays only" (no weather input at all) - a reference, and
  * "Simulated weather forecast, offline experiment" - true weather plus seeded random
    noise. This is NOT available at forecast time (it starts from the true weather of the
    target day), so it is never used for the headline MAE / RMSE.

Artifacts written for app.py:
  forecasts.csv, model_comparison.csv, validation_comparison.csv, tuning_results.csv,
  tuning_summary.csv, counterfactual_validation.csv, explanations.json, metadata.json,
  weather_variant_comparison.csv
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import urllib.request
import zipfile
from datetime import datetime, timezone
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
DATA_DIR = ROOT / "data"
LOCAL_ZIP = DATA_DIR / "bike_sharing_dataset.zip"
UCI_URL = "https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip"

# Reproducible seed and documented 24-hour simulated weather forecast error sizes.
# These are used ONLY by the offline experiment (never by the headline results).
SEED = 42
WEATHER_NOISE_SPEC = {
    "temp_sd_norm": 0.05,           # ~2.05 C on the UCI 41 C scale
    "hum_sd_norm": 0.10,            # ~10 percentage points of relative humidity
    "windspeed_sd_norm": 0.09,      # ~6.0 km/h on the UCI 67 km/h scale
    "weathersit_exact_prob": 0.82,  # sky category: 82% exact
    "weathersit_shift_prob": 0.09,  # 9% one category higher, 9% one lower (clipped 1..4)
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
NOMINAL_COVERAGE_PCT = 80.0  # 10th-90th percentile band

HEADLINE_VARIANT = "persistence"
WEATHER_VARIANTS = {
    "calendar_only": {
        "label": "Calendar and holidays only (no weather)",
        "role": "Reference",
        "forecast_time_only": True,
        "weather_group": None,
    },
    "persistence": {
        "label": "Previous-day weather persistence (headline)",
        "role": "Headline",
        "forecast_time_only": True,
        "weather_group": "Previous-day weather (assumed to continue)",
    },
    "simulated": {
        "label": "Simulated weather forecast, offline experiment",
        "role": "Offline experiment",
        "forecast_time_only": False,
        "weather_group": "Simulated weather forecast (offline experiment)",
    },
}

MODEL_NAMES = ["Seasonal Naive", "LightGBM", "AutoReg"]

SPECIAL_DAY_NAMES = {
    (12, 24): "Christmas Eve",
    (12, 25): "Christmas Day",
    (12, 26): "Day after Christmas",
    (12, 31): "New Year's Eve",
    (1, 1): "New Year's Day",
}

ARTIFACT_FILES = [
    "forecasts.csv",
    "model_comparison.csv",
    "validation_comparison.csv",
    "tuning_results.csv",
    "tuning_summary.csv",
    "counterfactual_validation.csv",
    "explanations.json",
    "weather_variant_comparison.csv",
]


# ----------------------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------------------
def download_uci_zip(dest: Path) -> Path:
    """Download the official UCI zip and cache it at `dest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(UCI_URL, timeout=60) as resp:
        data = resp.read()
    zipfile.ZipFile(io.BytesIO(data)).testzip()  # raises if the download is corrupt
    dest.write_bytes(data)
    return dest


def load_uci_dataset(zip_path: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load hour.csv / day.csv from a local cache (data/) or download from UCI."""
    candidates = []
    if zip_path is not None:
        candidates.append(Path(zip_path))
    env_zip = os.environ.get("UCI_BIKE_ZIP")
    if env_zip:
        candidates.append(Path(env_zip))
    candidates.append(LOCAL_ZIP)

    chosen = next((p for p in candidates if p.exists()), None)
    if chosen is None:
        chosen = download_uci_zip(LOCAL_ZIP)

    with zipfile.ZipFile(chosen) as z:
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
    df = hour_df.reindex(full_index)  # missing hours stay NaN (never filled with zero)
    return df, day_df


# ----------------------------------------------------------------------------------------
# Calendar and weather inputs
# ----------------------------------------------------------------------------------------
def build_daily_calendar(day_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calendar features that are known years in advance.

    UCI marks only the weekday-observed DC holidays, so fixed-date holidays that fall on a
    weekend (25 Dec 2011, 1 Jan 2011, 1 Jan 2012) were left as holiday=0. Jan 1, Jul 4 and
    Dec 25 are always flagged. Also adds day-before / day-after-holiday and holiday-week flags.
    """
    cal = day_df.copy()
    cal["dteday"] = pd.to_datetime(cal["dteday"])
    cal = cal.set_index("dteday")[["season", "yr", "mnth", "holiday", "weekday", "workingday"]].copy()

    for dt in cal.index:
        if (dt.month, dt.day) in {(1, 1), (7, 4), (12, 25)}:
            cal.loc[dt, "holiday"] = 1
            cal.loc[dt, "workingday"] = 0

    hol = cal["holiday"]
    cal["is_day_before_holiday"] = hol.shift(-1, fill_value=0).astype(int)
    cal["is_day_after_holiday"] = hol.shift(1, fill_value=0).astype(int)

    # 31 Dec 2012 is the day before New Year's Day (1 Jan 2013 is outside the table).
    if pd.Timestamp("2012-12-31") in cal.index:
        cal.loc[pd.Timestamp("2012-12-31"), "is_day_before_holiday"] = 1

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
    HEADLINE weather input: weather persistence (uses only forecast-time information).

    For every target day d, the weather columns are the LAST weather observed strictly before
    midnight of day d (the previous day's last observation), repeated across all 24 hours of d.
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
    OFFLINE EXPERIMENT ONLY: "simulated weather forecast" = TRUE weather of the target hour plus
    seeded random noise sized like a typical 24-hour forecast error. Because it starts from the
    true target-day weather it is NOT information available at forecast time, so results that
    use it are never reported as headline results.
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
        ff["temp"].to_numpy() + rng.normal(0.0, WEATHER_NOISE_SPEC["temp_sd_norm"], n), 0.0, 1.0
    )
    sim["fc_hum"] = np.clip(
        ff["hum"].to_numpy() + rng.normal(0.0, WEATHER_NOISE_SPEC["hum_sd_norm"], n), 0.0, 1.0
    )
    sim["fc_windspeed"] = np.clip(
        ff["windspeed"].to_numpy() + rng.normal(0.0, WEATHER_NOISE_SPEC["windspeed_sd_norm"], n), 0.0, 1.0
    )
    return sim[WEATHER_FC_COLS]


# ----------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------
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
                (history.index.day_of_week == hour.day_of_week) & (history.index.hour == hour.hour)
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
    daily_use = [c for c in CALENDAR_COLS if c != "hr"]
    X = daily_cal.reindex(hours.normalize())[daily_use].copy()
    X.index = hours
    X["hr"] = hours.hour
    X = X[CALENDAR_COLS].copy()
    assert X[CALENDAR_COLS].notna().all().all()

    for lag in lags:
        assert lag >= 24
        X[f"lag_{lag}"] = history.reindex(hours - pd.Timedelta(hours=lag)).to_numpy()

    if weather_fc is not None:
        w = weather_fc.reindex(hours)
        assert w.notna().all().all()
        for c in WEATHER_FC_COLS:
            X[c] = w[c].to_numpy()
    return X


def fit_lightgbm(end_date, rentals, daily_cal, lags, params, weather_fc=None, rounds: int = 200) -> lgb.Booster:
    history = rentals[rentals.index < pd.Timestamp(end_date)]
    X = make_lgb_features(history.index, history, daily_cal, lags, weather_fc)
    valid = history.notna()
    return lgb.train(params, lgb.Dataset(X.loc[valid], label=history.loc[valid]), num_boost_round=rounds)


def forecast_lightgbm(day, model, rentals, daily_cal, lags, weather_fc=None) -> pd.Series:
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


def make_ar_exog(hours, daily_cal, weather_fc=None) -> pd.DataFrame:
    exog = daily_cal.reindex(hours.normalize())[AR_EXOG_CAL_COLS].copy()
    exog.index = hours
    if weather_fc is not None:
        w = weather_fc.reindex(hours)
        for c in WEATHER_FC_COLS:
            exog[c] = w[c].to_numpy()
    assert exog.notna().all().all()
    return exog


def make_ar_features(hours, history, lags, daily_cal, weather_fc=None) -> pd.DataFrame:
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


def fit_autoreg(end_date, rentals, daily_cal, lags, weather_fc=None):
    history = fill_ar_history(rentals[rentals.index < pd.Timestamp(end_date)])
    exog = make_ar_exog(history.index, daily_cal, weather_fc)
    return AutoReg(
        history, lags=sorted(lags), exog=exog, trend="c", seasonal=False, missing="raise"
    ).fit()


def forecast_autoreg(day, model, rentals, daily_cal, weather_fc=None) -> pd.Series:
    day = pd.Timestamp(day).normalize()
    history = rentals[rentals.index < day]
    hours = pd.date_range(day, periods=24, freq="h")
    lags = list(model.model.ar_lags)
    X = make_ar_features(hours, history, lags, daily_cal, weather_fc)
    preds = float(model.params.iloc[0]) + X.to_numpy() @ model.params.iloc[1:].to_numpy()
    return pd.Series(np.maximum(preds, 0.0), index=hours, name="predicted")


def rolling_forecast(days, forecast_fn, rental_data: pd.Series) -> tuple[pd.Series, float]:
    results = []
    start = perf_counter()
    for day in days:
        history = rental_data[rental_data.index < day]
        daily = forecast_fn(day, history)
        assert len(daily) == 24
        assert daily.index.equals(pd.date_range(day, periods=24, freq="h"))
        results.append(daily)
    return pd.concat(results), perf_counter() - start


def calculate_metrics(actual: pd.Series, predicted: pd.Series) -> tuple[float, float]:
    actual = actual.reindex(predicted.index)
    valid = actual.notna()
    assert valid.any()
    assert predicted.notna().all()
    errors = actual[valid] - predicted[valid]
    return float(np.abs(errors).mean()), float(np.sqrt((errors ** 2).mean()))


def summarize_weather_day(day_weather: pd.DataFrame | None) -> tuple[str, bool]:
    """Plain-English description of the weather input the model used for the day."""
    if day_weather is None:
        return "No weather input used", False
    avg_temp_c = float(day_weather["fc_temp"].mean() * 41.0)
    max_ws = int(day_weather["fc_weathersit"].max())
    mode_ws = int(day_weather["fc_weathersit"].mode().iloc[0])
    avg_wind_kmh = float(day_weather["fc_windspeed"].mean() * 67.0)

    if avg_temp_c < 8:
        temp_desc = f"cold (about {avg_temp_c:.0f} °C)"
    elif avg_temp_c < 16:
        temp_desc = f"cool (about {avg_temp_c:.0f} °C)"
    elif avg_temp_c < 24:
        temp_desc = f"mild (about {avg_temp_c:.0f} °C)"
    else:
        temp_desc = f"warm (about {avg_temp_c:.0f} °C)"

    ws_map = {1: "mostly clear", 2: "cloudy or misty", 3: "light rain or snow", 4: "heavy rain or snow"}
    sky_desc = ws_map.get(max_ws if max_ws >= 3 else mode_ws, "mixed skies")
    wind_desc = "windy" if avg_wind_kmh >= 22 else "light to moderate wind"
    return f"{temp_desc}, {sky_desc}, {wind_desc}", max_ws >= 3


# ----------------------------------------------------------------------------------------
# One full variant = tuning (validation only) + validation + held-out test + prediction bands
# ----------------------------------------------------------------------------------------
BASE_LGB_PARAMS = {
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


def prepare_context(zip_path=None) -> dict:
    df, day_raw = load_uci_dataset(zip_path)
    rentals = df["cnt"].copy()
    observed_weather = df[WEATHER_RAW_COLS].copy()
    daily_cal = build_daily_calendar(day_raw)

    test_start = df.index.max().normalize() - pd.Timedelta(days=27)  # 2012-12-04
    val_start = test_start - pd.Timedelta(days=28)                   # 2012-11-06
    val_days = pd.date_range(val_start, periods=28, freq="D")
    test_days = pd.date_range(test_start, periods=28, freq="D")
    pretest = rentals[rentals.index < test_start]

    ctx = {
        "df": df,
        "rentals": rentals,
        "observed_weather": observed_weather,
        "daily_cal": daily_cal,
        "test_start": test_start,
        "val_start": val_start,
        "val_days": val_days,
        "test_days": test_days,
        "pretest_rentals": pretest,
        "val_actual": pretest[pretest.index >= val_start],
        "actual_test": rentals[rentals.index >= test_start],
    }
    assert len(ctx["val_actual"]) == 28 * 24
    assert len(ctx["actual_test"]) == 28 * 24
    return ctx


def build_weather_inputs(ctx: dict) -> dict:
    obs = ctx["observed_weather"]
    return {
        "calendar_only": None,
        "persistence": build_persistence_weather(ctx["df"].index, obs),
        "simulated": build_simulated_forecast_weather(obs, seed=SEED),
    }


def evaluate_models(ctx, start_date, days, rental_data, weather_fc, best_lags, best_params, best_rounds):
    daily_cal = ctx["daily_cal"]
    train_times = {"Seasonal Naive": 0.0}

    t0 = perf_counter()
    m_lgb = fit_lightgbm(start_date, rental_data, daily_cal, best_lags, best_params, weather_fc, best_rounds)
    train_times["LightGBM"] = perf_counter() - t0

    t0 = perf_counter()
    m_ar = fit_autoreg(start_date, rental_data, daily_cal, ALLOWED_LAGS, weather_fc)
    train_times["AutoReg"] = perf_counter() - t0

    fns = {
        "Seasonal Naive": lambda d, h: seasonal_naive(d, h)["predicted"],
        "LightGBM": lambda d, h: forecast_lightgbm(d, m_lgb, h, daily_cal, best_lags, weather_fc),
        "AutoReg": lambda d, h: forecast_autoreg(d, m_ar, h, daily_cal, weather_fc),
    }

    rows, preds_dict = [], {}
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


def run_variant(ctx: dict, key: str, weather_fc: pd.DataFrame | None) -> dict:
    """Tune on validation only, pick the model on validation, then evaluate on the held-out test."""
    daily_cal = ctx["daily_cal"]
    val_start, val_days, test_start, test_days = (
        ctx["val_start"], ctx["val_days"], ctx["test_start"], ctx["test_days"]
    )
    pretest, val_actual, rentals, actual_test = (
        ctx["pretest_rentals"], ctx["val_actual"], ctx["rentals"], ctx["actual_test"]
    )

    # --- Tuning: 8 experiments, VALIDATION period only (test period is never touched) ---
    experiments, configurations = [], {}
    for i, (leaves, lr, lags) in enumerate(
        product([31, 15], [0.05, 0.10], [[24, 48, 168, 336], [24, 168]]), start=1
    ):
        t0 = perf_counter()
        params = {**BASE_LGB_PARAMS, "num_leaves": leaves, "learning_rate": lr}
        m = fit_lightgbm(val_start, pretest, daily_cal, lags, params, weather_fc, 200)
        preds, _ = rolling_forecast(
            val_days,
            lambda d, h, m=m, lg=lags: forecast_lightgbm(d, m, h, daily_cal, lg, weather_fc),
            pretest,
        )
        mae, rmse = calculate_metrics(val_actual, preds)
        configurations[i] = {"params": params, "lags": list(lags), "rounds": 200}
        experiments.append({
            "experiment": i, "num_leaves": leaves, "learning_rate": lr, "lags": str(lags),
            "MAE": mae, "RMSE": rmse, "runtime_sec": perf_counter() - t0,
        })

    tuning_results = pd.DataFrame(experiments).sort_values(["MAE", "RMSE", "runtime_sec"]).reset_index(drop=True)
    best_id = int(tuning_results.iloc[0]["experiment"])
    best = configurations[best_id]
    best_params, best_lags, best_rounds = best["params"], best["lags"], best["rounds"]

    idx = tuning_results.set_index("experiment")
    orig_row, best_row = idx.loc[1], tuning_results.iloc[0]  # experiment 1 = original settings
    tuning_summary = pd.DataFrame([
        {"Setting": "Number of leaves", "Before": "31", "After": "15",
         "MAE before": float(orig_row["MAE"]), "MAE after": float(idx.loc[5, "MAE"])},
        {"Setting": "Learning rate", "Before": "0.05", "After": "0.10",
         "MAE before": float(orig_row["MAE"]), "MAE after": float(idx.loc[3, "MAE"])},
        {"Setting": "Historical lags", "Before": "4 lags", "After": "2 lags",
         "MAE before": float(orig_row["MAE"]), "MAE after": float(idx.loc[2, "MAE"])},
    ])

    # --- Validation comparison and model selection (before the test period is touched) ---
    val_comp, val_preds, _, _ = evaluate_models(
        ctx, val_start, val_days, pretest, weather_fc, best_lags, best_params, best_rounds
    )
    val_comp = val_comp.sort_values(["MAE", "RMSE", "Total_sec"]).reset_index(drop=True)
    selected_model = str(val_comp.iloc[0]["Model"])

    # --- Prediction bands, calibrated on validation data only ---
    p10 = {**best_params, "objective": "quantile", "alpha": 0.10}
    p90 = {**best_params, "objective": "quantile", "alpha": 0.90}
    vq10 = fit_lightgbm(val_start, pretest, daily_cal, best_lags, p10, weather_fc, best_rounds)
    vq90 = fit_lightgbm(val_start, pretest, daily_cal, best_lags, p90, weather_fc, best_rounds)
    v_lo, _ = rolling_forecast(
        val_days, lambda d, h: forecast_lightgbm(d, vq10, h, daily_cal, best_lags, weather_fc), pretest
    )
    v_hi, _ = rolling_forecast(
        val_days, lambda d, h: forecast_lightgbm(d, vq90, h, daily_cal, best_lags, weather_fc), pretest
    )
    v_lo = np.minimum(v_lo, val_preds["LightGBM"])
    v_hi = np.maximum(v_hi, val_preds["LightGBM"])
    vv = val_actual.notna()
    cqr_scores = np.maximum(v_lo[vv] - val_actual[vv], val_actual[vv] - v_hi[vv])
    lgb_cqr_pad = float(max(0.0, np.quantile(cqr_scores, 0.80)))

    resid_q = {}
    for m_name in ["AutoReg", "Seasonal Naive"]:
        res = val_actual[vv] - val_preds[m_name][vv]
        resid_q[m_name] = {
            "q10": res.groupby(res.index.hour).quantile(0.10).to_dict(),
            "q90": res.groupby(res.index.hour).quantile(0.90).to_dict(),
        }

    # --- Held-out test: final models trained on data before 4 Dec 2012 ---
    t_eval = perf_counter()
    model_comparison, final_predictions, final_lgb, final_ar = evaluate_models(
        ctx, test_start, test_days, rentals, weather_fc, best_lags, best_params, best_rounds
    )
    final_runtime = perf_counter() - t_eval

    q10m = fit_lightgbm(test_start, rentals, daily_cal, best_lags, p10, weather_fc, best_rounds)
    q90m = fit_lightgbm(test_start, rentals, daily_cal, best_lags, p90, weather_fc, best_rounds)
    t_lo, _ = rolling_forecast(
        test_days, lambda d, h: forecast_lightgbm(d, q10m, h, daily_cal, best_lags, weather_fc), rentals
    )
    t_hi, _ = rolling_forecast(
        test_days, lambda d, h: forecast_lightgbm(d, q90m, h, daily_cal, best_lags, weather_fc), rentals
    )
    bands = {
        "LightGBM": (
            np.maximum(np.minimum(t_lo, final_predictions["LightGBM"]) - lgb_cqr_pad, 0.0),
            np.maximum(t_hi, final_predictions["LightGBM"]) + lgb_cqr_pad,
        )
    }
    for m_name in ["AutoReg", "Seasonal Naive"]:
        hrs = final_predictions.index.hour
        lo_off = pd.Series([resid_q[m_name]["q10"][h] for h in hrs], index=final_predictions.index)
        hi_off = pd.Series([resid_q[m_name]["q90"][h] for h in hrs], index=final_predictions.index)
        pt = final_predictions[m_name]
        bands[m_name] = (np.maximum(np.minimum(pt + lo_off, pt), 0.0), np.maximum(pt + hi_off, pt))

    valid_t = actual_test.notna()
    coverage = {}
    for m_name in MODEL_NAMES:
        lo, hi = bands[m_name]
        inside = (actual_test[valid_t] >= lo[valid_t]) & (actual_test[valid_t] <= hi[valid_t])
        coverage[m_name] = {
            "covered_hours": int(inside.sum()),
            "evaluated_hours": int(valid_t.sum()),
            "coverage_pct": round(float(inside.mean() * 100.0), 2),
            "avg_hourly_width": round(float((hi - lo).mean()), 2),
        }

    base_mae = float(model_comparison.loc[model_comparison["Model"] == "Seasonal Naive", "MAE"].iloc[0])
    model_comparison["MAE_improvement_pct"] = (base_mae - model_comparison["MAE"]) / base_mae * 100.0
    model_comparison["Band_coverage_pct"] = [coverage[m]["coverage_pct"] for m in model_comparison["Model"]]
    model_comparison["Avg_band_width"] = [coverage[m]["avg_hourly_width"] for m in model_comparison["Model"]]
    model_comparison["Selected"] = model_comparison["Model"] == selected_model

    return {
        "key": key,
        "weather_fc": weather_fc,
        "tuning_results": tuning_results,
        "tuning_summary": tuning_summary,
        "best_id": best_id,
        "best_params": best_params,
        "best_lags": best_lags,
        "best_rounds": best_rounds,
        "orig_val_mae": float(orig_row["MAE"]),
        "best_val_mae": float(best_row["MAE"]),
        "val_comp": val_comp,
        "selected_model": selected_model,
        "model_comparison": model_comparison,
        "final_predictions": final_predictions,
        "final_lgb": final_lgb,
        "final_ar": final_ar,
        "bands": bands,
        "coverage": coverage,
        "lgb_cqr_pad": lgb_cqr_pad,
        "final_runtime": final_runtime,
    }


# ----------------------------------------------------------------------------------------
# Explanations and counterfactual checks (headline variant only)
# ----------------------------------------------------------------------------------------
def build_explanations(ctx: dict, res: dict, weather_group: str | None):
    rentals, daily_cal, observed_weather = ctx["rentals"], ctx["daily_cal"], ctx["observed_weather"]
    test_days, test_start = ctx["test_days"], ctx["test_start"]
    weather_fc = res["weather_fc"]
    best_lags, final_lgb, final_ar = res["best_lags"], res["final_lgb"], res["final_ar"]
    final_predictions, bands = res["final_predictions"], res["bands"]
    WG = weather_group or "Weather"

    tree_explainer = shap.TreeExplainer(final_lgb, feature_perturbation="tree_path_dependent")

    lgb_groups = {
        "Holiday effects": ["holiday", "is_day_before_holiday", "is_day_after_holiday", "is_holiday_week"],
        WG: WEATHER_FC_COLS,
        "Weekday and working-day pattern": ["weekday", "workingday"],
        "Time-of-day pattern": ["hr"],
        "Seasonal and long-term patterns": ["season", "mnth", "yr"],
        "Recent rental demand": ["lag_24", "lag_48"],
        "Weekly rental patterns": ["lag_168", "lag_336"],
    }
    ar_groups = {
        "Yesterday's rental demand": ["lag_24"],
        "Rental demand two days earlier": ["lag_48"],
        "Last week's rental demand": ["lag_168"],
        "Rental demand two weeks earlier": ["lag_336"],
        "Holiday effects": ["holiday", "is_day_before_holiday", "is_day_after_holiday", "is_holiday_week"],
        "Weekday and working-day pattern": ["workingday"],
        WG: WEATHER_FC_COLS,
    }
    short_labels = {
        "Holiday effects": "Holiday effects",
        WG: WG,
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

    def comparable_days(day):
        day = pd.Timestamp(day).normalize()
        dates = daily_cal.index
        mask = (
            (dates < day)
            & (dates.day_of_week == day.day_of_week)
            & (daily_cal["holiday"] == 0)
            & (daily_cal["is_holiday_week"] == 0)
        )
        refs = dates[mask][-4:]
        assert len(refs) == 4 and (refs < day).all()
        return refs

    @lru_cache(maxsize=None)
    def model_parts(day_str, model_name):
        day = pd.Timestamp(day_str).normalize()
        history = rentals[rentals.index < day]
        hours = pd.date_range(day, periods=24, freq="h")
        parts = pd.DataFrame(index=hours)
        source = None

        if model_name == "LightGBM":
            X = make_lgb_features(hours, history, daily_cal, best_lags, weather_fc)
            raw = final_lgb.predict(X, num_threads=2)
            values = np.asarray(tree_explainer.shap_values(X))
            base = float(np.asarray(tree_explainer.expected_value).reshape(-1)[0])
            assert np.allclose(base + values.sum(axis=1), raw, atol=1e-4)
            shap_df = pd.DataFrame(values, columns=X.columns, index=hours)
            for reason, cols in lgb_groups.items():
                parts[reason] = shap_df[[c for c in cols if c in X.columns]].sum(axis=1)

        elif model_name == "AutoReg":
            lags = list(final_ar.model.ar_lags)
            X = make_ar_features(hours, history, lags, daily_cal, weather_fc)
            base = float(final_ar.params.iloc[0])
            weights = final_ar.params.iloc[1:].to_numpy()
            contribs = pd.DataFrame(X.to_numpy() * weights, columns=X.columns, index=hours)
            raw = base + contribs.sum(axis=1).to_numpy()
            for reason, cols in ar_groups.items():
                parts[reason] = contribs[[c for c in cols if c in X.columns]].sum(axis=1)

        elif model_name == "Seasonal Naive":
            bl = seasonal_naive(day, history)
            raw = bl["predicted"].to_numpy()
            source = bl["source_time"]
            parts["Historical matching-hour demand"] = raw
        else:
            raise ValueError(model_name)

        predicted = np.maximum(raw, 0.0)
        parts["Non-negative forecast adjustment"] = predicted - raw
        return predicted, parts, source

    def format_reason_label(reason, day):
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
        return short_labels.get(reason, reason)

    def compact_reasons(contributions, day, limit=4):
        reasons = []
        for r in contributions.abs().sort_values(ascending=False).index:
            val = float(contributions[r])
            if abs(val) < 0.5:
                continue
            reasons.append({"label": format_reason_label(r, day), "raw_group": r, "value": round(val)})
            if len(reasons) == limit:
                break
        return reasons

    def describe_reasons(contributions, day, limit=3):
        weekday_name = day.strftime("%A")
        sentences = []
        for r in contributions.abs().sort_values(ascending=False).index:
            val = float(contributions[r])
            if abs(val) < 0.5:
                continue
            label = format_reason_label(r, day)
            word = "more" if val > 0 else "fewer"
            sentences.append(f"{label}: about {abs(val):,.0f} {word} rentals than a typical {weekday_name}.")
            if len(sentences) == limit:
                break
        return " ".join(sentences) or f"Very close to a typical {weekday_name}."

    training_cal = daily_cal[daily_cal.index < test_start]

    def assess(day, model_name, pred_total, band_width):
        warnings = []
        cal_info = daily_cal.loc[day]
        special = SPECIAL_DAY_NAMES.get((day.month, day.day))
        is_holiday_related = bool(
            cal_info["holiday"] == 1 or cal_info["is_day_before_holiday"] == 1
            or cal_info["is_day_after_holiday"] == 1 or cal_info["is_holiday_week"] == 1
        )
        if cal_info["holiday"] == 1:
            name_txt = f" ({special})" if special else ""
            warnings.append(
                f"Public holiday{name_txt}. The model adjusts for holidays, but rare winter holidays "
                "still carry wider uncertainty."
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
            warnings.append(f"Only {comp_count} similar calendar days existed in training.")

        history = rentals[rentals.index < day]
        hours = pd.date_range(day, periods=24, freq="h")
        lags_used = best_lags if model_name == "LightGBM" else (
            list(final_ar.model.ar_lags) if model_name == "AutoReg" else [168]
        )
        missing_count = int(sum(history.reindex(hours - pd.Timedelta(hours=lg)).isna().sum() for lg in lags_used))
        if missing_count > 0:
            warnings.append(f"{missing_count} historical rental inputs were missing before forecast time.")

        day_w = weather_fc.reindex(hours) if weather_fc is not None else None
        weather_summary, is_bad_weather = summarize_weather_day(day_w)
        weather_used = model_name != "Seasonal Naive" and weather_fc is not None
        if weather_used and is_bad_weather:
            warnings.append(
                "The last weather observed yesterday was rain or snow, and the model assumes it continues "
                "(no real weather forecast is available)."
            )
        else:
            prev = observed_weather[
                (observed_weather.index >= day - pd.Timedelta(days=1)) & (observed_weather.index < day)
            ]["weathersit"]
            if (prev >= 3).any():
                warnings.append(
                    "Rain or snow was observed at some point yesterday; check the live local weather forecast."
                )

        rel_width = band_width / max(pred_total, 1.0)
        bad = weather_used and is_bad_weather
        if is_holiday_related or bad or rel_width > 0.75:
            confidence, status = "Low", "Low confidence - allow extra margin"
        elif rel_width > 0.45 or missing_count > 0:
            confidence, status = "Medium", "Medium confidence"
        else:
            confidence, status = "High", "High confidence"

        if model_name == "Seasonal Naive":
            limitation = "Seasonal Naive copies last week's matching hour without adjusting for holidays or weather."
        else:
            limitation = (
                "Weather input: yesterday's last observed weather carried forward (persistence). No real "
                "weather forecast is available in this dataset, so unexpected weather changes are not captured."
            )
        return {
            "status": status, "confidence": confidence, "comparable_days": comp_count,
            "missing_inputs": missing_count, "warnings": warnings, "limitation": limitation,
            "weather_summary": weather_summary, "is_bad_weather": bool(bad),
            "is_holiday_related": is_holiday_related, "relative_band_width": round(float(rel_width), 3),
        }

    def explain_day(day, model_name):
        day = pd.Timestamp(day).normalize()
        predicted, parts, source = model_parts(str(day.date()), model_name)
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
            assert np.allclose(predicted, final_predictions.loc[parts.index, model_name].to_numpy())

        total, typical_total = float(predicted.sum()), float(typical.sum())
        delta = total - typical_total
        pct = delta / max(typical_total, 1.0) * 100.0
        if pct <= -25:
            busy = "Quiet"
        elif pct <= -10:
            busy = "Slightly quieter than usual"
        elif pct < 10:
            busy = "Typical"
        elif pct < 25:
            busy = "Busy"
        else:
            busy = "Very busy"

        lo_s, hi_s = bands[model_name]
        day_lo, day_hi = lo_s.loc[parts.index].to_numpy(), hi_s.loc[parts.index].to_numpy()
        lo_total, hi_total = float(day_lo.sum()), float(day_hi.sum())
        rel = assess(day, model_name, total, hi_total - lo_total)

        weekday_name = day.strftime("%A")
        direction = "higher" if delta >= 0 else "lower"
        nominal = int(NOMINAL_COVERAGE_PCT)
        day_text = (
            f"Expected rentals (demand estimate): about {total:,.0f} ({nominal}% range: {lo_total:,.0f}-{hi_total:,.0f}). "
            f"A typical {weekday_name} has a model forecast of {typical_total:,.0f} rentals, so this day is about "
            f"{abs(delta):,.0f} rentals {direction}. " + describe_reasons(differences.sum(), day)
        )

        compact_peaks, peaks_full = [], []
        for i in np.argsort(-predicted)[:3]:
            pk = {
                "Hour": f"{i:02d}:00",
                "Predicted": round(float(predicted[i])),
                "Low": round(float(day_lo[i])),
                "High": round(float(day_hi[i])),
                "Typical": round(float(typical[i])),
                "Difference": round(float(predicted[i] - typical[i])),
                "reasons": compact_reasons(differences.iloc[i], day),
            }
            if source is not None:
                pk["source"] = source.iloc[i].strftime("%d %b %Y at %H:%M")
            compact_peaks.append(pk)
            peaks_full.append({
                "Hour": pk["Hour"], "Predicted": round(float(predicted[i]), 1),
                "Low": round(float(day_lo[i]), 1), "High": round(float(day_hi[i]), 1),
                "Typical": round(float(typical[i]), 1),
                "Explanation": describe_reasons(differences.iloc[i], day),
            })

        fallback_hours = 0
        if source is not None:
            fallback_hours = int((source.to_numpy() != (parts.index - pd.Timedelta(days=7)).to_numpy()).sum())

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
            "busy_level": busy,
            "pct_vs_typical": round(float(pct), 1),
            "band": {
                "low_total": round(lo_total),
                "high_total": round(hi_total),
                "width_total": round(hi_total - lo_total),
                "avg_hourly_width": round(float(np.mean(day_hi - day_lo)), 1),
            },
            "summary": {
                "predicted": round(total),
                "typical": round(typical_total),
                "difference": round(delta),
                "reasons": compact_reasons(differences.sum(), day),
            },
            "fallback_hours": fallback_hours,
            "_predicted": predicted,
            "_contributions": differences,
        }

    explanation_export = {}
    for day in test_days:
        dk = str(day.date())
        explanation_export[dk] = {}
        for m_name in MODEL_NAMES:
            exp = explain_day(day, m_name)
            explanation_export[dk][m_name] = {k: v for k, v in exp.items() if not k.startswith("_")}

    # ---------------- Counterfactual checks: 6 days incl. 25 Dec; holiday + weather factors ----------------
    cf_days = ["2012-12-04", "2012-12-09", "2012-12-16", "2012-12-24", "2012-12-25", "2012-12-26"]

    def counterfactual_predictions(day_str, model_name, reason):
        day = pd.Timestamp(day_str).normalize()
        hours = pd.date_range(day, periods=24, freq="h")
        history = rentals[rentals.index < day]
        alternatives = []
        for rday in comparable_days(day):
            rhours = pd.date_range(rday, periods=24, freq="h")
            rhist = rentals[rentals.index < rday]

            if model_name == "LightGBM":
                X = make_lgb_features(hours, history, daily_cal, best_lags, weather_fc)
                ref_X = make_lgb_features(rhours, rhist, daily_cal, best_lags, weather_fc)
                mod = X.copy()
                cols = [c for c in lgb_groups[reason] if c in X.columns]
                mod[cols] = ref_X[cols].to_numpy()
                new_pred = final_lgb.predict(mod, num_threads=2)
            elif model_name == "AutoReg":
                lags = list(final_ar.model.ar_lags)
                X = make_ar_features(hours, history, lags, daily_cal, weather_fc)
                ref_X = make_ar_features(rhours, rhist, lags, daily_cal, weather_fc)
                mod = X.copy()
                cols = [c for c in ar_groups[reason] if c in X.columns]
                mod[cols] = ref_X[cols].to_numpy()
                new_pred = float(final_ar.params.iloc[0]) + mod.to_numpy() @ final_ar.params.iloc[1:].to_numpy()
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

    def status_of(claimed, measured):
        if abs(measured) < 0.5:
            return "No material change"
        return "Supported" if np.sign(claimed) == np.sign(measured) else "Direction differs"

    cf_rows = []
    for day_str in cf_days:
        cal_day = daily_cal.loc[pd.Timestamp(day_str)]
        has_holiday_flag = bool(
            cal_day["holiday"] == 1 or cal_day["is_day_before_holiday"] == 1
            or cal_day["is_day_after_holiday"] == 1 or cal_day["is_holiday_week"] == 1
        )
        for m_name in MODEL_NAMES:
            exp = explain_day(pd.Timestamp(day_str), m_name)
            pred, diffs = exp["_predicted"], exp["_contributions"]
            totals = diffs.sum()

            reasons = []
            if m_name in ("LightGBM", "AutoReg") and weather_fc is not None:
                if has_holiday_flag and abs(float(totals.get("Holiday effects", 0.0))) >= 5.0:
                    reasons.append("Holiday effects")
                if abs(float(totals.get(WG, 0.0))) >= 5.0:
                    reasons.append(WG)
            elif m_name in ("LightGBM", "AutoReg"):
                if has_holiday_flag and abs(float(totals.get("Holiday effects", 0.0))) >= 5.0:
                    reasons.append("Holiday effects")
            if m_name == "LightGBM":
                hist_c = ["Recent rental demand", "Weekly rental patterns"]
            elif m_name == "AutoReg":
                hist_c = ["Yesterday's rental demand", "Rental demand two days earlier",
                          "Last week's rental demand", "Rental demand two weeks earlier"]
            else:
                hist_c = ["Historical matching-hour demand"]
            best_hist = max(hist_c, key=lambda r: abs(float(totals.get(r, 0.0))))
            if abs(float(totals.get(best_hist, 0.0))) >= 5.0:
                reasons.append(best_hist)

            for reason in reasons:
                claimed = float(totals[reason])
                alt = counterfactual_predictions(day_str, m_name, reason)
                orig_val, mod_val = float(pred.sum()), float(alt.sum())
                measured = orig_val - mod_val
                cf_rows.append({
                    "Date": day_str, "Model": m_name, "Scope": "Daily total", "Tested reason": reason,
                    "Original forecast": orig_val, "Modified forecast": mod_val,
                    "Attributed contribution": claimed, "Measured effect": measured,
                    "Result": status_of(claimed, measured),
                })

            # One peak-hour check for LightGBM on a normal day and on Christmas Day
            if m_name == "LightGBM" and day_str in ("2012-12-04", "2012-12-25"):
                top = int(np.argsort(-pred)[0])
                hc = diffs.iloc[top]
                test_r = "Holiday effects" if (
                    day_str == "2012-12-25" and abs(float(hc.get("Holiday effects", 0.0))) >= 2.0
                ) else WG
                if abs(float(hc.get(test_r, 0.0))) >= 2.0:
                    claimed = float(hc[test_r])
                    alt = counterfactual_predictions(day_str, m_name, test_r)
                    measured = float(pred[top]) - float(alt[top])
                    cf_rows.append({
                        "Date": day_str, "Model": m_name, "Scope": f"{top:02d}:00", "Tested reason": test_r,
                        "Original forecast": float(pred[top]), "Modified forecast": float(alt[top]),
                        "Attributed contribution": claimed, "Measured effect": measured,
                        "Result": status_of(claimed, measured),
                    })

    return explanation_export, pd.DataFrame(cf_rows), cf_days


# ----------------------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    """Hash with line endings normalised so the check survives Windows/Linux checkouts."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run_full_pipeline(zip_path=None, output_dir: Path = ROOT) -> dict:
    pipeline_start = perf_counter()
    ctx = prepare_context(zip_path)
    weather_inputs = build_weather_inputs(ctx)

    # The simulated forecast must differ from the exact true weather (it adds noise).
    true_temp = ctx["observed_weather"]["temp"].ffill().bfill().to_numpy()
    assert not np.allclose(weather_inputs["simulated"]["fc_temp"].to_numpy(), true_temp)

    results = {key: run_variant(ctx, key, weather_inputs[key]) for key in WEATHER_VARIANTS}
    head = results[HEADLINE_VARIANT]
    head_cfg = WEATHER_VARIANTS[HEADLINE_VARIANT]
    selected_model = head["selected_model"]
    actual_test = ctx["actual_test"]
    test_days = ctx["test_days"]
    valid_t = actual_test.notna()

    # --- Headline forecasts.csv (point forecast + 10th/90th percentile band + actual) ---
    forecast_export = head["final_predictions"].copy()
    for m in MODEL_NAMES:
        forecast_export[f"{m}_low"] = head["bands"][m][0]
        forecast_export[f"{m}_high"] = head["bands"][m][1]
    forecast_export["Actual"] = actual_test

    # --- Side-by-side weather variant table (headline vs offline experiment vs reference) ---
    rows = []
    for key, cfg in WEATHER_VARIANTS.items():
        r = results[key]
        for m in MODEL_NAMES:
            vrow = r["val_comp"].set_index("Model").loc[m]
            trow = r["model_comparison"].set_index("Model").loc[m]
            fp_ = r["final_predictions"][m]
            rows.append({
                "Variant": cfg["label"],
                "Role": cfg["role"],
                "Uses_only_forecast_time_information": "Yes" if cfg["forecast_time_only"] else "No",
                "Model": m,
                "Validation_MAE": float(vrow["MAE"]),
                "Validation_RMSE": float(vrow["RMSE"]),
                "Test_MAE": float(trow["MAE"]),
                "Test_RMSE": float(trow["RMSE"]),
                "Band_coverage_pct": r["coverage"][m]["coverage_pct"],
                "Avg_band_width": r["coverage"][m]["avg_hourly_width"],
                "Pred_24Dec": float(fp_[fp_.index.normalize() == pd.Timestamp("2012-12-24")].sum()),
                "Pred_25Dec": float(fp_[fp_.index.normalize() == pd.Timestamp("2012-12-25")].sum()),
            })
    variant_table = pd.DataFrame(rows)

    # --- Explanations + counterfactual validation for the headline variant ---
    explanation_export, counterfactual_results, cf_days = build_explanations(
        ctx, head, head_cfg["weather_group"]
    )

    # --- Write files ---
    output_dir.mkdir(parents=True, exist_ok=True)
    forecast_export.to_csv(output_dir / "forecasts.csv", index_label="timestamp")
    head["model_comparison"].to_csv(output_dir / "model_comparison.csv", index=False)
    head["val_comp"].to_csv(output_dir / "validation_comparison.csv", index=False)
    head["tuning_results"].to_csv(output_dir / "tuning_results.csv", index=False)
    head["tuning_summary"].to_csv(output_dir / "tuning_summary.csv", index=False)
    counterfactual_results.to_csv(output_dir / "counterfactual_validation.csv", index=False)
    variant_table.to_csv(output_dir / "weather_variant_comparison.csv", index=False)
    with open(output_dir / "explanations.json", "w", encoding="utf-8") as f:
        json.dump(explanation_export, f, indent=2)

    tuning_reduction = (head["orig_val_mae"] - head["best_val_mae"]) / head["orig_val_mae"] * 100.0
    import lightgbm, numpy, pandas, shap as shap_mod, statsmodels  # noqa: E402

    metadata = {
        "run_id": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "selected_model": selected_model,
        "test_start": str(test_days[0].date()),
        "test_end": str(test_days[-1].date()),
        "val_start": str(ctx["val_days"][0].date()),
        "val_end": str(ctx["val_days"][-1].date()),
        "forecast_days": int(len(test_days)),
        "evaluated_hours": int(valid_t.sum()),
        "cpu_runtime": float(head["final_runtime"]),
        "pipeline_total_runtime_sec": round(perf_counter() - pipeline_start, 2),
        "software": {
            "python": platform.python_version(),
            "pandas": pandas.__version__,
            "numpy": numpy.__version__,
            "lightgbm": lightgbm.__version__,
            "statsmodels": statsmodels.__version__,
            "shap": shap_mod.__version__,
        },
        "headline_weather": {
            "variant": HEADLINE_VARIANT,
            "label": head_cfg["label"],
            "uses_only_forecast_time_information": True,
            "description": (
                "The previous day's last observed weather is carried forward as the weather input for the "
                "whole target day. No weather forecast and no target-day weather is used."
            ),
        },
        "offline_experiment": {
            "variant": "simulated",
            "label": WEATHER_VARIANTS["simulated"]["label"],
            "uses_only_forecast_time_information": False,
            "description": (
                "True weather of the target day plus seeded random noise. This is not available at forecast "
                "time, so it is shown in a separate table and never used for headline results."
            ),
            "noise_spec": WEATHER_NOISE_SPEC,
        },
        "test_metrics": {
            m: {
                "MAE": round(float(head["model_comparison"].set_index("Model").loc[m, "MAE"]), 4),
                "RMSE": round(float(head["model_comparison"].set_index("Model").loc[m, "RMSE"]), 4),
                **head["coverage"][m],
            }
            for m in MODEL_NAMES
        },
        "tuning": {
            "num_experiments": int(len(head["tuning_results"])),
            "best_experiment": head["best_id"],
            "original_mae": round(head["orig_val_mae"], 4),
            "tuned_mae": round(head["best_val_mae"], 4),
            "error_reduction_pct": round(tuning_reduction, 2),
            "best_num_leaves": int(head["best_params"]["num_leaves"]),
            "best_learning_rate": float(head["best_params"]["learning_rate"]),
            "best_max_depth": int(head["best_params"]["max_depth"]),
            "best_lags": head["best_lags"],
        },
        "prediction_bands": {
            "nominal_coverage_pct": NOMINAL_COVERAGE_PCT,
            "quantiles": [0.10, 0.90],
            "lightgbm_cqr_pad": round(head["lgb_cqr_pad"], 2),
            "coverage_by_model": head["coverage"],
        },
        "counterfactual_summary": {
            "total_checks": int(len(counterfactual_results)),
            "supported_checks": int((counterfactual_results["Result"] == "Supported").sum()),
            "dates_tested": cf_days,
        },
    }
    # Fingerprint every data file so a test can prove they all come from this one run.
    metadata["artifacts"] = {name: file_sha256(output_dir / name) for name in ARTIFACT_FILES}
    metadata["pipeline_total_runtime_sec"] = round(perf_counter() - pipeline_start, 2)

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "model_comparison": head["model_comparison"],
        "validation_comparison": head["val_comp"],
        "variant_table": variant_table,
        "counterfactual_results": counterfactual_results,
        "forecast_export": forecast_export,
        "metadata": metadata,
    }


if __name__ == "__main__":
    t_start = perf_counter()
    out = run_full_pipeline()
    md = out["metadata"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("=== HEADLINE (previous-day weather persistence; forecast-time information only) ===")
    print(out["model_comparison"].round(4).to_string(index=False))
    print("\n=== VALIDATION (headline) ===")
    print(out["validation_comparison"].round(4).to_string(index=False))
    print("\n=== WEATHER VARIANTS SIDE BY SIDE ===")
    print(out["variant_table"].round(2).to_string(index=False))
    print("\n=== COUNTERFACTUAL RESULTS ===")
    print(out["counterfactual_results"]["Result"].value_counts().to_string())
    print(f"\nSelected model: {md['selected_model']}")
    print(f"28-day train+forecast CPU time (headline, 3 models): {md['cpu_runtime']:.2f} s")
    print(f"Full pipeline wall time: {perf_counter() - t_start:.1f} s")
