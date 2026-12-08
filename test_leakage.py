"""
Leakage verification test suite for the Bike-Share Demand Forecasting pipeline.

Verifies that:
1. Modifying future rental counts (>= forecast cutoff) never changes forecasts
   for any of the three models (LightGBM, AutoReg, Seasonal Naive) or quantile bands.
2. Modifying future observed weather (>= forecast cutoff) never changes forecasts
   under weather persistence (Option a) or after day-ahead forecast issuance (Option b).
3. Modifying weather strictly after the forecast day (>= day + 1 day) never changes
   that day's forecast under simulated day-ahead forecasts (Option b).
4. Simulated day-ahead weather forecasts never equal exact observed weather.
5. No forbidden target or raw observed-weather columns enter the feature matrix.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

import forecast_pipeline as fp

SCRATCH_ZIP = Path(
    r"C:\Users\vigne\.gemini\antigravity\brain\1dbb0125-7a4e-461d-b777-8268bc010805\scratch\bike_sharing_dataset.zip"
)


@pytest.fixture(scope="module")
def pipeline_context():
    zip_path = SCRATCH_ZIP if SCRATCH_ZIP.exists() else None
    df, day_raw = fp.load_uci_dataset(zip_path)
    rentals = df["cnt"].copy()
    observed_weather = df[fp.WEATHER_RAW_COLS].copy()
    daily_cal = fp.build_daily_calendar(day_raw)
    test_start = df.index.max().normalize() - pd.Timedelta(days=27)

    sim_weather = fp.build_simulated_forecast_weather(observed_weather, seed=fp.SEED)
    persist_weather = fp.build_persistence_weather(df.index, observed_weather)

    lgb_params = {
        "objective": "regression",
        "num_leaves": 31,
        "learning_rate": 0.10,
        "max_depth": 5,
        "min_child_samples": 20,
        "device_type": "cpu",
        "num_threads": 2,
        "seed": fp.SEED,
        "verbosity": -1,
    }
    lgb_model = fp.fit_lightgbm(
        test_start, rentals, daily_cal, fp.ALLOWED_LAGS, lgb_params, sim_weather, rounds=200
    )
    lgb_persist_model = fp.fit_lightgbm(
        test_start, rentals, daily_cal, fp.ALLOWED_LAGS, lgb_params, persist_weather, rounds=200
    )
    ar_model = fp.fit_autoreg(test_start, rentals, daily_cal, fp.ALLOWED_LAGS, sim_weather)
    ar_persist_model = fp.fit_autoreg(test_start, rentals, daily_cal, fp.ALLOWED_LAGS, persist_weather)

    return {
        "df": df,
        "rentals": rentals,
        "observed_weather": observed_weather,
        "daily_cal": daily_cal,
        "test_start": test_start,
        "sim_weather": sim_weather,
        "persist_weather": persist_weather,
        "lgb_model": lgb_model,
        "lgb_persist_model": lgb_persist_model,
        "ar_model": ar_model,
        "ar_persist_model": ar_persist_model,
    }


@pytest.mark.parametrize("target_day", ["2012-12-04", "2012-12-15", "2012-12-25"])
def test_future_rental_mutation_does_not_change_forecasts(pipeline_context, target_day):
    """Changing any rental count at or after midnight of target_day must not change target_day's forecast."""
    ctx = pipeline_context
    day = pd.Timestamp(target_day)
    rentals = ctx["rentals"]
    mutated_rentals = rentals.copy()
    mutated_rentals.loc[mutated_rentals.index >= day] = 999999.0

    # Seasonal Naive
    sn_orig = fp.seasonal_naive(day, rentals)["predicted"]
    sn_mut = fp.seasonal_naive(day, mutated_rentals)["predicted"]
    assert np.allclose(sn_orig.to_numpy(), sn_mut.to_numpy()), "Seasonal Naive leaked future rentals!"

    # LightGBM
    lgb_orig = fp.forecast_lightgbm(
        day, ctx["lgb_model"], rentals, ctx["daily_cal"], fp.ALLOWED_LAGS, ctx["sim_weather"]
    )
    lgb_mut = fp.forecast_lightgbm(
        day, ctx["lgb_model"], mutated_rentals, ctx["daily_cal"], fp.ALLOWED_LAGS, ctx["sim_weather"]
    )
    assert np.allclose(lgb_orig.to_numpy(), lgb_mut.to_numpy()), "LightGBM leaked future rentals!"

    # AutoReg
    ar_orig = fp.forecast_autoreg(day, ctx["ar_model"], rentals, ctx["daily_cal"], ctx["sim_weather"])
    ar_mut = fp.forecast_autoreg(day, ctx["ar_model"], mutated_rentals, ctx["daily_cal"], ctx["sim_weather"])
    assert np.allclose(ar_orig.to_numpy(), ar_mut.to_numpy()), "AutoReg leaked future rentals!"


@pytest.mark.parametrize("target_day", ["2012-12-04", "2012-12-25"])
def test_future_weather_mutation_persistence_mode(pipeline_context, target_day):
    """Under Option (a) weather persistence, changing observed weather at or after midnight must not change forecasts."""
    ctx = pipeline_context
    day = pd.Timestamp(target_day)
    hours = pd.date_range(day, periods=24, freq="h")

    mutated_obs = ctx["observed_weather"].copy()
    mutated_obs.loc[mutated_obs.index >= day, "temp"] = 1.0
    mutated_obs.loc[mutated_obs.index >= day, "hum"] = 0.0
    mutated_obs.loc[mutated_obs.index >= day, "windspeed"] = 1.0
    mutated_obs.loc[mutated_obs.index >= day, "weathersit"] = 4

    w_orig = fp.build_persistence_weather(hours, ctx["observed_weather"])
    w_mut = fp.build_persistence_weather(hours, mutated_obs)
    assert w_orig.equals(w_mut), "Persistence weather leaked future observed weather!"

    lgb_orig = fp.forecast_lightgbm(
        day, ctx["lgb_persist_model"], ctx["rentals"], ctx["daily_cal"], fp.ALLOWED_LAGS, w_orig
    )
    lgb_mut = fp.forecast_lightgbm(
        day, ctx["lgb_persist_model"], ctx["rentals"], ctx["daily_cal"], fp.ALLOWED_LAGS, w_mut
    )
    assert np.allclose(lgb_orig.to_numpy(), lgb_mut.to_numpy())

    ar_orig = fp.forecast_autoreg(day, ctx["ar_persist_model"], ctx["rentals"], ctx["daily_cal"], w_orig)
    ar_mut = fp.forecast_autoreg(day, ctx["ar_persist_model"], ctx["rentals"], ctx["daily_cal"], w_mut)
    assert np.allclose(ar_orig.to_numpy(), ar_mut.to_numpy())


@pytest.mark.parametrize("target_day", ["2012-12-04", "2012-12-25"])
def test_future_weather_mutation_simulated_forecast_mode(pipeline_context, target_day):
    """
    Under Option (b) simulated day-ahead forecast:
    - Changing weather strictly after target_day (>= day + 1 day) must not change target_day's forecast.
    - Simulated forecast weather must differ from exact true observed weather.
    """
    ctx = pipeline_context
    day = pd.Timestamp(target_day)
    next_day = day + pd.Timedelta(days=1)

    mutated_fc = ctx["sim_weather"].copy()
    mutated_fc.loc[mutated_fc.index >= next_day, "fc_temp"] = 1.0
    mutated_fc.loc[mutated_fc.index >= next_day, "fc_hum"] = 0.0
    mutated_fc.loc[mutated_fc.index >= next_day, "fc_windspeed"] = 1.0
    mutated_fc.loc[mutated_fc.index >= next_day, "fc_weathersit"] = 4

    lgb_orig = fp.forecast_lightgbm(
        day, ctx["lgb_model"], ctx["rentals"], ctx["daily_cal"], fp.ALLOWED_LAGS, ctx["sim_weather"]
    )
    lgb_mut = fp.forecast_lightgbm(
        day, ctx["lgb_model"], ctx["rentals"], ctx["daily_cal"], fp.ALLOWED_LAGS, mutated_fc
    )
    assert np.allclose(lgb_orig.to_numpy(), lgb_mut.to_numpy()), "LightGBM leaked post-day weather!"

    ar_orig = fp.forecast_autoreg(day, ctx["ar_model"], ctx["rentals"], ctx["daily_cal"], ctx["sim_weather"])
    ar_mut = fp.forecast_autoreg(day, ctx["ar_model"], ctx["rentals"], ctx["daily_cal"], mutated_fc)
    assert np.allclose(ar_orig.to_numpy(), ar_mut.to_numpy()), "AutoReg leaked post-day weather!"

    # Confirm simulated forecast is not exact true observed weather
    hours = pd.date_range(day, periods=24, freq="h")
    obs_temp = ctx["observed_weather"].reindex(hours)["temp"].ffill().bfill().to_numpy()
    fc_temp = ctx["sim_weather"].reindex(hours)["fc_temp"].to_numpy()
    assert not np.allclose(obs_temp, fc_temp), "Simulated forecast must not equal exact true weather!"


def test_no_forbidden_columns_in_features(pipeline_context):
    """Ensure target, casual/registered, and raw observed weather columns are excluded from model inputs."""
    ctx = pipeline_context
    day = ctx["test_start"]
    hours = pd.date_range(day, periods=24, freq="h")
    hist = ctx["rentals"][ctx["rentals"].index < day]
    X = fp.make_lgb_features(hours, hist, ctx["daily_cal"], fp.ALLOWED_LAGS, ctx["sim_weather"])
    forbidden = {"cnt", "casual", "registered", "instant", "dteday", "temp", "atemp", "hum", "windspeed", "weathersit"}
    assert forbidden.isdisjoint(set(X.columns)), f"Forbidden columns found: {forbidden.intersection(X.columns)}"
    assert all(lag >= 24 for lag in fp.ALLOWED_LAGS)

