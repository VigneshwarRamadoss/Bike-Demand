"""
Leakage tests for the Bike-Share Demand Forecasting pipeline.

What is checked
  1. Changing any rental count at or after the forecast time never changes that day's forecast
     (all three models).
  2. HEADLINE weather input (previous-day persistence): changing the observed weather at or after
     the forecast time never changes the weather input or the forecast.
  3. OFFLINE EXPERIMENT weather ("simulated weather forecast"): it starts from the TRUE weather of the
     target day, so it DOES change when the target-day truth changes. That is exactly why it is
     labelled "offline experiment" and is never used for headline results. The test documents this.
  4. No forbidden columns (target, casual/registered, raw observed weather) enter the model inputs.
"""

import numpy as np
import pandas as pd
import pytest

import forecast_pipeline as fp

LGB_PARAMS = {
    "objective": "regression", "num_leaves": 31, "learning_rate": 0.10, "max_depth": 5,
    "min_child_samples": 20, "device_type": "cpu", "num_threads": 2, "seed": fp.SEED, "verbosity": -1,
}


@pytest.fixture(scope="module")
def ctx():
    c = fp.prepare_context()
    rentals, cal, ts = c["rentals"], c["daily_cal"], c["test_start"]
    weather = fp.build_weather_inputs(c)
    c["weather"] = weather
    c["lgb_persist"] = fp.fit_lightgbm(ts, rentals, cal, fp.ALLOWED_LAGS, LGB_PARAMS, weather["persistence"])
    c["ar_persist"] = fp.fit_autoreg(ts, rentals, cal, fp.ALLOWED_LAGS, weather["persistence"])
    c["lgb_sim"] = fp.fit_lightgbm(ts, rentals, cal, fp.ALLOWED_LAGS, LGB_PARAMS, weather["simulated"])
    return c


@pytest.mark.parametrize("target_day", ["2012-12-04", "2012-12-15", "2012-12-25"])
def test_future_rental_change_does_not_change_forecast(ctx, target_day):
    day = pd.Timestamp(target_day)
    rentals = ctx["rentals"]
    mutated = rentals.copy()
    mutated.loc[mutated.index >= day] = 999999.0
    cal, w = ctx["daily_cal"], ctx["weather"]["persistence"]

    a = fp.seasonal_naive(day, rentals)["predicted"].to_numpy()
    b = fp.seasonal_naive(day, mutated)["predicted"].to_numpy()
    assert np.allclose(a, b), "Seasonal Naive used a future rental value"

    a = fp.forecast_lightgbm(day, ctx["lgb_persist"], rentals, cal, fp.ALLOWED_LAGS, w).to_numpy()
    b = fp.forecast_lightgbm(day, ctx["lgb_persist"], mutated, cal, fp.ALLOWED_LAGS, w).to_numpy()
    assert np.allclose(a, b), "LightGBM used a future rental value"

    a = fp.forecast_autoreg(day, ctx["ar_persist"], rentals, cal, w).to_numpy()
    b = fp.forecast_autoreg(day, ctx["ar_persist"], mutated, cal, w).to_numpy()
    assert np.allclose(a, b), "AutoReg used a future rental value"


@pytest.mark.parametrize("target_day", ["2012-12-04", "2012-12-25"])
def test_headline_weather_ignores_weather_at_or_after_forecast_time(ctx, target_day):
    day = pd.Timestamp(target_day)
    hours = pd.date_range(day, periods=24, freq="h")
    obs = ctx["observed_weather"]
    mutated = obs.copy()
    after = mutated.index >= day
    mutated.loc[after, "temp"] = 1.0
    mutated.loc[after, "hum"] = 0.0
    mutated.loc[after, "windspeed"] = 1.0
    mutated.loc[after, "weathersit"] = 4

    w0 = fp.build_persistence_weather(hours, obs)
    w1 = fp.build_persistence_weather(hours, mutated)
    assert w0.equals(w1), "Persistence weather used weather from the target day"

    # Also the precomputed whole-timeline table used by the pipeline
    full0 = fp.build_persistence_weather(ctx["df"].index, obs).reindex(hours)
    full1 = fp.build_persistence_weather(ctx["df"].index, mutated).reindex(hours)
    assert full0.equals(full1), "Whole-timeline persistence table leaked target-day weather"

    cal, rentals = ctx["daily_cal"], ctx["rentals"]
    a = fp.forecast_lightgbm(day, ctx["lgb_persist"], rentals, cal, fp.ALLOWED_LAGS, full0).to_numpy()
    b = fp.forecast_lightgbm(day, ctx["lgb_persist"], rentals, cal, fp.ALLOWED_LAGS, full1).to_numpy()
    assert np.allclose(a, b)
    a = fp.forecast_autoreg(day, ctx["ar_persist"], rentals, cal, full0).to_numpy()
    b = fp.forecast_autoreg(day, ctx["ar_persist"], rentals, cal, full1).to_numpy()
    assert np.allclose(a, b)


@pytest.mark.parametrize("target_day", ["2012-12-04", "2012-12-25"])
def test_headline_forecast_uses_only_previous_day_weather(ctx, target_day):
    """The weather input for a day must equal the last weather observed before midnight of that day."""
    day = pd.Timestamp(target_day)
    hours = pd.date_range(day, periods=24, freq="h")
    w = fp.build_persistence_weather(hours, ctx["observed_weather"])
    last_obs = ctx["observed_weather"][ctx["observed_weather"].index < day].dropna().iloc[-1]
    assert (w["fc_temp"] == last_obs["temp"]).all()
    assert (w["fc_weathersit"] == last_obs["weathersit"]).all()
    assert (w.nunique() == 1).all(), "Persistence weather must be constant across the day"


@pytest.mark.parametrize("target_day", ["2012-12-04", "2012-12-25"])
def test_simulated_variant_depends_on_true_target_day_weather_so_it_is_offline_only(ctx, target_day):
    """Documents WHY the simulated forecast cannot be a headline result."""
    day = pd.Timestamp(target_day)
    hours = pd.date_range(day, periods=24, freq="h")
    obs = ctx["observed_weather"]
    changed = obs.copy()
    changed.loc[(changed.index >= day) & (changed.index < day + pd.Timedelta(days=1)), "temp"] = 1.0

    s0 = fp.build_simulated_forecast_weather(obs).reindex(hours)
    s1 = fp.build_simulated_forecast_weather(changed).reindex(hours)
    assert not np.allclose(s0["fc_temp"], s1["fc_temp"]), (
        "The simulated variant is expected to react to target-day true weather"
    )
    assert not fp.WEATHER_VARIANTS["simulated"]["forecast_time_only"]
    assert fp.WEATHER_VARIANTS[fp.HEADLINE_VARIANT]["forecast_time_only"]

    # and it never equals the exact true weather
    true_temp = obs.reindex(hours)["temp"].ffill().bfill().to_numpy()
    assert not np.allclose(s0["fc_temp"].to_numpy(), true_temp)


def test_simulated_noise_is_reproducible_with_the_seed(ctx):
    a = fp.build_simulated_forecast_weather(ctx["observed_weather"], seed=fp.SEED)
    b = fp.build_simulated_forecast_weather(ctx["observed_weather"], seed=fp.SEED)
    assert a.equals(b)


def test_no_forbidden_columns_in_model_inputs(ctx):
    day = ctx["test_start"]
    hours = pd.date_range(day, periods=24, freq="h")
    hist = ctx["rentals"][ctx["rentals"].index < day]
    X = fp.make_lgb_features(hours, hist, ctx["daily_cal"], fp.ALLOWED_LAGS, ctx["weather"]["persistence"])
    forbidden = {"cnt", "casual", "registered", "instant", "dteday", "temp", "atemp", "hum", "windspeed", "weathersit"}
    assert forbidden.isdisjoint(X.columns)
    assert all(lag >= 24 for lag in fp.ALLOWED_LAGS)
