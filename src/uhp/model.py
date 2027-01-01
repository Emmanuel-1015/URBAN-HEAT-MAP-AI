"""Next-day temperature model and a 7-day recursive forecast."""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from uhp.config import FORECAST_DAYS, HOLDOUT_FRACTION, MIN_SUPERVISED_ROWS

FEATURE_COLUMNS = [
    "temp_lag_1",
    "temp_lag_2",
    "temp_lag_3",
    "temp_lag_7",
    "humidity_lag_1",
    "precip_lag_1",
    "wind_lag_1",
    "radiation_lag_1",
    "doy_sin",
    "doy_cos",
]
FEATURE_LABELS = {
    "temp_lag_1": "Temperature yesterday",
    "temp_lag_2": "Temperature 2 days ago",
    "temp_lag_3": "Temperature 3 days ago",
    "temp_lag_7": "Temperature 7 days ago",
    "humidity_lag_1": "Humidity yesterday",
    "precip_lag_1": "Rain yesterday",
    "wind_lag_1": "Wind yesterday",
    "radiation_lag_1": "Radiation yesterday",
    "doy_sin": "Season (sine)",
    "doy_cos": "Season (cosine)",
}


class ForecastError(ValueError):
    """The history is too short or incomplete to train."""


def run_temperature_forecast(weather: pd.DataFrame, future_exog: pd.DataFrame | None = None) -> dict:
    """Fit XGBoost, score a chronological holdout, and forecast 7 days.

    Holdout metrics use a model trained on the earlier days only. The 7-day
    forecast is fit again on the full history. Persistence uses yesterday's
    temperature as the prediction for the next day.
    """
    history = _prepare_weather(weather)
    supervised = _supervised_frame(history)
    if len(supervised) < MIN_SUPERVISED_ROWS:
        raise ForecastError(
            f"Need at least {MIN_SUPERVISED_ROWS} usable days to train. Load a longer history."
        )
    train, test = train_test_split(supervised, test_size=HOLDOUT_FRACTION, shuffle=False)
    evaluator = _fit(train)
    predicted = evaluator.predict(test.loc[:, FEATURE_COLUMNS])
    baseline = test["temp_lag_1"].to_numpy(dtype=float)
    actual = test["target"].to_numpy(dtype=float)
    full_model = _fit(supervised)
    future, exog_source = _recursive_forecast(history, full_model, future_exog)
    importance = [
        {"feature": FEATURE_LABELS[name], "importance": float(value)}
        for name, value in zip(FEATURE_COLUMNS, evaluator.feature_importances_)
    ]
    importance.sort(key=lambda item: item["importance"], reverse=True)
    return {
        "metrics": _score(actual, predicted),
        "baseline_metrics": _score(actual, baseline),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "importance": importance,
        "holdout": pd.DataFrame(
            {
                "date": test["date"].to_numpy(),
                "actual": actual,
                "predicted": predicted,
                "baseline": baseline,
            }
        ),
        "forecast": future,
        "exog_source": exog_source,
    }


def _prepare_weather(weather: pd.DataFrame) -> pd.DataFrame:
    required = ["date", "temperature_mean", "humidity", "precipitation", "wind_speed", "radiation"]
    missing = [column for column in required if column not in weather.columns]
    if missing:
        raise ForecastError("Weather is missing " + ", ".join(missing) + ".")
    frame = weather.loc[:, required].copy()
    frame["date"] = _normalize_dates(frame["date"])
    for column in required[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna().drop_duplicates("date", keep="last").sort_values("date")
    return frame.reset_index(drop=True)


def _normalize_dates(values) -> pd.Series:
    dates = pd.to_datetime(values)
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_convert("UTC").dt.tz_localize(None)
    return dates.dt.normalize()


def _supervised_frame(history: pd.DataFrame) -> pd.DataFrame:
    """One row per day, with predictors known from earlier days only."""
    frame = pd.DataFrame(
        {
            "date": history["date"],
            "target": history["temperature_mean"],
            "temp_lag_1": history["temperature_mean"].shift(1),
            "temp_lag_2": history["temperature_mean"].shift(2),
            "temp_lag_3": history["temperature_mean"].shift(3),
            "temp_lag_7": history["temperature_mean"].shift(7),
            "humidity_lag_1": history["humidity"].shift(1),
            "precip_lag_1": history["precipitation"].shift(1),
            "wind_lag_1": history["wind_speed"].shift(1),
            "radiation_lag_1": history["radiation"].shift(1),
        }
    )
    day = frame["date"].dt.day_of_year.astype(float)
    frame["doy_sin"] = np.sin(2.0 * np.pi * day / 365.25)
    frame["doy_cos"] = np.cos(2.0 * np.pi * day / 365.25)
    return frame.dropna().reset_index(drop=True)


def _fit(frame: pd.DataFrame) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )
    model.fit(frame.loc[:, FEATURE_COLUMNS], frame["target"])
    return model


def _score(actual, predicted) -> dict:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def _recursive_forecast(history: pd.DataFrame, model: XGBRegressor, future_exog: pd.DataFrame | None):
    last_day = pd.Timestamp(history["date"].iloc[-1])
    future_dates = pd.date_range(last_day + pd.Timedelta(days=1), periods=FORECAST_DAYS, freq="D")
    conditions, source = _condition_table(history, future_dates, future_exog)
    temps = list(history["temperature_mean"].astype(float))
    humidity = list(history["humidity"].astype(float))
    rain = list(history["precipitation"].astype(float))
    wind = list(history["wind_speed"].astype(float))
    radiation = list(history["radiation"].astype(float))
    rows = []
    for target_date, condition in zip(future_dates, conditions.itertuples(index=False)):
        prediction = _predict_one(model, temps, humidity, rain, wind, radiation, pd.Timestamp(target_date))
        temps.append(prediction)
        humidity.append(float(condition.humidity))
        rain.append(float(condition.precipitation))
        wind.append(float(condition.wind_speed))
        radiation.append(float(condition.radiation))
        rows.append(
            {
                "date": pd.Timestamp(target_date),
                "temperature": prediction,
                "humidity": float(condition.humidity),
                "precipitation": float(condition.precipitation),
                "wind_speed": float(condition.wind_speed),
                "radiation": float(condition.radiation),
            }
        )
    return pd.DataFrame(rows), source


def _predict_one(model, temps, humidity, rain, wind, radiation, target_date: pd.Timestamp) -> float:
    day = float(target_date.day_of_year)
    row = pd.DataFrame(
        [
            {
                "temp_lag_1": temps[-1],
                "temp_lag_2": temps[-2],
                "temp_lag_3": temps[-3],
                "temp_lag_7": temps[-7],
                "humidity_lag_1": humidity[-1],
                "precip_lag_1": rain[-1],
                "wind_lag_1": wind[-1],
                "radiation_lag_1": radiation[-1],
                "doy_sin": math.sin(2.0 * math.pi * day / 365.25),
                "doy_cos": math.cos(2.0 * math.pi * day / 365.25),
            }
        ]
    )
    return float(model.predict(row.loc[:, FEATURE_COLUMNS])[0])


def _condition_table(history, future_dates, future_exog: pd.DataFrame | None):
    seasonal = _seasonal_lookup(history)
    api = None
    if future_exog is not None and len(future_exog):
        api = future_exog.copy()
        api["date"] = _normalize_dates(api["date"])
        api = api.drop_duplicates("date", keep="last").set_index("date")
    rows = []
    used_api = 0
    for day in future_dates:
        stamp = pd.Timestamp(day).normalize()
        if api is not None and stamp in api.index:
            record = api.loc[stamp]
            if isinstance(record, pd.DataFrame):
                record = record.iloc[0]
            rows.append(
                {
                    "humidity": float(record["humidity"]),
                    "precipitation": float(record["precipitation"]),
                    "wind_speed": float(record["wind_speed"]),
                    "radiation": float(record["radiation"]),
                }
            )
            used_api += 1
            continue
        typical = _lookup_doy(seasonal, int(stamp.day_of_year))
        rows.append(
            {
                "humidity": float(typical["humidity"]),
                "precipitation": float(typical["precipitation"]),
                "wind_speed": float(typical["wind_speed"]),
                "radiation": float(typical["radiation"]),
            }
        )
    source = "open-meteo-forecast" if used_api >= 4 else "seasonal-average"
    return pd.DataFrame(rows), source


def _seasonal_lookup(history: pd.DataFrame) -> pd.DataFrame:
    frame = history.copy()
    frame["doy"] = frame["date"].dt.day_of_year
    return frame.groupby("doy")[["humidity", "precipitation", "wind_speed", "radiation"]].mean()


def _lookup_doy(table: pd.DataFrame, day_of_year: int) -> pd.Series:
    if day_of_year in table.index:
        row = table.loc[day_of_year]
        if isinstance(row, pd.DataFrame):
            return row.iloc[0]
        return row
    index = np.asarray(table.index, dtype=int)
    nearest = int(index[np.argmin(np.abs(index - day_of_year))])
    return table.loc[nearest]
