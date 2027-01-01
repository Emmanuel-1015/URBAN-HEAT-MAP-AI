"""Relationships between temperature and the other weather variables."""

import pandas as pd

LABELS = {
    "temperature_mean": "Temperature",
    "humidity": "Humidity",
    "precipitation": "Rain",
    "wind_speed": "Wind",
    "radiation": "Radiation",
}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WEATHER_COLUMNS = list(LABELS)


def correlation_table(weather: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of the daily weather columns."""
    frame = weather.loc[:, WEATHER_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return frame.corr()


def strongest_temperature_link(correlation: pd.DataFrame) -> tuple[str, float]:
    """Column with the largest absolute correlation to mean temperature."""
    series = correlation["temperature_mean"].drop(labels=["temperature_mean"])
    name = series.abs().idxmax()
    return str(name), float(series.loc[name])


def monthly_profile(weather: pd.DataFrame) -> pd.Series:
    """Mean temperature by calendar month. Missing months stay empty."""
    frame = weather.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["month"] = frame["date"].dt.month
    grouped = frame.groupby("month")["temperature_mean"].mean()
    return grouped.reindex(range(1, 13))
