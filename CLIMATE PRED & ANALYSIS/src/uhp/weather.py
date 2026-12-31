"""Open-Meteo archive, elevation, and short-range forecast drivers."""

import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from uhp.config import CACHE_DIR, HTTP_HEADERS

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DAILY_RENAME = {
    "temperature_2m_mean": "temperature_mean",
    "temperature_2m_max": "temperature_max",
    "temperature_2m_min": "temperature_min",
    "relative_humidity_2m_mean": "humidity",
    "precipitation_sum": "precipitation",
    "wind_speed_10m_max": "wind_speed",
    "shortwave_radiation_sum": "radiation",
}


class WeatherFetchError(RuntimeError):
    """Historical weather could not be loaded."""


def fetch_city_weather(latitude: float, longitude: float, start, end) -> pd.DataFrame:
    """Daily weather at one point. Mean temperature falls back to min/max."""
    start_s = pd.Timestamp(start).date().isoformat()
    end_s = pd.Timestamp(end).date().isoformat()
    try:
        frame = _fetch_daily(latitude, longitude, start_s, end_s, include_mean=True)
    except WeatherFetchError as exc:
        if "temperature_2m_mean" not in str(exc):
            raise
        frame = _fetch_daily(latitude, longitude, start_s, end_s, include_mean=False)
    if "temperature_mean" not in frame or frame["temperature_mean"].isna().all():
        frame["temperature_mean"] = (frame["temperature_max"] + frame["temperature_min"]) / 2.0
    frame = frame.dropna(subset=["temperature_mean"]).sort_values("date")
    frame = frame.drop_duplicates("date", keep="last").reset_index(drop=True)
    if frame.empty:
        raise WeatherFetchError("The archive returned no temperatures for these dates.")
    return frame


def fetch_elevations(latitudes, longitudes) -> list[float | None]:
    """Elevation in metres for each latitude/longitude pair."""
    params = {
        "latitude": ",".join(f"{float(value):.5f}" for value in latitudes),
        "longitude": ",".join(f"{float(value):.5f}" for value in longitudes),
    }
    try:
        response = requests.get(ELEVATION_URL, params=params, headers=HTTP_HEADERS, timeout=30)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise WeatherFetchError("Elevation data did not load.") from exc
    values = payload.get("elevation")
    if not isinstance(values, list) or len(values) != len(list(latitudes)):
        raise WeatherFetchError("Elevation response did not match the requested points.")
    cleaned = []
    for value in values:
        if value is None:
            cleaned.append(None)
        else:
            cleaned.append(float(value))
    return cleaned


def assign_elevations(grid, center_lat: float, center_lon: float):
    """Add elevation and the difference from the city center.

    Returns the grid and a source label: open-meteo or unavailable.
    """
    out = grid.copy()
    latitudes = [center_lat, *out["latitude"].tolist()]
    longitudes = [center_lon, *out["longitude"].tolist()]
    try:
        values = fetch_elevations(latitudes, longitudes)
    except WeatherFetchError:
        out["elevation_m"] = 0.0
        out["elev_delta_m"] = 0.0
        return out, "unavailable"
    center = values[0]
    cells = values[1:]
    if center is None:
        finite = [value for value in cells if value is not None]
        center = float(sum(finite) / len(finite)) if finite else 0.0
    elevation = [center if value is None else value for value in cells]
    out["elevation_m"] = elevation
    out["elev_delta_m"] = [value - float(center) for value in elevation]
    return out, "open-meteo"


def fetch_forecast_exog(latitude: float, longitude: float) -> pd.DataFrame:
    """Humidity, rain, wind, and radiation for the next 7 days."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": ",".join(
            [
                "relative_humidity_2m_mean",
                "precipitation_sum",
                "wind_speed_10m_max",
                "shortwave_radiation_sum",
            ]
        ),
        "forecast_days": 7,
        "timezone": "UTC",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }
    try:
        response = requests.get(FORECAST_URL, params=params, headers=HTTP_HEADERS, timeout=30)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise WeatherFetchError("The weather forecast did not load.") from exc
    return _frame_from_daily(payload.get("daily") or {}, require_temperature=False)


def get_forecast_exog(latitude: float, longitude: float) -> pd.DataFrame | None:
    """Forecast drivers, reused for 6 hours. Returns None when the network fails."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"forecast_{latitude:.3f}_{longitude:.3f}.parquet"
    stamp_path = path.with_suffix(".json")
    if path.exists() and stamp_path.exists():
        try:
            stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
            fetched = datetime.fromisoformat(stamp["fetched_at"])
            if datetime.now(timezone.utc) - fetched < timedelta(hours=6):
                frame = pd.read_parquet(path)
                frame["date"] = pd.to_datetime(frame["date"])
                return frame
        except (OSError, ValueError, KeyError):
            pass
    try:
        frame = fetch_forecast_exog(latitude, longitude)
    except WeatherFetchError:
        return None
    frame.to_parquet(path, index=False)
    stamp_path.write_text(
        json.dumps({"fetched_at": datetime.now(timezone.utc).isoformat()}),
        encoding="utf-8",
    )
    return frame


def _fetch_daily(latitude, longitude, start: str, end: str, include_mean: bool) -> pd.DataFrame:
    keys = [
        "temperature_2m_max",
        "temperature_2m_min",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_max",
        "shortwave_radiation_sum",
    ]
    if include_mean:
        keys.insert(0, "temperature_2m_mean")
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(keys),
        "timezone": "UTC",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }
    try:
        response = requests.get(ARCHIVE_URL, params=params, headers=HTTP_HEADERS, timeout=60)
    except requests.RequestException as exc:
        raise WeatherFetchError("The weather archive did not respond.") from exc
    if response.status_code != 200:
        detail = response.text.strip().replace("\n", " ")[:300]
        raise WeatherFetchError(detail or f"Weather request failed ({response.status_code}).")
    try:
        payload = response.json()
    except ValueError as exc:
        raise WeatherFetchError("The weather archive returned an unreadable response.") from exc
    frame = _frame_from_daily(payload.get("daily") or {}, require_temperature=True)
    if frame.empty:
        raise WeatherFetchError("The archive returned no daily weather.")
    return frame


def _frame_from_daily(daily: dict, require_temperature: bool) -> pd.DataFrame:
    if "time" not in daily:
        raise WeatherFetchError("The weather response had no dates.")
    columns = {"date": pd.to_datetime(daily["time"])}
    for source, target in DAILY_RENAME.items():
        if source in daily:
            columns[target] = pd.to_numeric(daily[source], errors="coerce")
    frame = pd.DataFrame(columns)
    if require_temperature and "temperature_max" not in frame.columns:
        raise WeatherFetchError("The archive response did not include temperature.")
    return frame
