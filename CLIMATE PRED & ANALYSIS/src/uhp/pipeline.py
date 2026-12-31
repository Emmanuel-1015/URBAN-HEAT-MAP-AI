"""Fetch a city, cache it, and attach the neighborhood heat offset."""

import pandas as pd

from uhp.bundle import Bundle, load_bundle, save_bundle
from uhp.config import CACHE_DIR
from uhp.features import apply_heat_offset
from uhp.grid import build_grid
from uhp.urban_form import attach_urban_form
from uhp.weather import WeatherFetchError, assign_elevations, fetch_city_weather


def cache_directory(latitude: float, longitude: float, start, end, grid_n: int, radius_km: float):
    start_s = pd.Timestamp(start).date().isoformat()
    end_s = pd.Timestamp(end).date().isoformat()
    name = f"{latitude:.3f}_{longitude:.3f}_{start_s}_{end_s}_n{int(grid_n)}_r{float(radius_km):.1f}"
    return CACHE_DIR / name


def load_city(
    *,
    name: str,
    label: str,
    latitude: float,
    longitude: float,
    start,
    end,
    grid_n: int,
    radius_km: float,
    country: str = "",
    admin1: str = "",
    use_cache: bool = True,
) -> Bundle:
    """Load a cached city or fetch weather, elevation, and urban form."""
    if not -90 <= float(latitude) <= 90 or not -180 <= float(longitude) <= 180:
        raise ValueError("Latitude must be between -90 and 90, and longitude between -180 and 180.")
    folder = cache_directory(latitude, longitude, start, end, grid_n, radius_km)
    if use_cache and (folder / "meta.json").exists():
        try:
            return load_bundle(folder)
        except (OSError, ValueError):
            pass
    weather = fetch_city_weather(latitude, longitude, start, end)
    grid = build_grid(float(latitude), float(longitude), float(radius_km), int(grid_n))
    grid, elevation_source = assign_elevations(grid, float(latitude), float(longitude))
    grid, urban_source = attach_urban_form(grid)
    grid = apply_heat_offset(grid)
    meta = {
        "name": name,
        "label": label,
        "detail": "",
        "latitude": float(latitude),
        "longitude": float(longitude),
        "country": country,
        "admin1": admin1,
        "start": pd.Timestamp(start).date().isoformat(),
        "end": pd.Timestamp(end).date().isoformat(),
        "grid_n": int(grid_n),
        "radius_km": float(radius_km),
        "source": "open-meteo",
        "urban_source": urban_source,
        "elevation_source": elevation_source,
    }
    bundle = Bundle(weather=weather, grid=grid, meta=meta)
    try:
        save_bundle(bundle, folder)
    except OSError as exc:
        raise WeatherFetchError("Weather loaded, but the local cache could not be written.") from exc
    return bundle
