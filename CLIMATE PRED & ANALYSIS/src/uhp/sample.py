"""Bundled offline example, built with the same offset used for live cities."""

import geopandas as gpd
import numpy as np
import pandas as pd

from uhp.bundle import Bundle, load_bundle, save_bundle
from uhp.config import SAMPLE_DIR, SAMPLE_GRID_N, SAMPLE_LAT, SAMPLE_LON, SAMPLE_RADIUS_KM
from uhp.features import apply_heat_offset
from uhp.grid import build_grid


def synthetic_weather(start: str = "2023-01-01", end: str = "2023-12-31", seed: int = 42) -> pd.DataFrame:
    """One year of daily weather with a seasonal cycle and a July heat wave."""
    dates = pd.date_range(start, end, freq="D")
    count = len(dates)
    generator = np.random.default_rng(seed)
    day = dates.day_of_year.to_numpy()
    season = np.cos(2.0 * np.pi * (day - 200) / 365.25)
    shock = generator.normal(0.0, 1.25, count)
    noise = np.zeros(count)
    for index in range(1, count):
        noise[index] = 0.62 * noise[index - 1] + shock[index]
    heat_wave = (day >= 196) & (day <= 202)
    # Doha: mild winters near 18°C, summer means near 36°C, with a short July heat wave.
    temperature = np.clip(27.0 + 9.0 * season + noise + np.where(heat_wave, 3.5, 0.0), 12.0, 46.0)
    humidity = np.clip(68.0 - 0.55 * (temperature - 27.0) + generator.normal(0.0, 4.0, count), 30.0, 95.0)
    wet_chance = np.clip(0.06 - 0.04 * season, 0.01, 0.12)
    wet = generator.random(count) < wet_chance
    precipitation = np.where(wet, np.clip(generator.gamma(1.05, 1.4, count), 0.1, 25.0), 0.0)
    wind = np.clip(16.0 + generator.normal(0.0, 5.0, count) - season, 3.0, 50.0)
    radiation = np.clip(20.0 + 7.0 * season + generator.normal(0.0, 1.2, count) + np.where(heat_wave, 1.5, 0.0), 8.0, 32.0)
    temperature_max = np.clip(temperature + generator.uniform(4.0, 8.0, count), temperature, 49.0)
    temperature_min = np.clip(temperature - generator.uniform(4.0, 7.0, count), 8.0, temperature)
    return pd.DataFrame(
        {
            "date": dates,
            "temperature_mean": temperature,
            "temperature_max": temperature_max,
            "temperature_min": temperature_min,
            "humidity": humidity,
            "precipitation": precipitation,
            "wind_speed": wind,
            "radiation": radiation,
        }
    )


def assign_sample_cover(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Built-up core, greener edges, and one water cell. Offline stand-in for OpenStreetMap."""
    out = grid.copy()
    distance = out["dist_norm"].to_numpy(dtype=float)
    green = np.clip(0.04 + 0.62 * distance, 0.03, 0.72)
    buildings = np.clip(0.97 - 0.78 * distance, 0.08, 1.0)
    water = np.zeros(len(out), dtype=float)
    nearest = np.argsort(distance)[:4]
    green[nearest] = np.array([0.03, 0.05, 0.06, 0.08])
    buildings[nearest] = np.array([0.98, 0.95, 0.90, 0.84])
    water[nearest] = 0.0
    order = np.argsort(distance)
    park = int(order[-2])
    if park not in set(nearest.tolist()):
        green[park] = 0.58
        buildings[park] = 0.22
        water[park] = 0.04
    # Eastern edge stands in for the Gulf, which lies east of the city.
    eastern = int(np.argmax(out["longitude"].to_numpy(dtype=float)))
    if eastern not in set(nearest.tolist()):
        green[eastern] = 0.20
        buildings[eastern] = 0.28
        water[eastern] = 0.40
    out["green_fraction"] = green
    out["building_density"] = buildings
    out["water_fraction"] = water
    out["building_count"] = np.rint(buildings * 400).astype(int)
    # Doha is near sea level and rises slightly inland, to the west.
    meters_per_degree = 111_320.0 * np.cos(np.radians(SAMPLE_LAT))
    out["elevation_m"] = 10.0 + (SAMPLE_LON - out["longitude"].to_numpy(dtype=float)) * meters_per_degree * 0.0015
    out["elev_delta_m"] = out["elevation_m"] - 10.0
    return out


def build_sample_bundle() -> Bundle:
    """In-memory example. The map sits on central Doha, labeled as a sample."""
    grid = apply_heat_offset(assign_sample_cover(build_grid(SAMPLE_LAT, SAMPLE_LON, SAMPLE_RADIUS_KM, SAMPLE_GRID_N)))
    meta = {
        "name": "Bundled example",
        "label": "Bundled example",
        "detail": "Offline sample over central Doha. This is not a live city selection.",
        "latitude": SAMPLE_LAT,
        "longitude": SAMPLE_LON,
        "country": "",
        "admin1": "",
        "start": "2023-01-01",
        "end": "2023-12-31",
        "grid_n": SAMPLE_GRID_N,
        "radius_km": SAMPLE_RADIUS_KM,
        "source": "sample",
        "urban_source": "sample",
        "elevation_source": "sample",
    }
    return Bundle(weather=synthetic_weather(), grid=grid, meta=meta)


def write_bundled_sample(directory=None) -> Bundle:
    bundle = build_sample_bundle()
    save_bundle(bundle, directory or SAMPLE_DIR)
    return bundle


def load_sample() -> Bundle:
    folder = SAMPLE_DIR
    if not (folder / "meta.json").exists():
        return write_bundled_sample(folder)
    return load_bundle(folder)


if __name__ == "__main__":
    write_bundled_sample()
    print(f"Wrote sample to {SAMPLE_DIR}")
