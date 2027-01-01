"""Saved weather, grid, and metadata."""

import json
from dataclasses import dataclass

import geopandas as gpd
import pandas as pd

GRID_FLOAT_COLUMNS = [
    "latitude",
    "longitude",
    "green_fraction",
    "building_density",
    "water_fraction",
    "dist_norm",
    "elevation_m",
    "elev_delta_m",
    "heat_offset",
]


@dataclass
class Bundle:
    weather: pd.DataFrame
    grid: gpd.GeoDataFrame
    meta: dict


def save_bundle(bundle: Bundle, directory) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    weather = bundle.weather.copy()
    weather["date"] = pd.to_datetime(weather["date"])
    weather.to_parquet(directory / "weather.parquet", index=False)
    bundle.grid.to_file(directory / "grid.geojson", driver="GeoJSON")
    (directory / "meta.json").write_text(json.dumps(bundle.meta, indent=2), encoding="utf-8")


def load_bundle(directory) -> Bundle:
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    weather = pd.read_parquet(directory / "weather.parquet")
    weather["date"] = pd.to_datetime(weather["date"])
    if getattr(weather["date"].dt, "tz", None) is not None:
        weather["date"] = weather["date"].dt.tz_convert("UTC").dt.tz_localize(None)
    grid = gpd.read_file(directory / "grid.geojson")
    for column in GRID_FLOAT_COLUMNS:
        if column in grid.columns:
            grid[column] = pd.to_numeric(grid[column], errors="coerce")
    if "building_count" in grid.columns:
        grid["building_count"] = pd.to_numeric(grid["building_count"], errors="coerce").fillna(0).astype(int)
    return Bundle(weather=weather, grid=grid, meta=meta)
