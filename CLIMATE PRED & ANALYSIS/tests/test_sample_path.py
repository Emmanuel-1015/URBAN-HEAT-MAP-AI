import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from uhp.analysis import correlation_table, monthly_profile, strongest_temperature_link
from uhp.bundle import load_bundle, save_bundle
from uhp.charts import (
    correlation_figure,
    forecast_figure,
    holdout_figure,
    humidity_scatter_figure,
    importance_figure,
    monthly_figure,
    temperature_series_figure,
)
from uhp.grid import build_grid
from uhp.hotspots import cell_summary
from uhp.interventions import recommendations_for_hot_cells
from uhp.mapping import heat_surface
from uhp.model import ForecastError, run_temperature_forecast
from uhp.sample import build_sample_bundle
from uhp.urban_form import _count_points


def test_sample_path_covers_every_view():
    bundle = build_sample_bundle()
    assert len(bundle.weather) == 365
    assert len(bundle.grid) == 16
    assert bundle.grid["heat_offset"].between(-4, 4).all()

    correlation = correlation_table(bundle.weather)
    name, value = strongest_temperature_link(correlation)
    assert name in correlation.columns
    assert correlation.loc["temperature_mean", "humidity"] < 0
    assert value != 0
    profile = monthly_profile(bundle.weather)
    assert profile.notna().sum() == 12
    assert temperature_series_figure(bundle.weather).data
    assert correlation_figure(correlation).data
    assert humidity_scatter_figure(bundle.weather).data
    assert monthly_figure(profile).data

    forecast = run_temperature_forecast(bundle.weather, None)
    assert forecast["exog_source"] == "seasonal-average"
    assert len(forecast["forecast"]) == 7
    assert set(forecast["metrics"]) == {"mae", "rmse", "r2"}
    assert forecast["holdout"]["date"].min() > bundle.weather["date"].min()
    assert holdout_figure(forecast["holdout"]).data
    assert importance_figure(forecast["importance"]).data
    assert forecast_figure(forecast["forecast"]).data

    summary, info = cell_summary(bundle.weather, bundle.grid)
    assert info["n_days"] > 0
    assert summary["is_hot"].any(), summary[["cell_id", "heat_offset", "robust_z"]].to_string()
    hot_cells = recommendations_for_hot_cells(summary)
    assert hot_cells
    assert all(len(item["recommendations"]) <= 3 for item in hot_cells)

    surface = heat_surface(bundle.grid, float(bundle.weather["temperature_mean"].iloc[-1]))
    assert len(surface.points) == 16
    assert surface.hottest >= surface.coolest
    assert surface.image_uri.startswith("data:image/png;base64,")
    assert surface.bounds[0] < surface.bounds[2]
    assert surface.bounds[1] < surface.bounds[3]


def test_bundle_roundtrip(tmp_path):
    bundle = build_sample_bundle()
    save_bundle(bundle, tmp_path)
    loaded = load_bundle(tmp_path)
    assert len(loaded.weather) == len(bundle.weather)
    assert len(loaded.grid) == 16
    assert loaded.meta["source"] == "sample"
    assert loaded.grid["heat_offset"].notna().all()


def test_building_points_land_in_the_matching_cell():
    grid = build_grid(40.42, -3.70, 2, 2)
    cell = grid.loc[grid["cell_id"] == "r0c0"].iloc[0]
    points = gpd.GeoDataFrame(
        geometry=[Point(float(cell.longitude), float(cell.latitude))],
        crs="EPSG:4326",
    )
    counts = _count_points(grid, points)
    position = grid["cell_id"].tolist().index("r0c0")
    assert counts[position] == 1
    assert counts.sum() == 1


def test_short_history_is_rejected():
    weather = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=10),
            "temperature_mean": range(10),
            "humidity": 50,
            "precipitation": 0,
            "wind_speed": 10,
            "radiation": 10,
        }
    )
    with pytest.raises(ForecastError):
        run_temperature_forecast(weather)
