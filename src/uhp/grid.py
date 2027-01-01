"""Equal-area city grid in a local projected coordinate system."""

import math

import geopandas as gpd
import numpy as np
from shapely.geometry import Point, box


def haversine_km(latitude, longitude, latitude0: float, longitude0: float) -> np.ndarray:
    """Distance in kilometres from a fixed point to each coordinate."""
    radius = 6371.0
    lat = np.radians(np.asarray(latitude, dtype=float))
    lon = np.radians(np.asarray(longitude, dtype=float))
    lat0 = math.radians(latitude0)
    lon0 = math.radians(longitude0)
    dlat = lat - lat0
    dlon = lon - lon0
    chord = np.sin(dlat / 2.0) ** 2 + np.cos(lat) * math.cos(lat0) * np.sin(dlon / 2.0) ** 2
    return 2.0 * radius * np.arcsin(np.sqrt(np.clip(chord, 0.0, 1.0)))


def build_grid(latitude: float, longitude: float, radius_km: float, n: int) -> gpd.GeoDataFrame:
    """Square cells covering a box of the given radius around the city center."""
    if n < 1:
        raise ValueError("Grid size must be at least 1.")
    if radius_km <= 0:
        raise ValueError("Radius must be positive.")
    center = gpd.GeoSeries([Point(longitude, latitude)], crs="EPSG:4326")
    utm = center.estimate_utm_crs()
    projected = center.to_crs(utm)
    origin_x = float(projected.iloc[0].x)
    origin_y = float(projected.iloc[0].y)
    half = float(radius_km) * 1000.0
    xs = np.linspace(origin_x - half, origin_x + half, n + 1)
    ys = np.linspace(origin_y - half, origin_y + half, n + 1)
    records = []
    for row in range(n):
        for col in range(n):
            polygon = box(float(xs[col]), float(ys[row]), float(xs[col + 1]), float(ys[row + 1]))
            centroid = polygon.centroid
            records.append(
                {
                    "cell_id": f"r{row}c{col}",
                    "row": row,
                    "col": col,
                    "geometry": polygon,
                    "_cx": float(centroid.x),
                    "_cy": float(centroid.y),
                }
            )
    grid = gpd.GeoDataFrame(records, geometry="geometry", crs=utm)
    centroids = gpd.GeoSeries(
        [Point(x, y) for x, y in zip(grid["_cx"], grid["_cy"])],
        crs=utm,
    ).to_crs("EPSG:4326")
    grid = grid.to_crs("EPSG:4326")
    grid["latitude"] = centroids.y.to_numpy()
    grid["longitude"] = centroids.x.to_numpy()
    distances = haversine_km(grid["latitude"].to_numpy(), grid["longitude"].to_numpy(), latitude, longitude)
    peak = float(np.max(distances)) if len(distances) else 0.0
    grid["dist_norm"] = 0.0 if peak <= 0 else distances / peak
    grid = grid.drop(columns=["_cx", "_cy"])
    return grid.sort_values(["row", "col"]).reset_index(drop=True)
