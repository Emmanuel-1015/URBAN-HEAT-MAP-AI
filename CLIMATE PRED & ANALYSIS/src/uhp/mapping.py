"""Inverse-distance raster for the neighborhood temperature map."""

import base64
import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

IDW_POWER = 4.0
RASTER_SIZE = 220


def zoom_for_radius(radius_km: float) -> float:
    """Map zoom that keeps the requested radius on screen."""
    zoom = 12.3 - math.log2(max(float(radius_km), 1.0) / 5.0)
    return float(min(13.5, max(9.0, zoom)))


@dataclass
class HeatSurface:
    image_uri: str
    bounds: list[float]
    coolest: float
    hottest: float
    points: list[dict]


def interpolate_idw(x, y, values, query_x, query_y, power: float = IDW_POWER) -> np.ndarray:
    """Inverse-distance estimate. A high power keeps bright halos tight on the samples."""
    samples_x = np.asarray(x, dtype=float)
    samples_y = np.asarray(y, dtype=float)
    sample_values = np.asarray(values, dtype=float)
    qx = np.asarray(query_x, dtype=float)
    qy = np.asarray(query_y, dtype=float)
    distance = np.sqrt((qx[..., None] - samples_x) ** 2 + (qy[..., None] - samples_y) ** 2)
    exact = distance < 1.0
    weights = 1.0 / np.maximum(distance, 1.0) ** power
    estimate = np.sum(weights * sample_values, axis=-1) / np.sum(weights, axis=-1)
    if np.any(exact):
        nearest = np.argmin(np.where(exact, distance, np.inf), axis=-1)
        estimate = np.where(np.any(exact, axis=-1), sample_values[nearest], estimate)
    return estimate


def heat_surface(grid, city_temperature: float, size: int = RASTER_SIZE, power: float = IDW_POWER) -> HeatSurface:
    """Raster of city temperature plus each cell offset, clipped to the grid box."""
    offsets = grid["heat_offset"].to_numpy(dtype=float)
    temperatures = float(city_temperature) + offsets
    coolest = float(np.min(temperatures))
    hottest = float(np.max(temperatures))
    west, south, east, north = [float(value) for value in grid.total_bounds]
    latitude0 = (south + north) / 2.0
    longitude0 = (west + east) / 2.0
    sample_x, sample_y = _local_meters(grid["longitude"].to_numpy(), grid["latitude"].to_numpy(), longitude0, latitude0)
    columns = np.linspace(west, east, size)
    rows = np.linspace(north, south, size)
    grid_lon, grid_lat = np.meshgrid(columns, rows)
    query_x, query_y = _local_meters(grid_lon, grid_lat, longitude0, latitude0)
    field = interpolate_idw(sample_x, sample_y, temperatures, query_x, query_y, power=power)
    image = _jet_image(field, coolest, hottest)
    return HeatSurface(
        image_uri=_png_data_uri(image),
        bounds=[west, south, east, north],
        coolest=coolest,
        hottest=hottest,
        points=_hover_points(grid, temperatures, offsets),
    )


def _local_meters(longitude, latitude, longitude0: float, latitude0: float):
    x = (np.asarray(longitude, dtype=float) - longitude0) * 111_320.0 * math.cos(math.radians(latitude0))
    y = (np.asarray(latitude, dtype=float) - latitude0) * 111_320.0
    return x, y


def _jet_image(field: np.ndarray, coolest: float, hottest: float) -> np.ndarray:
    span = hottest - coolest
    blend = np.full(field.shape, 0.5) if span < 1e-6 else np.clip((field - coolest) / span, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * blend - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * blend - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * blend - 1.0), 0.0, 1.0)
    image = np.zeros((*field.shape, 4), dtype=np.uint8)
    image[..., 0] = np.rint(red * 255).astype(np.uint8)
    image[..., 1] = np.rint(green * 255).astype(np.uint8)
    image[..., 2] = np.rint(blue * 255).astype(np.uint8)
    image[..., 3] = 210
    return image


def _png_data_uri(image: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(image, mode="RGBA").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _hover_points(grid, temperatures: np.ndarray, offsets: np.ndarray) -> list[dict]:
    points = []
    for cell_id, lon, lat, temperature, green, buildings, offset in zip(
        grid["cell_id"],
        grid["longitude"].to_numpy(dtype=float),
        grid["latitude"].to_numpy(dtype=float),
        temperatures,
        grid["green_fraction"].to_numpy(dtype=float),
        grid["building_density"].to_numpy(dtype=float),
        offsets,
    ):
        points.append(
            {
                "position": [float(lon), float(lat)],
                "cell_id": str(cell_id),
                "temperature_value": float(temperature),
                "temperature": f"{temperature:.1f} °C",
                "green_pct": f"{green:.0%}",
                "building_pct": f"{buildings:.0%}",
                "offset": f"{offset:+.1f} °C",
            }
        )
    return points
