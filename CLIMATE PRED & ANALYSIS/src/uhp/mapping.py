"""PyDeck records for the neighborhood temperature grid."""

import math

import numpy as np


def zoom_for_radius(radius_km: float) -> float:
    """Map zoom that keeps the requested radius on screen."""
    zoom = 12.3 - math.log2(max(float(radius_km), 1.0) / 5.0)
    return float(min(13.5, max(9.0, zoom)))


def polygon_records(grid, city_temperature: float) -> tuple[list[dict], float, float]:
    """Polygons colored by city temperature plus each cell's offset."""
    offsets = grid["heat_offset"].to_numpy(dtype=float)
    temperatures = float(city_temperature) + offsets
    coolest = float(np.min(temperatures))
    hottest = float(np.max(temperatures))
    records = []
    for geometry, cell_id, temperature, green, buildings, offset in zip(
        grid.geometry,
        grid["cell_id"],
        temperatures,
        grid["green_fraction"].to_numpy(dtype=float),
        grid["building_density"].to_numpy(dtype=float),
        offsets,
    ):
        ring = [[float(lon), float(lat)] for lon, lat in _exterior(geometry)]
        records.append(
            {
                "polygon": ring,
                "cell_id": str(cell_id),
                "temperature_value": float(temperature),
                "temperature": f"{temperature:.1f} °C",
                "green_pct": f"{green:.0%}",
                "building_pct": f"{buildings:.0%}",
                "offset": f"{offset:+.1f} °C",
                "fill_color": _temperature_color(float(temperature), coolest, hottest),
            }
        )
    return records, coolest, hottest


def _exterior(geometry):
    if geometry.geom_type == "Polygon":
        return list(geometry.exterior.coords)
    if geometry.geom_type == "MultiPolygon":
        largest = max(geometry.geoms, key=lambda part: part.area)
        return list(largest.exterior.coords)
    raise TypeError(f"Unsupported geometry {geometry.geom_type}")


def _temperature_color(temperature: float, coolest: float, hottest: float) -> list[int]:
    span = hottest - coolest
    blend = 0.5 if span < 1e-6 else (temperature - coolest) / span
    blend = float(np.clip(blend, 0.0, 1.0))
    if blend < 0.5:
        weight = blend / 0.5
        red = 33 + (253 - 33) * weight
        green = 102 + (174 - 102) * weight
        blue = 172 + (97 - 172) * weight
    else:
        weight = (blend - 0.5) / 0.5
        red = 253 + (178 - 253) * weight
        green = 174 + (24 - 174) * weight
        blue = 97 + (43 - 97) * weight
    return [int(red), int(green), int(blue), 190]
