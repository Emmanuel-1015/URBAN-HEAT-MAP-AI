"""Neighborhood heat offset from urban form and elevation."""

import numpy as np

from uhp.config import LAPSE_C_PER_M, OFFSET_CAP


def heat_offset(green_fraction, building_density, water_fraction, dist_norm, elev_delta_m):
    """Estimate the neighborhood temperature offset in °C.

    Hotter where vegetation is scarce, buildings are dense, and the cell is
    near the center. Cooler beside water and higher than the city
    (0.65°C per 100 m). The result is capped at ±4°C.
    """
    inputs = [
        np.asarray(green_fraction, dtype=float),
        np.asarray(building_density, dtype=float),
        np.asarray(water_fraction, dtype=float),
        np.asarray(dist_norm, dtype=float),
        np.asarray(elev_delta_m, dtype=float),
    ]
    scalar = all(np.ndim(array) == 0 for array in inputs)
    green, buildings, water, dist, elev = [np.atleast_1d(array) for array in inputs]
    green = np.clip(np.nan_to_num(green, nan=0.3), 0.0, 1.0)
    buildings = np.clip(np.nan_to_num(buildings, nan=0.5), 0.0, 1.0)
    water = np.clip(np.nan_to_num(water, nan=0.0), 0.0, 1.0)
    dist = np.clip(np.nan_to_num(dist, nan=0.5), 0.0, 1.0)
    elev = np.nan_to_num(elev, nan=0.0)
    urban = 3.2 * (1.0 - green) * (0.35 + 0.65 * buildings) * (1.0 - 0.55 * dist)
    offset = urban - 1.4 * water - LAPSE_C_PER_M * elev
    capped = np.clip(offset, -OFFSET_CAP, OFFSET_CAP)
    if scalar:
        return float(capped[0])
    return capped


def apply_heat_offset(grid):
    """Add a heat_offset column aligned to the grid rows."""
    out = grid.copy()
    out["heat_offset"] = heat_offset(
        out["green_fraction"],
        out["building_density"],
        out["water_fraction"],
        out["dist_norm"],
        out["elev_delta_m"],
    )
    return out
