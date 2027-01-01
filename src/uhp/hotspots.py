"""Flag grid cells that run hotter than the rest of the city."""

import numpy as np
import pandas as pd

from uhp.config import HOT_Z_THRESHOLD


def robust_zscores(values) -> np.ndarray:
    """Z-scores from the median and the median absolute deviation."""
    observed = np.asarray(values, dtype=float)
    if observed.size == 0:
        return observed
    center = float(np.median(observed))
    mad = float(np.median(np.abs(observed - center)))
    if not np.isfinite(mad) or mad < 1e-9:
        return np.zeros_like(observed)
    return (observed - center) / (1.4826 * mad)


def flag_hot_cells(temperatures, threshold: float = HOT_Z_THRESHOLD):
    """Return a boolean mask and the robust z-score for each temperature."""
    scores = robust_zscores(temperatures)
    return scores > threshold, scores


def cell_summary(weather: pd.DataFrame, grid) -> tuple[pd.DataFrame, dict]:
    """Score every cell by its mean estimated temperature.

    Estimated temperature is the city mean plus the cell's urban-form offset.
    """
    city = pd.to_numeric(weather["temperature_mean"], errors="coerce").dropna()
    period_mean = float(city.mean())
    threshold = float(city.quantile(0.95))
    hot_days = city >= threshold
    heat_day_mean = float(city[hot_days].mean()) if hot_days.any() else period_mean
    frame = pd.DataFrame(
        {
            "cell_id": grid["cell_id"].to_numpy(),
            "latitude": grid["latitude"].to_numpy(),
            "longitude": grid["longitude"].to_numpy(),
            "green_fraction": grid["green_fraction"].to_numpy(),
            "building_density": grid["building_density"].to_numpy(),
            "water_fraction": grid["water_fraction"].to_numpy(),
            "dist_norm": grid["dist_norm"].to_numpy(),
            "heat_offset": grid["heat_offset"].to_numpy(),
        }
    )
    frame["mean_temperature"] = period_mean + frame["heat_offset"]
    frame["heat_day_temperature"] = heat_day_mean + frame["heat_offset"]
    frame["robust_z"] = robust_zscores(frame["mean_temperature"].to_numpy())
    frame["is_hot"] = frame["robust_z"] > HOT_Z_THRESHOLD
    info = {
        "threshold": threshold,
        "n_days": int(hot_days.sum()),
        "heat_day_mean": heat_day_mean,
        "period_mean": period_mean,
    }
    ordered = frame.sort_values(["is_hot", "robust_z"], ascending=[False, False])
    return ordered.reset_index(drop=True), info
