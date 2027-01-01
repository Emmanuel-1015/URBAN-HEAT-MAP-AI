import numpy as np
import pandas as pd

from uhp.hotspots import cell_summary, flag_hot_cells


def test_flag_marks_only_the_outlier():
    flags, scores = flag_hot_cells([20.0, 20.1, 19.9, 26.0])
    assert flags.tolist() == [False, False, False, True]
    assert scores[-1] > 1.5


def test_equal_cells_are_not_flagged():
    flags, scores = flag_hot_cells([5.0, 5.0, 5.0, 5.0])
    assert not flags.any()
    assert np.all(scores == 0)


def test_summary_flags_the_hot_cell_on_a_tiny_grid():
    weather = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=3),
            "temperature_mean": [20.0, 20.0, 20.0],
        }
    )
    grid = pd.DataFrame(
        {
            "cell_id": ["a", "b", "c", "d"],
            "latitude": [0.0, 0.0, 0.0, 0.0],
            "longitude": [0.0, 0.0, 0.0, 0.0],
            "green_fraction": [0.5, 0.5, 0.5, 0.1],
            "building_density": [0.2, 0.2, 0.2, 0.9],
            "water_fraction": [0.0, 0.0, 0.0, 0.0],
            "dist_norm": [1.0, 0.8, 0.7, 0.1],
            "heat_offset": [0.0, 0.1, -0.1, 6.0],
        }
    )
    summary, info = cell_summary(weather, grid)
    hot_ids = summary.loc[summary["is_hot"], "cell_id"].tolist()
    assert hot_ids == ["d"]
    assert info["n_days"] >= 1
