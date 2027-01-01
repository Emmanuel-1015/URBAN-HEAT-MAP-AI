import numpy as np

from uhp.features import heat_offset


def test_offset_stays_inside_the_cap():
    peak = heat_offset(0.0, 1.0, 0.0, 0.0, -5000)
    buried = heat_offset(0.0, 0.0, 1.0, 1.0, 8000)
    assert peak == 4.0
    assert buried == -4.0


def test_low_green_and_low_elevation_are_hotter():
    built = heat_offset(0.0, 0.8, 0.0, 0.2, 0)
    planted = heat_offset(0.7, 0.8, 0.0, 0.2, 0)
    higher = heat_offset(0.2, 0.5, 0.0, 0.4, 300)
    lower = heat_offset(0.2, 0.5, 0.0, 0.4, 0)
    assert built > planted
    assert higher < lower
    assert -4.0 <= higher <= 4.0


def test_offset_accepts_arrays():
    offsets = heat_offset([0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0])
    assert len(offsets) == 2
    assert offsets[0] > offsets[1]
    assert np.all(offsets <= 4.0)
    assert np.all(offsets >= -4.0)
