import numpy as np

from uhp.mapping import IDW_POWER, interpolate_idw


def test_idw_reproduces_a_sample_and_stays_inside_its_range():
    xs = np.array([0.0, 1000.0, 0.0])
    ys = np.array([0.0, 0.0, 1000.0])
    values = np.array([20.0, 30.0, 25.0])
    at_sample = interpolate_idw(xs, ys, values, np.array([0.0]), np.array([0.0]), power=IDW_POWER)
    between = interpolate_idw(xs, ys, values, np.array([500.0]), np.array([0.0]), power=IDW_POWER)
    assert at_sample[0] == 20.0
    assert 20.0 < between[0] < 30.0


def test_high_power_keeps_the_halo_near_the_hot_sample():
    xs = np.array([0.0, 4000.0])
    ys = np.array([0.0, 0.0])
    values = np.array([40.0, 20.0])
    near = interpolate_idw(xs, ys, values, np.array([400.0]), np.array([0.0]), power=IDW_POWER)
    far = interpolate_idw(xs, ys, values, np.array([2000.0]), np.array([0.0]), power=IDW_POWER)
    assert near[0] > far[0]
    assert near[0] > 35.0
