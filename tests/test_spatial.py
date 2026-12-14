"""Unit tests: pure spatial math."""
import math

import numpy as np
import pytest

from blindnav.spatial import (bearing_deg, box_depth, closing_speed, direction_word,
                              focal_from_hfov)


def test_bearing_center_is_zero():
    assert bearing_deg(500, 1000, 500) == pytest.approx(0)


def test_bearing_sign_left_right():
    assert bearing_deg(100, 1000, 500) < 0     # left of center
    assert bearing_deg(900, 1000, 500) > 0     # right of center


def test_bearing_is_symmetric():
    assert bearing_deg(300, 1000, 500) == pytest.approx(-bearing_deg(700, 1000, 500))


@pytest.mark.parametrize("angle,expected", [
    (-60, "far left"), (-30, "on your left"), (-15, "ahead"), (0, "ahead"),
    (15, "ahead"), (30, "on your right"), (50, "on your right"), (60, "far right"),
])
def test_direction_word(angle, expected):
    assert direction_word(angle) == expected


def test_focal_from_hfov_90_degrees():
    assert focal_from_hfov(1000, 90) == pytest.approx(500)


@pytest.mark.parametrize("bad", [0, -5, 180, 200])
def test_focal_from_hfov_rejects_bad_fov(bad):
    with pytest.raises(ValueError):
        focal_from_hfov(1000, bad)


def test_box_depth_median_inside_box():
    depth = np.zeros((192, 256), dtype=np.float32)
    depth[40:150, 60:200] = 2.0                      # object at 2 m
    assert box_depth(depth, (480, 360, 1440, 1080), (1440, 1920, 3)) == pytest.approx(2.0)


def test_box_depth_ignores_nan_and_zero():
    depth = np.full((192, 256), np.nan, dtype=np.float32)
    depth[60:100, 80:120] = 3.0
    assert box_depth(depth, (480, 360, 1440, 1080), (1440, 1920, 3)) == pytest.approx(3.0)


def test_box_depth_none_when_no_valid_depth():
    depth = np.zeros((192, 256), dtype=np.float32)
    assert box_depth(depth, (480, 360, 1440, 1080), (1440, 1920, 3)) is None


def test_closing_speed_positive_when_approaching():
    hist = [(0.0, 4.0), (0.1, 3.9), (0.2, 3.8), (0.5, 3.2)]
    assert closing_speed(hist) == pytest.approx(1.6)


def test_closing_speed_negative_when_receding():
    hist = [(0.0, 2.0), (0.2, 2.1), (0.4, 2.3), (0.6, 2.6)]
    assert closing_speed(hist) < 0


def test_closing_speed_needs_enough_samples_and_time():
    assert closing_speed([(0.0, 4.0), (0.5, 3.0)]) is None                       # too few samples
    assert closing_speed([(0.0, 4.0), (0.05, 3.9), (0.1, 3.8), (0.2, 3.7)]) is None  # too short a span
    assert not math.isnan(closing_speed([(0, 4), (0.2, 3.9), (0.4, 3.8), (0.6, 3.7)]))
