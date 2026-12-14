"""Unit + integration tests: alert rules and the indoor-only scope decision."""
from pathlib import Path

import pytest
import yaml

from blindnav import config
from blindnav.alerts import distance_text, make_alert

OUTDOOR = {"car", "bus", "truck", "bicycle", "motorcycle", "fire hydrant",
           "parking meter", "stop sign", "bench", "traffic light"}


def test_distance_text_singular_plural():
    assert distance_text(1.2) == "1 meter"
    assert distance_text(2.6) == "3 meters"
    assert distance_text(0.3) == "1 meter"


def test_person_approaching_alert():
    a = make_alert("person", 7, "on your left", 3.0, approaching=True)
    assert a.text == "person approaching, on your left, 3 meters"
    assert a.key == "7-appr"


def test_person_near_but_not_approaching():
    a = make_alert("person", 7, "ahead", 1.4, approaching=False)
    assert a.text == "person ahead, 1 meter"


def test_person_far_and_not_approaching_is_silent():
    assert make_alert("person", 7, "ahead", 4.0, approaching=False) is None


def test_static_object_never_says_approaching():
    a = make_alert("dining table", 2, "ahead", 2.0, approaching=True)
    assert "approaching" not in a.text
    assert a.text == "table ahead, 2 meters"


def test_static_object_far_is_silent():
    assert make_alert("chair", 2, "ahead", config.STATIC_ALERT_RANGE_M + 0.5, False) is None


def test_unknown_label_is_silent():
    assert make_alert("giraffe", 1, "ahead", 1.0, True) is None


def test_approaching_has_higher_priority_than_near():
    appr = make_alert("person", 1, "ahead", 3.0, True)
    near = make_alert("chair", 2, "ahead", 1.0, False)
    assert appr.priority < near.priority


def test_scope_is_indoor_only():
    assert not (config.HAZARD_CLASSES & OUTDOOR)


def test_moving_and_static_are_disjoint():
    assert not (config.MOVING_CLASSES & config.STATIC_CLASSES)


def test_every_trained_class_is_announced_by_config():
    """Integration: the dataset's classes and the alert config must agree, or trained
    classes would be silently ignored at run time."""
    cfg = yaml.safe_load((Path(__file__).parent.parent / "data" / "indoor.yaml").read_text())
    missing = [n for n in cfg["names"].values() if n not in config.HAZARD_CLASSES]
    assert not missing, f"classes trained but never announced: {missing}"
