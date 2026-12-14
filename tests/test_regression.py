"""Regression test: frozen expected outputs. If a change alters these, it must be deliberate."""
import json
from pathlib import Path

import pytest

from blindnav.spatial import bearing_deg, direction_word, focal_from_hfov

GOLDEN = json.loads((Path(__file__).parent / "golden" / "directions.json").read_text())


@pytest.mark.parametrize("case", GOLDEN, ids=lambda c: f"cx{c['cx']}")
def test_direction_matches_golden(case):
    fx = focal_from_hfov(case["width"], case["hfov"])
    angle = bearing_deg(case["cx"], fx, case["width"] / 2)
    assert angle == pytest.approx(case["bearing"], abs=0.05)
    assert direction_word(angle) == case["direction"]
