"""Turn a detection into a spoken alert (or nothing)."""
from typing import NamedTuple, Optional, Union

from . import config


class Alert(NamedTuple):
    priority: float   # lower = more urgent
    key: str          # used for the per-alert speech cooldown
    text: str


def distance_text(distance_m: float) -> str:
    n = max(1, round(distance_m))
    return f"{n} meter" if n == 1 else f"{n} meters"


def make_alert(
    label: str,
    track_id: Optional[Union[int, str]],
    where: str,
    distance_m: float,
    approaching: bool,
) -> Optional[Alert]:
    said = config.SPOKEN_NAMES.get(label, label)
    tid = track_id if track_id is not None else label
    dist = distance_text(distance_m)

    if label in config.STATIC_CLASSES:
        if distance_m < config.STATIC_ALERT_RANGE_M:
            return Alert(1 + distance_m / 10, f"{tid}-static", f"{said} {where}, {dist}")
        return None

    if label in config.MOVING_CLASSES:
        if approaching:
            return Alert(0 + distance_m / 10, f"{tid}-appr", f"{said} approaching, {where}, {dist}")
        if distance_m < config.NEAR_RANGE_M:
            return Alert(1 + distance_m / 10, f"{tid}-near", f"{said} {where}, {dist}")
    return None
