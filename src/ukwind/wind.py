"""Wind quantities derived from u/v components."""

from __future__ import annotations

from typing import Any

import numpy as np


def speed(u: Any, v: Any) -> Any:
    """Wind speed from the u (eastward) and v (northward) components."""
    return np.hypot(u, v)


def direction(u: Any, v: Any) -> Any:
    """Meteorological wind direction in degrees: where the wind blows *from*, 0 = north."""
    return (np.degrees(np.arctan2(-u, -v)) + 360) % 360


def direction_difference(model: Any, observed: Any) -> Any:
    """Signed smallest angle from `observed` to `model` direction, in degrees (-180, 180]."""
    return (model - observed + 180) % 360 - 180
