"""Wind turbines: hub-height wind speed to capacity factor.

Two kinds: an idealised `Turbine` (cubic between cut-in and rated speed), and the tabulated
power curves of thewindpower.net (`ukwind.data.twp.read.power_curves()`), with the air-density
correction of IEC 61400-12-1 for the curves of real farms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ukwind.hub.profiles import G


@dataclass(frozen=True)
class Turbine:
    """Speeds of the power curve [m/s]: no output below `cut_in`, full output from `rated` to
    `cut_out`.
    """
    name: str
    cut_in: float
    rated: float
    cut_out: float


IEA_15MW = Turbine("IEA 15 MW reference turbine", cut_in=3.0, rated=10.59, cut_out=25.0)

# The air density a power curve is given for when its conditions do not say [kg/m3]: the
# standard sea-level density that manufacturers and IEC 61400-12-1 use
STANDARD_DENSITY = 1.225
DENSITY_PATTERN = re.compile(r"density:\s*(\d+(?:\.\d+)?)\s*kg/m3", re.IGNORECASE)
R_DRY_AIR = 287.05          # J/(kg K)
DRY_TO_VAPOUR_RATIO = 0.622  # gas constant of dry air over that of water vapour
LAPSE_RATE = 0.0065         # K/m, standard atmosphere, from the surface to the hub
KELVIN = 273.15
PA_PER_HPA = 100.0
# Output scales with density times speed cubed, so a density ratio is a speed ratio to 1/3
DENSITY_SPEED_EXPONENT = 1 / 3


def capacity_factor(speed: Any, turbine: Turbine = IEA_15MW) -> Any:
    """Share of rated power at hub-height `speed` (an xarray object): 0 to 1, NaN where it is.

    Cubic between cut-in and rated speed, flat up to cut-out and zero above it, with no storm
    hysteresis. For a real farm, use its tabulated curve (`curve_capacity_factor`) instead.
    """
    cubic = (speed**3 - turbine.cut_in**3) / (turbine.rated**3 - turbine.cut_in**3)
    below_cut_out = cubic.clip(0, 1).where(speed < turbine.cut_out, 0.0)
    return below_cut_out.where(speed.notnull())


def normalised_curves(curves: pd.DataFrame) -> pd.DataFrame:
    """Power curves (rows: turbine models, columns: wind speed [m/s], values: kW) as a share of
    each curve's highest output, which is what a farm of any capacity scales.
    """
    return curves.div(curves.max(axis=1), axis=0)


def curve_capacity_factor(speed: np.ndarray, speeds: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """Share of rated output at `speed` [m/s] on a tabulated curve (`speeds`, `shares`), linear
    between its points and zero beyond them; NaN where `speed` is.
    """
    share = np.interp(speed, speeds, shares, left=0.0, right=0.0)
    return np.where(np.isfinite(speed), share, np.nan)


def curve_density(conditions: object) -> float:
    """The air density [kg/m3] a curve is given for: the one its `conditions` state, else
    `STANDARD_DENSITY`.
    """
    found = DENSITY_PATTERN.search(conditions) if isinstance(conditions, str) else None
    return float(found.group(1)) if found else STANDARD_DENSITY


def vapour_pressure(dewpoint: Any) -> Any:
    """Water vapour pressure [Pa] at `dewpoint` [K] (Bolton 1980, doi:10.1175/1520-0493(1980)
    108<1046:TCOEPT>2.0.CO;2, eq. 10).
    """
    celsius = dewpoint - KELVIN
    return 6.112 * PA_PER_HPA * np.exp(17.67 * celsius / (celsius + 243.5))


def air_density(pressure: Any, temperature: Any, dewpoint: Any, height: Any = 0.0) -> Any:
    """Moist air density [kg/m3] at `height` [m] above the surface, from the surface pressure
    [Pa] and the 2 m temperature and dew point [K].

    The virtual temperature carries the humidity; above the surface the temperature falls at
    `LAPSE_RATE` and the pressure hydrostatically with it. Humidity changes the density by
    under 1 %, the height of a hub by about 1 % per 100 m.
    """
    vapour = vapour_pressure(dewpoint)
    virtual_surface = temperature / (1 - vapour / pressure * (1 - DRY_TO_VAPOUR_RATIO))
    virtual_hub = virtual_surface - LAPSE_RATE * height
    hydrostatic_exponent = G / (R_DRY_AIR * LAPSE_RATE)
    pressure_hub = pressure * (virtual_hub / virtual_surface) ** hydrostatic_exponent
    return pressure_hub / (R_DRY_AIR * virtual_hub)


def density_corrected_speed(speed: Any, density: Any, reference_density: Any) -> Any:
    """The speed at which a curve given for `reference_density` yields what `speed` yields at
    `density`: speed times the density ratio to the 1/3 (IEC 61400-12-1, for pitch-regulated
    turbines).
    """
    return speed * (density / reference_density) ** DENSITY_SPEED_EXPONENT
