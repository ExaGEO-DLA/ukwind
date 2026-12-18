"""Heights of ERA5 model and pressure levels, and interpolation of wind between levels."""

from __future__ import annotations

import warnings

import numpy as np

from ukwind.hub.profiles import G, R_DRY


def half_level_pressure(a: np.ndarray, b: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """(..., 138) half-level pressures (Pa) of L137 from the a/b coefficients and `sp`."""
    return np.asarray(a)[None, :] + np.asarray(b)[None, :] * np.asarray(sp).reshape(-1, 1)


def model_level_heights(t: np.ndarray, q: np.ndarray, sp: np.ndarray, pv: np.ndarray,
                        levels: np.ndarray) -> np.ndarray:
    """Height above ground (m) of the full model levels `levels`, by hydrostatic integration.

    The method of ECMWF's `compute_geopotential_on_ml.py`: integrate upward from the
    surface with the virtual temperature Tv = T (1 + 0.609133 q). Heights above ground need
    neither the surface geopotential nor the levels above the highest one wanted, but
    `levels` must run without a gap down to 137.

    t, q: (..., nlev) on `levels` (any order); sp: (...) surface pressure (Pa);
    pv: the GRIB `pv` array of the messages (138 a values, then 138 b values).
    Returns (..., nlev) in the order of `levels`.
    """
    levels = np.asarray(levels)
    if sorted(levels) != list(range(int(levels.min()), 138)):
        raise ValueError("model levels must be contiguous down to 137")
    shape = np.shape(sp)
    nh = len(pv) // 2
    a, b = np.asarray(pv[:nh]), np.asarray(pv[nh:])
    ph = half_level_pressure(a, b, sp)  # (points, 138)
    t2 = np.asarray(t, dtype=np.float64).reshape(-1, levels.size)
    q2 = np.asarray(q, dtype=np.float64).reshape(-1, levels.size)
    out = np.empty_like(t2)
    z_h = np.zeros(t2.shape[0])
    for lev in sorted(levels, reverse=True):  # 137 first: from the ground up
        i = int(np.flatnonzero(levels == lev)[0])
        p_top, p_bottom = ph[:, lev - 1], ph[:, lev]
        dlog_p = np.log(p_bottom / p_top)
        alpha = 1.0 - (p_top / (p_bottom - p_top)) * dlog_p
        rtv = R_DRY * t2[:, i] * (1.0 + 0.609133 * q2[:, i])
        out[:, i] = (z_h + rtv * alpha) / G
        z_h = z_h + rtv * dlog_p
    return out.reshape(*shape, levels.size)


def standard_model_level_heights(
    pv: np.ndarray,
    levels: np.ndarray,
    sp: float = 101325.0,
) -> np.ndarray:
    """Model-level heights in a dry ICAO standard atmosphere (the ECMWF L137 table's assumption)."""
    levels = np.asarray(levels)
    nh = len(pv) // 2
    p_full = 0.5 * (np.asarray(pv[:nh])[levels - 1] + np.asarray(pv[:nh])[levels]
                    + (np.asarray(pv[nh:])[levels - 1] + np.asarray(pv[nh:])[levels]) * sp)
    # ICAO troposphere: T = 288.15 - 0.0065 z, p = 101325 (T / 288.15)^(g / (R L))
    exponent = R_DRY * 0.0065 / G
    return 288.15 / 0.0065 * (1 - (p_full / 101325.0) ** exponent)


def interp_in_log_height(
    values: np.ndarray,
    heights: np.ndarray,
    z: float,
    min_ratio: float = 1.5,
) -> np.ndarray:
    """Interpolate a profile linearly in ln(height) to height z, along the last axis.

    `heights` need not be sorted and may hold NaN (e.g. pressure levels below ground); the
    valid levels are sorted per point. Points with fewer than two valid levels give NaN.

    Outside the valid range the end level is extrapolated with the nearest other level that is
    at least `min_ratio` times further from it in height (or the next level if none is). The
    nearest pair can be almost the same height (on high ground the 925 hPa level can sit at
    101 m beside the 100 m wind), and extrapolating such a pair to 150 m multiplies their
    difference about 40 times.
    """
    values = np.asarray(values, dtype=np.float64)
    heights = np.where(np.asarray(heights, dtype=np.float64) > 0, heights, np.nan)
    order = np.argsort(np.where(np.isfinite(heights), heights, np.inf), axis=-1)
    h = np.take_along_axis(heights, order, axis=-1)
    v = np.take_along_axis(values, order, axis=-1)
    n_valid = np.isfinite(h).sum(axis=-1)
    top = np.maximum(n_valid - 1, 1)
    below = (h < z).sum(axis=-1)
    upper = np.clip(below, 1, top)
    lower = upper - 1
    with np.errstate(invalid="ignore"):
        h_top = np.take_along_axis(h, top[..., None], -1)
        # The highest level far enough below the top, and the lowest far enough above the bottom
        far_below = (h <= h_top / min_ratio).sum(axis=-1) - 1
        far_above = n_valid - (h >= h[..., :1] * min_ratio).sum(axis=-1)
    above_top, under_bottom = below >= n_valid, below == 0
    lower = np.where(above_top & (far_below >= 0), far_below, lower)
    upper = np.where(under_bottom & (far_above < n_valid), far_above, upper)
    h_lo, h_hi = (np.take_along_axis(h, k[..., None], -1)[..., 0] for k in (lower, upper))
    v_lo, v_hi = (np.take_along_axis(v, k[..., None], -1)[..., 0] for k in (lower, upper))
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (np.log(z) - np.log(h_lo)) / (np.log(h_hi) - np.log(h_lo))
        out = v_lo + w * (v_hi - v_lo)
    return np.where(n_valid >= 2, out, np.nan)


def wind_at_height(u: np.ndarray, v: np.ndarray, heights: np.ndarray, z: float) -> np.ndarray:
    """Wind speed at height z: u and v interpolated separately in ln(height), speed afterwards."""
    return np.hypot(interp_in_log_height(u, heights, z), interp_in_log_height(v, heights, z))


def layer_around(level_heights: np.ndarray, z: float) -> np.ndarray:
    """Thickness [m] of the layer between the nearest levels below and above z (last axis)."""
    heights = np.where(np.isfinite(level_heights), level_heights, np.nan)
    with warnings.catch_warnings():
        # A point with no level on one side gives NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        below = np.nanmax(np.where(heights <= z, heights, np.nan), axis=-1)
        above = np.nanmin(np.where(heights > z, heights, np.nan), axis=-1)
    return above - below
