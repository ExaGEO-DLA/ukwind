"""Tables for `power_forecast.ipynb` on the forecast hub wind itself, against ERA5's.

The fitted power curves (`ukwind.energy.fitted`) map ERA5's hub wind to metered output, so a
forecast whose wind at a farm is faster or slower than ERA5's, in the same weather, gets too
much or too little power from them, even where its wind is the truer one. `speed_vs_era5`
compares each system's member hub speeds with ERA5's at the same unit and valid time,
offshore and onshore by the height of the ground, next to the power bias on those curves.

ERA5's hub speed is matched to a valid time as the metered output is (`forecast.truth`): the
mean over the half hours starting at T - 30 min and T.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ukwind.data.twp import build as twp_build
from ukwind.energy import build, forecast


HALF_HOUR = pd.Timedelta(minutes=30)
# Height of the ERA5 ground at the onshore units [m]: edges and labels
GROUND_EDGES = [-np.inf, 100, 300, np.inf]
GROUND_LABELS = ["ground below 100 m", "ground 100–300 m", "ground above 300 m"]
QUANTILES = {"p10 %": 0.1, "p50 %": 0.5, "p90 %": 0.9}


def era5_hub_speed(table: pd.DataFrame) -> pd.Series:
    """ERA5's hub speed [m/s] in the hour around each valid time of `table`
    (`forecast.load()`), index (`unit`, `time`).
    """
    baseline = build.load()[["unit", "time", "hub_speed"]]
    baseline["unit"] = baseline.unit.astype(str)
    valid_times = pd.DatetimeIndex(table.time.unique())
    halves = []
    for offset in (-HALF_HOUR, pd.Timedelta(0)):
        half = baseline[baseline.time.isin(valid_times + offset)].copy()
        half["time"] = half.time - offset
        halves.append(half.set_index(["unit", "time"]).hub_speed)
    first, second = halves[0].align(halves[1], join="inner")
    return ((first + second) / 2).rename("era5_speed")


def ground_groups() -> pd.Series:
    """The group of each modelled unit: offshore, or onshore by the ERA5 ground height."""
    units = build.modelled_units(twp_build.load())
    ground = forecast.orography_at(units).to_numpy()
    band = pd.cut(ground, GROUND_EDGES, labels=GROUND_LABELS).astype(str)
    groups = np.where(units.offshore.eq(True), "offshore", "onshore, " + band)
    return pd.Series(groups, index=units.index.astype(str), name="group")


def _compare(rows: pd.DataFrame, speeds: np.ndarray) -> pd.Series:
    """Member speeds against ERA5's, and the power bias, for one group, method and system."""
    era5 = rows.era5_speed.to_numpy(dtype=float)
    mean_speed = np.nanmean(speeds, axis=1)
    metered = rows.metered_mw.sum()
    out = {
        "units": rows.unit.nunique(),
        "ERA5 speed": era5.mean(),
        "speed": np.nanmean(speeds),
        "mean %": 100 * (np.nanmean(speeds) / era5.mean() - 1),
    }
    for name, quantile in QUANTILES.items():
        ratio = np.nanquantile(speeds, quantile) / np.quantile(era5, quantile)
        out[name] = 100 * (ratio - 1)
    # Pairwise, so that a case without member speeds is left out
    out["correlation"] = pd.Series(mean_speed).corr(pd.Series(era5))
    out["power bias %"] = 100 * (rows.fitted_mean_mw.sum() / metered - 1)
    out["ERA5 power bias %"] = 100 * (rows.era5_fitted_mw.sum() / metered - 1)
    return pd.Series(out)


def speed_vs_era5(table: pd.DataFrame) -> pd.DataFrame:
    """Per group (offshore, and onshore by ground height), hub-wind method and system: the
    units, ERA5's and the members' mean hub speed [m/s], the members' speed against ERA5's at
    the same cases (mean and the 10th, 50th and 90th percentiles, %), the correlation of the
    ensemble mean with ERA5, and the power bias on the curves fitted to ERA5 (the forecast's
    and ERA5's own, %). Rows: group, method, system.
    """
    speed_columns = [c for c in table.columns if c[0] == "s" and c[1:].isdigit()]
    power_columns = [c for c in table.columns if c[0] == "f" and c[1:].isdigit()]
    rows = table[["system", "method", "unit", "time", "metered_mw", "era5_fitted_mw"]].copy()
    rows["unit"] = rows.unit.astype(str)
    rows["fitted_mean_mw"] = table[power_columns].mean(axis=1)
    rows = rows.join(era5_hub_speed(table), on=["unit", "time"])
    rows["group"] = rows.unit.map(ground_groups())
    speeds = table[speed_columns].to_numpy(dtype=float)
    keep = rows.era5_speed.notna().to_numpy()
    rows, speeds = rows[keep], speeds[keep]

    frames = {}
    keys = ["group", "method", "system"]
    for key, positions in rows.groupby(keys, observed=True).indices.items():
        frames[key] = _compare(rows.iloc[positions], speeds[positions])
    out = pd.DataFrame(frames).T
    out.index = out.index.set_names(keys)
    out["units"] = out.units.astype(int)
    order = ["offshore", *[f"onshore, {label}" for label in GROUND_LABELS]]
    out = out.reindex(order, level="group")
    return out.rename(index=forecast.SYSTEMS, level="system")
