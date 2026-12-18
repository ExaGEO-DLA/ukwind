"""Ensemble power forecasts: each member's wind at every unit's hub height, through its power
curve, against the output Elexon metered.

Reads: the forecast stores of `ukwind.forecast.opendata` (with `forecast.hub_params`) and
    `ukwind.forecast.aifs_ens` (`forecast.store_dir`), `data/raw/power/era5_orography.grib`,
    the power baseline (`power.output`) and the per-unit table of `ukwind.data.twp.build`
Writes: `data/processed/power_forecast.parquet` (`power.forecast_output`), each system and
    start date cached in `power_forecast.parquet.parts/`
Run: python -m ukwind.energy.forecast [--rebuild]   (after ukwind.energy.build)

The forecast counterpart of the ERA5 baseline (`ukwind.energy.build`), on its units, curves and
scored half hours, for every system in `SYSTEMS`, start date of `forecast.dates`, member and
lead time.

- **Hub wind.** Each member's fields are interpolated bilinearly to the unit's position, then
  taken to its hub height in two ways (`METHODS`):
  - `levels`: the 10 m wind and the 1000 and 925 hPa winds, interpolated in ln(height) to the
    hub (`pl_aifs_no100` of the hub-height work). The level heights are the geopotential
    over the ERA5 orography; a level whose pressure exceeds the surface pressure is below
    ground and left out. On high ground at low pressure the highest level left (925 hPa) can
    sit a few metres above the ground, and extrapolating it and the 10 m wind up to the hub
    multiplies their difference tens of times (hub speeds of up to thousands of m/s). So where the
    highest level left is less than `MIN_LEVEL_HEIGHT_M` above the ground, the 10 m wind is
    taken to the hub as in `10 m`.
    Every system has these fields, so this is the comparison of systems. IFS ENS open data
    has no 100 m wind for these dates.
  - `power law`: the power law with the exponent of the member's 10-100 m shear, as the
    baseline does for ERA5. Only for the systems with a 100 m wind (the two AIFS ENS).
  - `10 m`: the power law with α = 1/7 from the 10 m wind alone. A poor estimate of the hub
    wind (hub_height_methods.ipynb), but the one input every system has in the same form,
    so it tells whether a difference between systems comes from their upper levels.
- **Power.** The unit's TWP curve times its capacity (`twp`, NaN for a unit without one), and
  its farm's curve fitted to ERA5 and Elexon with the valid time's month held out (`fitted`,
  `ukwind.energy.fitted`), both at most MELS. No air-density correction.
- **Truth.** A forecast is instantaneous at its valid time T, every 6 h; metered output is a
  half-hour mean. So T is matched to the hour around it: the half hours starting at T - 30 min
  and T, the mean of their metered output and of the ERA5 baseline, and kept only where both
  half hours are scored in the baseline (no acceptance or curtailment, full availability).
  MELS is the lower of the two.

One row per system, method, start date, lead time and unit, with the members' hub speed
(`s01`, ...) [m/s], TWP power (`p01`, ...) and fitted power (`f01`, ...) [MW], `metered_mw`,
`mels_mw`, the ERA5 baseline (`era5_twp_mw`, `era5_fitted_mw`) and the unit's `capacity` and
`offshore`.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import files, paths, wind
from ukwind.data.era5 import _grib  # noqa: F401  (ecCodes setup before cfgrib opens a file)
from ukwind.data.twp import build as twp_build
from ukwind.data.twp import read as twp_read
from ukwind.energy import build, download, fitted, turbine
from ukwind.forecast import opendata
from ukwind.hub import levels, profiles


CONFIG = paths.config("power")
OUTPUT = paths.resolve(CONFIG["forecast_output"])
PARTS = OUTPUT.with_name(OUTPUT.name + ".parts")
SYSTEMS = {
    "ifs-ens": "IFS ENS",
    "aifs-ens": "AIFS ENS (operational)",
    "aifs-ens-v2": "AIFS ENS v2 (local)",
}
METHODS = {
    "levels": "10 m + 1000/925 hPa",
    "power law": "power law, α from 10 and 100 m",
    "10 m": "power law, α = 1/7 from 10 m",
}
FIXED_ALPHA = 1 / 7
PRESSURE_LEVELS_HPA = [1000, 925]
# The `levels` method needs its highest pressure level at least this far above the ground
MIN_LEVEL_HEIGHT_M = 50.0
PA_PER_HPA = 100.0
LOWER_HEIGHT_M = 10.0
UPPER_HEIGHT_M = 100.0
HALF_HOUR = pd.Timedelta(minutes=30)
# The fields the `levels` method needs; a store without them is skipped
REQUIRED = ["10u", "10v", "sp"] + [
    f"{name}_{level}" for name in ("u", "v", "z") for level in PRESSURE_LEVELS_HPA
]


def _by_case(values: np.ndarray) -> np.ndarray:
    """(member, time, unit) values as (time x unit, member) rows, time first."""
    member_count = values.shape[0]
    return values.transpose(1, 2, 0).reshape(-1, member_count).astype(np.float32)


def part_path(system: str, date: datetime) -> Path:
    return PARTS / f"{system}_{date:%Y%m%dT%H}.parquet"


def orography_at(units: pd.DataFrame) -> xr.DataArray:
    """The ERA5 orography [m] at each unit's position, bilinear, as a `unit` DataArray."""
    ds = xr.open_dataset(
        download.orography_output(), engine="cfgrib", backend_kwargs={"indexpath": ""},
    )
    longitudes = ((ds.longitude + 180) % 360) - 180
    ds = ds.assign_coords(longitude=longitudes).sortby(["latitude", "longitude"])
    height = ds["z"].squeeze(drop=True).load() / profiles.G
    latitudes = build._on_grid(units.lat, ds.latitude.values)
    longitudes = build._on_grid(units.lon, ds.longitude.values)
    return height.interp(latitude=latitudes, longitude=longitudes).drop_vars(
        ["latitude", "longitude"],
    )


def fields_at_units(
    system: str, date: datetime, units: pd.DataFrame, names: list[str] | None = None,
) -> xr.Dataset:
    """The hub-height inputs of one forecast (or the fields `names`) at each unit, bilinear, as
    (member, time, unit).
    """
    path = opendata.store_path(system, date)
    with xr.open_zarr(path, consolidated=False) as store:
        wanted = names or ["10u", "10v", "100u", "100v", "sp"] + [
            f"{name}_{level}" for name in ("u", "v", "z") for level in PRESSURE_LEVELS_HPA
        ]
        present = [name for name in wanted if name in store.data_vars]
        ds = store[present].load()
    ds = ds.sortby(["lat", "lon"])
    latitudes = build._on_grid(units.lat, ds.lat.values)
    longitudes = build._on_grid(units.lon, ds.lon.values)
    return ds.interp(lat=latitudes, lon=longitudes).drop_vars(["lat", "lon"])


def levels_wind(at_units: xr.Dataset, orography: xr.DataArray, hub_height_m: np.ndarray):
    """Hub-height speed from the 10 m and pressure-level winds, (member, time, unit); from the
    10 m wind alone where the highest level above the ground is less than
    `MIN_LEVEL_HEIGHT_M` above it.
    """
    surface_pressure = at_units["sp"].values
    heights = [np.full(surface_pressure.shape, LOWER_HEIGHT_M)]
    eastward = [at_units["10u"].values]
    northward = [at_units["10v"].values]
    for level in PRESSURE_LEVELS_HPA:
        height = at_units[f"z_{level}"].values / profiles.G - orography.values
        below_ground = level * PA_PER_HPA >= surface_pressure
        heights.append(np.where(below_ground, np.nan, height))
        eastward.append(at_units[f"u_{level}"].values)
        northward.append(at_units[f"v_{level}"].values)
    heights = np.stack(heights, axis=-1)
    # The hub would be extrapolated from the 10 m wind and a level a few metres above it
    top_level = np.fmax.reduce(heights[..., 1:], axis=-1)
    too_low = ~(top_level >= MIN_LEVEL_HEIGHT_M)
    heights[..., 1:] = np.where(too_low[..., None], np.nan, heights[..., 1:])
    eastward = np.stack(eastward, axis=-1)
    northward = np.stack(northward, axis=-1)
    speed = np.full(surface_pressure.shape, np.nan)
    # wind_at_height takes one target height, so the units go in groups of equal hub height
    for hub in np.unique(hub_height_m):
        columns = hub_height_m == hub
        speed[..., columns] = levels.wind_at_height(
            eastward[..., columns, :], northward[..., columns, :], heights[..., columns, :], hub,
        )
    # No pressure level left: the 10 m wind with the fixed exponent
    return np.where(np.isfinite(speed), speed, ten_metre_wind(at_units, hub_height_m))


def power_law_wind(at_units: xr.Dataset, hub_height_m: np.ndarray):
    """Hub-height speed from the 10 and 100 m winds, (member, time, unit)."""
    lower = wind.speed(at_units["10u"], at_units["10v"]).values
    upper = wind.speed(at_units["100u"], at_units["100v"]).values
    alpha = profiles.shear_exponent(lower, LOWER_HEIGHT_M, upper, UPPER_HEIGHT_M)
    return profiles.power_law(upper, UPPER_HEIGHT_M, hub_height_m, alpha)


def ten_metre_wind(at_units: xr.Dataset, hub_height_m: np.ndarray):
    """Hub-height speed from the 10 m wind with a fixed exponent, (member, time, unit)."""
    lower = wind.speed(at_units["10u"], at_units["10v"]).values
    return profiles.power_law(lower, LOWER_HEIGHT_M, hub_height_m, FIXED_ALPHA)


def truth(baseline: pd.DataFrame, valid_times: pd.DatetimeIndex) -> pd.DataFrame:
    """Metered output, MELS and the ERA5 baseline in the hour around each valid time, for the
    (unit, valid time) whose two half hours are both scored. Index (`unit`, `time`).
    """
    columns = ["metered_mw", "mels_mw", "model_mw", "fitted_mw", "scored"]
    halves = []
    for offset in (-HALF_HOUR, pd.Timedelta(0)):
        starts = valid_times + offset
        half = baseline[baseline.time.isin(starts)][["unit", "time", *columns]].copy()
        half["time"] = half.time - offset
        halves.append(half.set_index(["unit", "time"]))
    first, second = halves[0].align(halves[1], join="inner")
    scored = first.scored.astype(bool) & second.scored.astype(bool)
    out = pd.DataFrame({
        "metered_mw": (first.metered_mw + second.metered_mw) / 2,
        "mels_mw": np.minimum(first.mels_mw, second.mels_mw),
        "era5_twp_mw": (first.model_mw + second.model_mw) / 2,
        "era5_fitted_mw": (first.fitted_mw + second.fitted_mw) / 2,
    })
    return out[scored.to_numpy()]


class Curves:
    """The TWP curves and the fitted-curve bins of the modelled units, read once."""

    def __init__(self, units: pd.DataFrame, baseline: pd.DataFrame):
        self.units = units
        self.shares = turbine.normalised_curves(twp_read.power_curves())
        self.speeds = self.shares.columns.to_numpy(dtype=float)
        self.bins = fitted.training_bins(baseline, units)

    def twp_mw(self, speed: np.ndarray) -> np.ndarray:
        """TWP power [MW] of (..., unit) speeds; NaN for a unit without a curve."""
        out = np.full(speed.shape, np.nan)
        for column, turbine_id in enumerate(self.units.turbine_id):
            if pd.isna(turbine_id):
                continue
            curve = self.shares.loc[turbine_id].to_numpy()
            share = turbine.curve_capacity_factor(speed[..., column], self.speeds, curve)
            out[..., column] = share * self.units.capacity.iloc[column]
        return out

    def fitted_mw(self, speed: np.ndarray, months: np.ndarray) -> np.ndarray:
        """Fitted-curve power [MW] of (member, time, unit) speeds, the month of each time
        held out.
        """
        members, times, unit_count = speed.shape
        farms = np.broadcast_to(self.units.farm.to_numpy(), speed.shape).ravel()
        month_of = np.broadcast_to(months[None, :, None], speed.shape).ravel()
        on_curve = fitted.capacity_factor(
            self.bins, pd.Series(farms), pd.Series(month_of), pd.Series(speed.ravel()),
        )
        shares = on_curve.capacity_factor.to_numpy().reshape(speed.shape)
        return shares * self.units.capacity.to_numpy()


def forecast_part(
    system: str,
    date: datetime,
    units: pd.DataFrame,
    orography: xr.DataArray,
    observed: pd.DataFrame,
    curves: Curves,
) -> pd.DataFrame:
    """The rows of one system and start date (see the module docstring)."""
    at_units = fields_at_units(system, date, units)
    hub_height_m = units.hub_height_m.to_numpy()
    speeds = {"levels": levels_wind(at_units, orography, hub_height_m)}
    if {"100u", "100v"} <= set(at_units.data_vars):
        speeds["power law"] = power_law_wind(at_units, hub_height_m)
    speeds["10 m"] = ten_metre_wind(at_units, hub_height_m)

    times = pd.DatetimeIndex(at_units.time.values).as_unit("ns")
    lead_h = at_units.lead_h.values
    members = at_units.member.values
    months = times.month.to_numpy()
    frames = []
    for method, speed in speeds.items():
        twp_mw = curves.twp_mw(speed)
        fitted_mw = curves.fitted_mw(speed, months)
        cases = pd.MultiIndex.from_product([times, units.index], names=["time", "unit"])
        frame = pd.DataFrame(index=cases)
        for prefix, values in (("s", speed), ("p", twp_mw), ("f", fitted_mw)):
            names = [f"{prefix}{number:02d}" for number in members]
            frame[names] = _by_case(values)
        frame.insert(0, "method", method)
        frame.insert(1, "lead_h", np.repeat(lead_h, len(units)))
        frames.append(frame)
    out = pd.concat(frames)
    out = out.reset_index().set_index(["unit", "time"]).join(observed, how="inner")
    # Metered output does not exceed MELS, so the forecasts do not either
    power_columns = [c for c in out.columns if c[0] in "pf" and c[1:].isdigit()]
    out[power_columns] = out[power_columns].clip(upper=out.mels_mw, axis=0)
    out = out.reset_index()
    out.insert(0, "system", system)
    out.insert(1, "init_time", pd.Timestamp(date))
    out["capacity"] = out.unit.map(units.capacity).astype("float32")
    out["offshore"] = out.unit.map(units.offshore).astype(bool)
    return out


def build_all(rebuild: bool = False) -> pd.DataFrame:
    """Every part (cached unless its forecast store or the baseline is newer), concatenated
    and written to `power.forecast_output`.
    """
    units = build.modelled_units(twp_build.load())
    baseline = build.load()
    baseline["unit"] = baseline.unit.astype(str)
    units = units.loc[units.index.isin(set(baseline.unit))]
    orography = orography_at(units)
    curves = Curves(units, baseline)
    baseline_time = build.OUTPUT.stat().st_mtime
    dates = opendata.start_dates()
    valid_times = pd.DatetimeIndex(sorted({
        date + pd.Timedelta(hours=lead) for date in dates for lead in opendata.lead_hours()
    })).as_unit("ns")
    observed = truth(baseline, valid_times)
    del baseline

    rows, missing, computed = [], [], 0
    for system in SYSTEMS:
        for date in dates:
            source = opendata.store_path(system, date)
            if not opendata.complete(source, REQUIRED):
                missing.append(f"{system} {date:%Y-%m-%d}")
                continue
            part = part_path(system, date)
            newest_input = max(source.stat().st_mtime, baseline_time)
            if rebuild or not part.exists() or part.stat().st_mtime < newest_input:
                frame = forecast_part(system, date, units, orography, observed, curves)
                files.write_parquet(frame, part)
                computed += 1
            rows.append(pd.read_parquet(part))
    print(f"{computed} (system, start date) parts computed, the rest read from {PARTS}")
    if missing:
        print(f"{len(missing)} forecasts missing or without the hub fields, e.g. {missing[:3]}")
    out = pd.concat(rows, ignore_index=True)
    for column in ("system", "method", "unit"):
        out[column] = out[column].astype("category")
    files.write_parquet(out, OUTPUT)
    return out


def load() -> pd.DataFrame:
    """The table `python -m ukwind.energy.forecast` wrote (see the module docstring)."""
    if not OUTPUT.exists():
        raise FileNotFoundError(f"{OUTPUT} not found: run python -m ukwind.energy.forecast")
    return pd.read_parquet(OUTPUT)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--rebuild", action="store_true", help="recompute every cached part")
    args = parser.parse_args()
    table = build_all(args.rebuild)
    print(f"{len(table):,} rows -> {OUTPUT}")


if __name__ == "__main__":
    main()
