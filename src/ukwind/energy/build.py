"""Baseline power model: ERA5 wind at each unit's hub height, through its power curve, against
the output Elexon metered.

Reads: `data/raw/power/era5_<year>.grib` (`power.raw_dir`), the per-unit table of
    `ukwind.data.twp.build`, Elexon B1610, BOALF, MELS and PN (`elexon.raw_dir`) and NESO's
    wind curtailment (`neso.raw_dir`)
Writes: `data/processed/power_baseline.parquet` (`power.output`)
Run: python -m ukwind.energy.build   (after ukwind.energy.download and ukwind.data.twp.build)

One row per modelled unit and half hour of `power.year`. A unit is modelled where it has a
position, a capacity and a hub height (`ukwind.data.twp.build`); the rest are counted by
`summary.coverage`, not filled in.

- **Hub wind.** ERA5 10 and 100 m wind, interpolated bilinearly to the unit's position, then a
  power law with the exponent of that hour's 10-100 m shear to the hub height: the method the
  hub-height work found best from the fields AIFS also has (hub_height_methods.ipynb). Hourly
  values are interpolated in time to the middle of each half hour.
- **Power.** The unit's curve as a share of its highest output, times the unit's capacity, at
  most the export limit it declared for the half hour (MELS), which metered output does not
  exceed (`model_mw`). `model_density_mw` first scales the speed by the air density at the hub
  over the curve's density (IEC 61400-12-1). No wakes or electrical losses. Both are NaN for
  a unit without a thewindpower.net (TWP) curve.
- **Fitted curve.** `fitted_mw`: the farm's power curve fitted to its own scored half hours of
  the other eleven months (`ukwind.energy.fitted`), times the capacity, at most MELS, for every
  modelled unit; `fitted_extrapolated` where the hub wind lies beyond the curve's bins.
- **Truth and filters.** `metered_mw` is B1610. `accepted` marks a half hour that a
  Bid-Offer Acceptance covers, `curtailed_mw` NESO's volume instructed down, `mels_mw` the
  export limit the unit declared, `pn_mw` its physical notification. `scored` keeps the half
  hours with metered output, no acceptance or curtailment, and MELS of at least
  `power.full_availability` times the unit's usual limit (`usual_limit`), so that
  curtailment and declared outages are not counted as model error. A unit whose usual limit
  is under `power.min_usual_share` of its capacity was still being built in the year, or out
  most of it (Sofia, Dogger Bank A4, Cumberhead West 2 in 2025): none of its half hours is
  scored.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import files, paths, wind
from ukwind.data.era5 import _grib  # noqa: F401  (ecCodes setup before cfgrib opens a file)
from ukwind.data.elexon import read as elexon
from ukwind.data.neso import read as neso
from ukwind.data.twp import build as twp_build
from ukwind.data.twp import read as twp_read
from ukwind.energy import download, fitted, summary, turbine
from ukwind.hub import profiles


CONFIG = paths.config("power")
OUTPUT = paths.resolve(CONFIG["output"])
FULL_AVAILABILITY = float(CONFIG["full_availability"])
MIN_USUAL_SHARE = float(CONFIG["min_usual_share"])
# The share of a year's MELS a unit's usual export limit is at or above
USUAL_LIMIT_QUANTILE = 0.95
ERA5_FIELDS = ["u10", "v10", "u100", "v100", "t2m", "d2m", "sp"]
LOWER_HEIGHT_M = 10.0
UPPER_HEIGHT_M = 100.0
HALF_HOUR = pd.Timedelta(minutes=30)
MID_HALF_HOUR = pd.Timedelta(minutes=15)
NANOSECONDS_PER_SECOND = 1e9


def modelled_units(turbines: pd.DataFrame) -> pd.DataFrame:
    """The units of `turbines` (`twp.build.load()`) that can be modelled: a position, a
    capacity and a hub height, with or without a TWP curve (`summary.MODELLED`).
    """
    return turbines[summary.unit_status(turbines).isin(summary.MODELLED)]


def half_hours(year: int) -> pd.DatetimeIndex:
    """The start of every half hour of `year` (naive UTC, like the Elexon data)."""
    start = pd.Timestamp(f"{year}-01-01")
    end = pd.Timestamp(f"{year + 1}-01-01")
    return pd.date_range(start, end, freq=HALF_HOUR, inclusive="left").as_unit("ns")


def open_era5(path: Path, **filter_by_keys) -> xr.Dataset:
    """An ERA5 GRIB (the messages matching `filter_by_keys`) with one `time` axis, latitude
    south to north and longitude -180 to 180.
    """
    backend_kwargs = {
        "indexpath": "",
        "time_dims": ("valid_time",),
        "filter_by_keys": filter_by_keys,
    }
    ds = xr.open_dataset(
        path, engine="cfgrib", decode_timedelta=True, backend_kwargs=backend_kwargs,
    )
    scalar_coords = [
        name for name in ("number", "step", "surface", "time", "heightAboveGround")
        if name in ds.coords and name not in ds.dims
    ]
    ds = ds.drop_vars(scalar_coords).rename({"valid_time": "time"})
    # GRIB longitudes can run 0-360; the units' run -180-180
    longitudes = ((ds.longitude + 180) % 360) - 180
    return ds.assign_coords(longitude=longitudes).sortby(["latitude", "longitude"])


def _on_grid(position: pd.Series, grid: np.ndarray) -> xr.DataArray:
    """Unit positions (one coordinate) as a `unit` DataArray, moved onto the edge of `grid`
    where they lie just outside it (East Anglia One's centre is 0.004° east of the ERA5 box).
    Raises if one lies more than a grid step outside.
    """
    step = float(np.abs(np.diff(grid)).max())
    low, high = float(grid.min()), float(grid.max())
    far_out = (position < low - step) | (position > high + step)
    if far_out.any():
        raise ValueError(f"Units outside the ERA5 box: {sorted(position.index[far_out])}")
    clipped = position.clip(low, high).to_numpy()
    return xr.DataArray(clipped, dims="unit", coords={"unit": position.index})


def era5_at_units(units: pd.DataFrame, year: int) -> xr.Dataset:
    """Every field of `ERA5_FIELDS` at each unit's position, bilinear, as (time, unit)."""
    ds = open_era5(download.output(year), stepType="instant")
    missing = sorted(set(ERA5_FIELDS) - set(ds.data_vars))
    if missing:
        raise ValueError(f"{download.output(year).name} lacks {missing}")
    latitudes = _on_grid(units.lat, ds.latitude.values)
    longitudes = _on_grid(units.lon, ds.longitude.values)
    fields = {}
    for name in ERA5_FIELDS:
        # One field at a time keeps memory to one year of one field (~0.1 GB)
        field = ds[name].load()
        fields[name] = field.interp(latitude=latitudes, longitude=longitudes)
    return xr.Dataset(fields).drop_vars(["latitude", "longitude"])


def hub_wind(at_units: xr.Dataset, hub_height_m: xr.DataArray) -> xr.DataArray:
    """Hub-height wind speed [m/s]: the power law through the 10 and 100 m speeds of each hour."""
    lower = wind.speed(at_units.u10, at_units.v10)
    upper = wind.speed(at_units.u100, at_units.v100)
    alpha = profiles.shear_exponent(lower, LOWER_HEIGHT_M, upper, UPPER_HEIGHT_M)
    return profiles.power_law(upper, UPPER_HEIGHT_M, hub_height_m, alpha)


def _to_half_hours(hourly: xr.DataArray, times: pd.DatetimeIndex) -> np.ndarray:
    """(half hour, unit) values at the middle of each half hour, linear in time between hours;
    NaN past the last hour.
    """
    hour_seconds = pd.DatetimeIndex(hourly.time.values).as_unit("ns").asi8 / NANOSECONDS_PER_SECOND
    middles = (times + MID_HALF_HOUR).as_unit("ns").asi8 / NANOSECONDS_PER_SECOND
    values = hourly.transpose("time", "unit").values
    columns = [
        np.interp(middles, hour_seconds, values[:, column], left=np.nan, right=np.nan)
        for column in range(values.shape[1])
    ]
    return np.stack(columns, axis=1)


def modelled_power(units: pd.DataFrame, year: int) -> pd.DataFrame:
    """Hub wind, air density and the output of each unit and half hour of `year` on its TWP
    curve (NaN for a unit without one).
    """
    at_units = era5_at_units(units, year)
    hub_height_m = xr.DataArray(units.hub_height_m.to_numpy(), dims="unit")
    hourly_speed = hub_wind(at_units, hub_height_m)
    hourly_density = turbine.air_density(at_units.sp, at_units.t2m, at_units.d2m, hub_height_m)
    times = half_hours(year)
    speed = _to_half_hours(hourly_speed, times)
    density = _to_half_hours(hourly_density, times)

    models = twp_read.turbine_models()
    shares = turbine.normalised_curves(twp_read.power_curves())
    curve_speeds = shares.columns.to_numpy(dtype=float)
    capacity = units.capacity.to_numpy()
    plain = np.full_like(speed, np.nan)
    corrected = np.full_like(speed, np.nan)
    for column, turbine_id in enumerate(units.turbine_id):
        if pd.isna(turbine_id):
            continue
        curve = shares.loc[turbine_id].to_numpy()
        reference_density = turbine.curve_density(models.conditions[turbine_id])
        equivalent_speed = turbine.density_corrected_speed(
            speed[:, column], density[:, column], reference_density,
        )
        plain[:, column] = turbine.curve_capacity_factor(speed[:, column], curve_speeds, curve)
        corrected[:, column] = turbine.curve_capacity_factor(
            equivalent_speed, curve_speeds, curve,
        )

    unit_count = len(units)
    frame = pd.DataFrame({
        "unit": np.tile(units.index.to_numpy(), len(times)),
        "time": np.repeat(times.to_numpy(), unit_count),
        "hub_speed": speed.ravel().astype("float32"),
        "density": density.ravel().astype("float32"),
        "model_mw": (plain * capacity).ravel().astype("float32"),
        "model_density_mw": (corrected * capacity).ravel().astype("float32"),
    })
    return frame.set_index(["unit", "time"])


def _months(year: int) -> tuple[str, str]:
    return f"{year}-01", f"{year}-12"


def _on_units(series: pd.Series, wanted: set[str]) -> pd.Series:
    """`series` indexed by (`unit`, `time`) with string unit ids and nanosecond times, on the
    units in `wanted` only.
    """
    unit = series.index.get_level_values(0).astype(str)
    time = series.index.get_level_values(1).astype("datetime64[ns]")
    index = pd.MultiIndex.from_arrays([unit, time], names=["unit", "time"])
    renamed = series.set_axis(index)
    return renamed[unit.isin(wanted)]


def observed(units: pd.DataFrame, year: int) -> pd.DataFrame:
    """Metered output, acceptances, NESO curtailment, MELS and PN per (unit, time) of `year`."""
    first, last = _months(year)
    wanted = set(units.index)
    metered = elexon.generation(first, last)
    metered_mw = metered.set_index(["unit", "time"]).mw
    mels_mw = elexon.half_hourly(elexon.dataset("MELS", first, last))
    pn_mw = elexon.half_hourly(elexon.dataset("PN", first, last))
    accepted = elexon.accepted_half_hours(elexon.dataset("BOALF", first, last))
    accepted_flag = pd.Series(True, index=accepted)

    neso_units = units.neso_unit.dropna()
    if neso_units.duplicated().any():
        raise ValueError("Several modelled units share a NESO unit id")
    elexon_unit = pd.Series(neso_units.index, index=neso_units.to_numpy())
    curtailment = neso.curtailment(year, year)
    curtailment = curtailment.assign(unit=curtailment.unit.astype(str).map(elexon_unit))
    curtailment = curtailment.dropna(subset=["unit"])
    curtailed_mw = curtailment.set_index(["unit", "time"]).mw

    frame = pd.DataFrame({
        "metered_mw": _on_units(metered_mw, wanted),
        "mels_mw": _on_units(mels_mw, wanted),
        "pn_mw": _on_units(pn_mw, wanted),
        "curtailed_mw": _on_units(curtailed_mw, wanted),
        "accepted": _on_units(accepted_flag, wanted),
    })
    return frame


def usual_limit(table: pd.DataFrame, capacity: pd.Series) -> pd.Series:
    """Each unit's usual export limit [MW]: its `USUAL_LIMIT_QUANTILE` MELS over the year, at
    most its capacity. Some units never declare their full capacity (a grid connection
    smaller than the turbines); a MELS below this usual limit is an outage.
    """
    usual_mels = table.mels_mw.groupby(level="unit").quantile(USUAL_LIMIT_QUANTILE)
    return np.minimum(usual_mels, capacity.reindex(usual_mels.index))


def build(year: int = CONFIG["year"]) -> pd.DataFrame:
    """The baseline table of `year` (see the module docstring), written to `power.output`."""
    units = modelled_units(twp_build.load())
    table = modelled_power(units, year).join(observed(units, year), how="left")
    table["accepted"] = table.accepted.eq(True)
    # Metered output stays under the declared export limit (MELS), so the model does too
    for column in ("model_mw", "model_density_mw"):
        table[column] = table[column].clip(upper=table.mels_mw)
    unit_ids = table.index.get_level_values("unit")
    limit = unit_ids.map(usual_limit(table, units.capacity)).to_numpy()
    built = limit >= MIN_USUAL_SHARE * unit_ids.map(units.capacity).to_numpy()
    fully_available = (table.mels_mw.to_numpy() >= FULL_AVAILABILITY * limit) & built
    not_curtailed = ~table.accepted & ~(table.curtailed_mw.fillna(0) > 0)
    has_both = table.metered_mw.notna() & table.hub_speed.notna()
    table["scored"] = has_both & not_curtailed & fully_available
    table = table.reset_index()
    table["unit"] = table.unit.astype("category")
    bins = fitted.training_bins(table, units)
    row_units = table.unit.astype(str)
    on_curve = fitted.capacity_factor(
        bins, row_units.map(units.farm), table.time.dt.month, table.hub_speed,
    )
    row_capacity = row_units.map(units.capacity).to_numpy()
    fitted_mw = pd.Series(on_curve.capacity_factor.to_numpy() * row_capacity, index=table.index)
    table["fitted_mw"] = fitted_mw.clip(upper=table.mels_mw).astype("float32")
    table["fitted_extrapolated"] = on_curve.extrapolated.to_numpy()
    files.write_parquet(table, OUTPUT)
    return table


def load() -> pd.DataFrame:
    """The table `python -m ukwind.energy.build` wrote: one row per modelled unit and half
    hour, with `unit`, `time` (start of the half hour, naive UTC), `hub_speed` [m/s],
    `density` [kg/m3], `model_mw`, `model_density_mw`, `metered_mw`, `mels_mw`, `pn_mw`,
    `curtailed_mw`, `fitted_mw` [MW], and the flags `accepted`, `scored` and
    `fitted_extrapolated`.
    """
    if not OUTPUT.exists():
        raise FileNotFoundError(f"{OUTPUT} not found: run python -m ukwind.energy.build")
    return pd.read_parquet(OUTPUT)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--year", type=int, default=CONFIG["year"])
    args = parser.parse_args()
    table = build(args.year)
    summary.report(table, twp_build.load())
    print(f"-> {OUTPUT}")


if __name__ == "__main__":
    main()
