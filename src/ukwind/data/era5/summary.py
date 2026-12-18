"""Tables and statistics for `era5_eda.ipynb`, from the ERA5 store that `convert` writes.

A pass over the whole store (42 years, hourly) takes about 3 minutes, so `statistics` makes
one pass for everything the notebook needs and caches it in `era5.eda_summary`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import files, paths, wind


CONFIG = paths.config("era5")
STORE = paths.resolve(CONFIG["store"])
SUMMARY_PATH = paths.resolve(CONFIG["eda_summary"])


def load() -> xr.Dataset:
    """The ERA5 10 m wind store (`u10`, `v10` on time, latitude, longitude), opened lazily."""
    return xr.open_zarr(STORE, consolidated=False)


def extent(ds: xr.Dataset) -> list[float]:
    """The box of the store: west, east, south, north."""
    west = float(ds.longitude.min())
    east = float(ds.longitude.max())
    south = float(ds.latitude.min())
    north = float(ds.latitude.max())
    return [west, east, south, north]


def describe(ds: xr.Dataset) -> pd.DataFrame:
    """What the store holds: period, grid and variables."""
    times = pd.DatetimeIndex(ds.time.values)
    west, east, south, north = extent(ds)
    spacing = abs(float(ds.latitude[1] - ds.latitude[0]))
    # Sorted: the store lists its variables in no fixed order
    variables = ", ".join(
        f"{name} [{ds[name].attrs.get('units', '?')}]" for name in sorted(ds.data_vars)
    )
    facts = {
        "period": f"{times.min():%Y-%m-%d %H:%M} to {times.max():%Y-%m-%d %H:%M} UTC",
        "hours": f"{len(times):,}",
        "grid": f"{ds.sizes['latitude']} x {ds.sizes['longitude']} cells, {spacing:g}°",
        "latitude": f"{south:.2f} to {north:.2f}",
        "longitude": f"{west:.2f} to {east:.2f}",
        "variables": variables,
    }
    return pd.Series(facts).to_frame("value")


def statistics(ds: xr.Dataset) -> xr.Dataset:
    """Everything the notebook needs from the full record, in one pass.

    Cached in `era5.eda_summary`.

    Per cell: `mean_speed`, `std_speed`, `max_speed`, and `mean_u` / `mean_v`. Per hour:
    `regional_speed`, the mean speed over the box. `finite_u10` / `finite_v10` say whether
    every value is finite. Delete the file to recompute.
    """
    if not SUMMARY_PATH.exists():
        speed = wind.speed(ds.u10, ds.v10)
        result = xr.Dataset({
            "mean_speed": speed.mean("time"),
            "std_speed": speed.std("time"),
            "max_speed": speed.max("time"),
            "mean_u": ds.u10.mean("time"),
            "mean_v": ds.v10.mean("time"),
            "regional_speed": speed.mean(("latitude", "longitude")),
            "finite_u10": np.isfinite(ds.u10).all(),
            "finite_v10": np.isfinite(ds.v10).all(),
        })
        result = result.drop_vars([name for name in result.coords if name not in result.dims])
        files.write_netcdf(result.compute(), SUMMARY_PATH)
    return xr.open_dataset(SUMMARY_PATH).load()


def quality(ds: xr.Dataset, stats: xr.Dataset) -> pd.DataFrame:
    """Checks of the store: both components present and finite, hourly without gaps or repeats."""
    times = pd.DatetimeIndex(ds.time.values)
    steps = pd.Series(times).diff().dropna()
    checks = {
        "u10 present": "u10" in ds,
        "v10 present": "v10" in ds,
        "duplicate timestamps": int(times.duplicated().sum()),
        "steps that are not one hour": int((steps != pd.Timedelta(hours=1)).sum()),
        "u10 finite": bool(stats.finite_u10),
        "v10 finite": bool(stats.finite_v10),
    }
    return pd.Series(checks).to_frame("result")


def hour(ds: xr.Dataset, index: int = 0) -> xr.Dataset:
    """Speed and direction over the box at one hour of the store."""
    fields = ds[["u10", "v10"]].isel(time=index).load()
    return xr.Dataset({
        "speed": wind.speed(fields.u10, fields.v10),
        "direction": wind.direction(fields.u10, fields.v10),
    })


def sample(ds: xr.Dataset, every_days: int = 30) -> pd.DataFrame:
    """`u10`, `v10` and `speed` of every grid cell and hour of one day in `every_days`."""
    hours = np.arange(ds.sizes["time"])
    chosen = hours[(hours // 24) % every_days == 0]
    frame = ds[["u10", "v10"]].isel(time=chosen).load().to_dataframe()[["u10", "v10"]]
    frame["speed"] = wind.speed(frame.u10, frame.v10)
    return frame.reset_index(drop=True)


def regional_speed(stats: xr.Dataset) -> pd.Series:
    """Hourly mean speed over the box [m/s]."""
    return stats.regional_speed.to_series().rename("regional mean speed [m/s]")


def prevailing_direction(stats: xr.Dataset) -> xr.DataArray:
    """Direction of the time-mean wind vector in each cell."""
    return wind.direction(stats.mean_u, stats.mean_v)


def windiest_hours(stats: xr.Dataset, top_n: int = 20) -> pd.DataFrame:
    """The `top_n` hours with the highest mean speed over the box."""
    return regional_speed(stats).nlargest(top_n).to_frame()
