"""Assemble the downloaded hub-height data into one store on the 0.25° ERA5 grid.

Reads: `data/raw/hub/` (`hub.raw_dir`), what `ukwind.hub.download` wrote for each month
Writes: `data/processed/hub/<YYYYMM>.zarr` (`hub.store_dir`), one store per month
Run: python -m ukwind.hub.build [--month 2025-07] [--overwrite]

The store, which `hub_height_methods.ipynb` and `hub_height_validation.ipynb` read:

| Variables | Dims | From |
|---|---|---|
| u10, v10, u100, v100, blh, ishf, ie, zust, charnock, fsr, t2m, d2m, skt, sst, sp, tcc, ssrd | time, lat, lon | ERA5 single levels |
| lsm, z_sfc (orography, m) | lat, lon | ERA5 single levels |
| pl_u, pl_v, pl_t, pl_h (height above ground, m; NaN below ground) | time, plev, lat, lon | ERA5 pressure levels |
| ml_ws (wind speed at `hub.profile_heights`), ml_h (height of each model level) | time, height / ml_level, lat, lon | ERA5 model levels |
| cerra_ws, cerra_t | time, cerra_height, lat, lon | CERRA, 0.05° cells averaged per 0.25° cell |
| ukv_ws | time, ukv_height, lat, lon | UKV, 2 km cells averaged per 0.25° cell |

Missing sources are left out (with a note), so the store can be built before the slow
model-level download arrives; run again with `--overwrite` once it has.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import files, paths, wind
from ukwind.data.era5 import _grib  # noqa: F401  (ecCodes setup before cfgrib opens a file)
from ukwind.hub import download, grid, levels
from ukwind.hub.profiles import G


CONFIG = paths.config("hub")
STORE_DIR = paths.resolve(CONFIG["store_dir"])
# cfgrib short name -> store name, for ERA5 single levels
SINGLE_NAMES = {
    "u10": "u10", "v10": "v10", "u100": "u100", "v100": "v100", "blh": "blh", "ishf": "ishf",
    "ie": "ie", "zust": "zust", "chnk": "charnock", "fsr": "fsr", "t2m": "t2m", "d2m": "d2m",
    "skt": "skt", "sst": "sst", "sp": "sp", "tcc": "tcc", "lsm": "lsm", "z": "z",
}
TIME_CHUNK = 48  # hours of CERRA regridded at a time
SECONDS_PER_HOUR = 3600.0
PA_PER_HPA = 100.0
GRID_DIMS = ("lat", "lon")


def store_path(month: str | None = None) -> Path:
    return STORE_DIR / f"{download.month_tag(month)}.zarr"


def _open(path: Path, **filter_by_keys) -> xr.Dataset:
    """A GRIB file with one `valid_time` axis, renamed `time`, on the box (lat south to north)."""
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
    ds = ds.drop_vars(scalar_coords, errors="ignore")
    if "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    if "latitude" in ds.dims:
        ds = ds.rename({"latitude": "lat", "longitude": "lon"})
        ds = ds.assign_coords(lon=((ds.lon + 180) % 360) - 180).sortby(["lat", "lon"])
    return ds


def _on_box(ds: xr.Dataset) -> xr.Dataset:
    """Select the hub box exactly (raises if the grid does not match)."""
    return ds.sel(lat=grid.latitudes(), lon=grid.longitudes(), method="nearest", tolerance=1e-3)


def era5_single(month: str | None) -> xr.Dataset:
    path = download.output("era5-single", month)
    instantaneous = _on_box(_open(path, stepType="instant"))
    accumulated = _on_box(_open(path, stepType="accum"))
    store_names = {
        grib_name: store_name
        for grib_name, store_name in SINGLE_NAMES.items()
        if grib_name in instantaneous
    }
    out = instantaneous.rename(store_names)
    missing = sorted(set(SINGLE_NAMES.values()) - set(out.data_vars))
    if missing:
        raise ValueError(f"{path.name} lacks {missing}")
    hourly_mean_flux = accumulated["ssrd"] / SECONDS_PER_HOUR
    out["ssrd"] = hourly_mean_flux.assign_attrs(
        units="W m**-2", long_name="surface solar radiation downwards, hourly mean",
    )
    out["lsm"] = out["lsm"].isel(time=0, drop=True)
    orography = out["z"].isel(time=0, drop=True) / G
    out["z_sfc"] = orography.assign_attrs(units="m", long_name="orography")
    return out.drop_vars("z")


def era5_pressure(month: str | None, single: xr.Dataset) -> xr.Dataset:
    ds = _on_box(_open(download.output("era5-pressure", month)))
    ds = ds.rename({"isobaricInhPa": "plev"})
    height_above_ground = ds["z"] / G - single["z_sfc"]
    underground = ds["plev"] * PA_PER_HPA >= single["sp"]
    height_above_ground = height_above_ground.where(~underground).assign_attrs(
        units="m", long_name="height above ground; NaN below ground",
    )
    out = xr.Dataset({
        "pl_u": ds["u"],
        "pl_v": ds["v"],
        "pl_t": ds["t"],
        "pl_h": height_above_ground,
    })
    return out.transpose("time", "plev", "lat", "lon")


def _pv(path: Path) -> np.ndarray:
    import eccodes

    with path.open("rb") as handle:
        message = eccodes.codes_grib_new_from_file(handle)
        try:
            return eccodes.codes_get_array(message, "pv")
        finally:
            eccodes.codes_release(message)


def era5_model(month: str | None) -> xr.Dataset:
    path = download.output("era5-model", month)
    lnsp_path = path.with_name(path.stem + "_lnsp.grib")
    model_levels = _on_box(_open(path)).rename({"hybrid": "ml_level"})
    model_levels = model_levels.transpose("time", *GRID_DIMS, "ml_level")
    lnsp = _on_box(_open(lnsp_path))["lnsp"]
    lnsp = lnsp.drop_vars("hybrid", errors="ignore").sel(time=model_levels.time)
    level_ids = model_levels["ml_level"].values.astype(int)
    hybrid_coefficients = _pv(path)
    surface_pressure = np.exp(lnsp.values.astype(np.float64))
    # (time, lat, lon, level)
    level_heights = levels.model_level_heights(
        model_levels["t"].values, model_levels["q"].values,
        surface_pressure, hybrid_coefficients, level_ids,
    )
    u = model_levels["u"].values
    v = model_levels["v"].values
    heights = np.asarray(CONFIG["profile_heights"], dtype=float)
    # (time, height, lat, lon)
    speed = np.stack(
        [levels.wind_at_height(u, v, level_heights, height) for height in heights], axis=1,
    )
    standard_heights = levels.standard_model_level_heights(hybrid_coefficients, level_ids)
    coords = {
        "time": model_levels.time.values,
        "lat": model_levels.lat.values,
        "lon": model_levels.lon.values,
        "height": heights,
        "ml_level": level_ids,
    }
    speed_attrs = {
        "units": "m s**-1",
        "long_name": "ERA5 model-level wind speed, u and v interpolated in ln z",
    }
    height_attrs = {
        "units": "m",
        "long_name": "height of the model level above ground (hydrostatic)",
    }
    standard_attrs = {
        "units": "m",
        "long_name": "height in the ICAO standard atmosphere (ECMWF L137 table)",
    }
    level_heights = np.moveaxis(level_heights, -1, 1).astype(np.float32)
    out = xr.Dataset({
        "ml_ws": (("time", "height", *GRID_DIMS), speed.astype(np.float32), speed_attrs),
        "ml_h": (("time", "ml_level", *GRID_DIMS), level_heights, height_attrs),
    }, coords=coords)
    out["ml_level_h_standard"] = ("ml_level", standard_heights, standard_attrs)
    return out


def cerra(month: str | None) -> xr.Dataset:
    """CERRA wind and temperature, averaged onto the 0.25° box, hourly.

    The analyses (00, 03 ... 21 UTC) and the 1-2 h forecasts are each read 48 hours at a time and
    written into one preallocated hourly array: a month at 0.05° is several GB, too much to load.
    """
    base = download.output("cerra", month)
    analyses = base.with_name(base.stem + "_an.grib")
    forecasts = base.with_name(base.stem + "_fc.grib")
    if not forecasts.exists():
        print(
            "cerra: no forecast file yet, so only the 3-hourly analyses (other hours NaN)",
            flush=True,
        )
    hours = download.hours(month)
    lat = grid.latitudes()
    lon = grid.longitudes()
    dims = ("time", "cerra_height", *GRID_DIMS)
    out = None
    heights = None
    matrix = None
    for path in (analyses, forecasts):
        if not path.exists():
            continue
        ds = _open(path).rename({"heightAboveGround": "cerra_height"})
        if heights is None:
            heights = ds.cerra_height.values.astype(float)
            lat2d, lon2d = np.meshgrid(ds.lat.values, ds.lon.values, indexing="ij")
            matrix = grid.averaging_matrix(lat2d, lon2d)
            shape = (hours.size, heights.size, lat.size, lon.size)
            out = {name: np.full(shape, np.nan, np.float32) for name in ("ws", "t")}
        elif not np.array_equal(ds.cerra_height.values.astype(float), heights):
            raise ValueError(f"{path.name}: heights differ from the analyses")
        hour_index = hours.get_indexer(pd.DatetimeIndex(ds.time.values))  # -1 outside the month
        for start in range(0, ds.sizes["time"], TIME_CHUNK):
            chunk = slice(start, start + TIME_CHUNK)
            chunk_hours = hour_index[chunk]
            in_month = chunk_hours >= 0
            for name, target in out.items():
                block = ds[name].isel(time=chunk).transpose(*dims).values
                cells = block.reshape(*block.shape[:2], -1)
                target[chunk_hours[in_month]] = grid.average_onto_box(matrix, cells)[in_month]
        ds.close()
    coords = {"time": hours, "cerra_height": heights, "lat": lat, "lon": lon}
    speed_attrs = {"units": "m s**-1", "long_name": "CERRA wind speed, mean of 0.05° cells"}
    temperature_attrs = {"units": "K", "long_name": "CERRA temperature, mean of 0.05° cells"}
    return xr.Dataset({
        "cerra_ws": (dims, out["ws"], speed_attrs),
        "cerra_t": (dims, out["t"], temperature_attrs),
    }, coords=coords)


def ukv(month: str | None) -> xr.Dataset:
    directory = download.output("ukv", month)
    heights = json.loads((directory / "heights.json").read_text())
    times = download.hours(month)
    lat = grid.latitudes()
    lon = grid.longitudes()
    speed = np.full((times.size, len(heights), lat.size, lon.size), np.nan, np.float32)
    for index, hour in enumerate(times):
        path = directory / f"{hour:%Y%m%dT%H}.npy"
        if path.exists():
            speed[index] = np.load(path)
    attrs = {"units": "m s**-1", "long_name": "UKV wind speed, mean of 2 km cells"}
    coords = {
        "time": times,
        "ukv_height": np.asarray(heights, dtype=float),
        "lat": lat,
        "lon": lon,
    }
    return xr.Dataset(
        {"ukv_ws": (("time", "ukv_height", *GRID_DIMS), speed, attrs)},
        coords=coords,
    )


def _available(step: str, month: str | None) -> bool:
    path = download.output(step, month)
    if step == "ukv":
        return path.is_dir() and any(path.glob("*.npy"))
    if step == "cerra":
        return path.with_name(path.stem + "_an.grib").exists()
    return path.exists()


def build(month: str | None = None, overwrite: bool = False) -> Path:
    out_path = store_path(month)
    if out_path.exists() and not overwrite:
        print(f"exists: {out_path} (--overwrite to rebuild)")
        return out_path
    if not _available("era5-single", month):
        raise FileNotFoundError(
            "ERA5 single levels are missing: "
            "run `python -m ukwind.hub.download --step era5-single`"
        )
    build_start = time.perf_counter()
    single = era5_single(month)
    parts = [single]
    sources = ["era5-single"]
    builders = {
        "era5-pressure": lambda: era5_pressure(month, single),
        "era5-model": lambda: era5_model(month),
        "cerra": lambda: cerra(month),
        "ukv": lambda: ukv(month),
    }
    for step, make in builders.items():
        if not _available(step, month):
            print(f"{step}: not downloaded yet; left out", flush=True)
            continue
        step_start = time.perf_counter()
        part = make()
        parts.append(part)
        sources.append(step)
        seconds = time.perf_counter() - step_start
        print(f"{step}: {', '.join(part.data_vars)} ({seconds:.0f} s)", flush=True)
    ds = xr.merge(parts, join="left", compat="override", combine_attrs="drop")
    ds = ds.assign_coords(time=pd.DatetimeIndex(ds.time.values))
    ds.attrs.update(
        month=download.month_tag(month),
        sources=", ".join(sources),
        hub_height=CONFIG["hub_height"],
    )
    for name in ds.data_vars:
        ds[name].encoding.clear()
    for name in ds.data_vars:
        if ds[name].dtype == np.float64:
            ds[name] = ds[name].astype(np.float32)
    files.write_zarr(ds, out_path, consolidated=False, zarr_format=3)
    seconds = time.perf_counter() - build_start
    print(f"wrote {out_path} in {seconds:.0f} s: {dict(ds.sizes)}")
    _report(ds)
    return out_path


def _report(ds: xr.Dataset) -> None:
    """Sanity checks printed after a build."""
    hub = float(CONFIG["hub_height"])
    for name, dim in (("ml_ws", "height"), ("cerra_ws", "cerra_height"), ("ukv_ws", "ukv_height")):
        if name in ds:
            reference = ds[name].sel({dim: hub}).astype(np.float64)
            mean = float(reference.mean())
            missing = float(reference.isnull().mean())
            print(f"{name} at {hub:.0f} m: mean {mean:.2f} m/s, NaN {missing:.1%}")
    if "ml_h" in ds:
        level_heights = ds["ml_h"].astype(np.float64)  # float32 sums drift
        mean_heights = level_heights.mean(("time", *GRID_DIMS)).to_series().round(1)
        standard_heights = ds["ml_level_h_standard"].to_series().round(1)
        heights = pd.DataFrame({"mean": mean_heights, "standard": standard_heights})
        print("ERA5 model-level heights (m): mean here vs standard atmosphere")
        print(heights.T.to_string())
        diagnostic = wind.speed(ds["u100"], ds["v100"])
        difference = (ds["ml_ws"].sel(height=100.0) - diagnostic).astype(np.float64)
        print(
            "ERA5 100 m wind: model levels interpolated in ln z minus the 100u/100v diagnostic: "
            f"mean {float(difference.mean()):+.3f}, "
            f"mean |diff| {float(abs(difference).mean()):.3f} m/s"
        )
    land = ds["lsm"] > 0.5
    midday_flux = ds["ishf"].where(land & (ds.time.dt.hour == 12)).mean()
    print(
        f"ishf over land at 12 UTC: {float(midday_flux):.0f} W/m2 "
        "(negative = upward, as ECMWF fluxes are positive downward)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--month", help="YYYY-MM (default: every month of hub.months)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for month in [args.month] if args.month else download.months():
        print(f"--- {month}", flush=True)
        build(month, args.overwrite)


def load(month: str | None = None) -> xr.Dataset:
    """The built store of `month`, loaded into memory."""
    path = store_path(month)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: run `python -m ukwind.hub.download` "
                                "then `python -m ukwind.hub.build`")
    return xr.open_zarr(path, consolidated=False).load()


def load_months(months: list[str] | None = None) -> xr.Dataset:
    """The stores of `months` (default: every `hub.months`), loaded and joined along time.

    The static fields (land-sea mask, orography) are taken once, from the first month.
    """
    months = months or download.months()
    stores = [load(month) for month in months]
    ds = xr.concat(
        stores, "time", data_vars="minimal", coords="minimal", compat="override",
        combine_attrs="drop_conflicts",
    )
    ds.attrs["months"] = ", ".join(download.month_tag(month) for month in months)
    return ds


if __name__ == "__main__":
    main()
