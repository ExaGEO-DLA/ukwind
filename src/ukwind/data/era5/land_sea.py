"""ERA5 land-sea mask: sea fraction per grid cell and at each MIDAS station."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import paths
from ukwind.data.era5 import _grib  # noqa: F401  (sets up the ecCodes DLL before cfgrib is used)


CONFIG = paths.config("era5")
DEFAULT_LSM = paths.resolve(CONFIG["lsm_path"])
DEFAULT_ERA5 = paths.resolve(CONFIG["store"])
INDEX_DIR = paths.resolve(CONFIG["index_dir"])


def load_sea_fraction(
    path: Path = DEFAULT_LSM,
    era5_store: Path | None = DEFAULT_ERA5,
    index_dir: Path = INDEX_DIR,
) -> xr.DataArray:
    """Return the ERA5 sea fraction (1 - land-sea mask).

    With `era5_store`, the mask is cut to the wind Zarr's grid, so nearest-cell
    lookups land on the same cell `validation/match.py` sampled the wind from.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `python -m ukwind.data.era5.download_lsm`")
    index_dir.mkdir(parents=True, exist_ok=True)
    dataset = xr.open_dataset(
        path,
        engine="cfgrib",
        backend_kwargs={"indexpath": str(index_dir / f"{path.name}.idx")},
    )
    # ERA5 "lsm" is the land fraction of each cell, from 0 (all sea) to 1 (all land).
    land = dataset["lsm"].squeeze(drop=True)
    land = land.drop_vars([name for name in land.coords if name not in ("latitude", "longitude")])
    land = land.sortby("latitude").sortby("longitude")
    if era5_store is not None:
        grid = xr.open_zarr(era5_store, consolidated=False)
        land = land.sel(latitude=grid["latitude"].values, longitude=grid["longitude"].values)
    sea = (1.0 - land).clip(0.0, 1.0).load()
    sea.name = "sea_fraction"
    sea.attrs = {"long_name": "ERA5 sea fraction of grid cell", "units": "1"}
    return sea


def station_sea_fraction(results: pd.DataFrame, sea_fraction: xr.DataArray) -> pd.DataFrame:
    """Return the sea fraction of the ERA5 cell nearest to each station.

    Nearest-cell sampling matches the cell used by `match --method nearest`.
    """
    stations = (
        results.groupby("src_id", as_index=False, observed=True)[["latitude", "longitude"]]
        .first()
        .dropna(subset=["latitude", "longitude"])
    )
    cells = sea_fraction.sel(
        latitude=xr.DataArray(stations["latitude"].to_numpy(), dims="station"),
        longitude=xr.DataArray(stations["longitude"].to_numpy(), dims="station"),
        method="nearest",
    )
    stations["era5_sea_fraction"] = cells.to_numpy().astype(float)
    stations["era5_cell_latitude"] = cells["latitude"].to_numpy()
    stations["era5_cell_longitude"] = cells["longitude"].to_numpy()
    # Stations beyond the grid edge (e.g. Shetland, north of 60N) would take an edge cell's value.
    half_cell = 0.5 * float(np.abs(np.diff(sea_fraction["latitude"].values)).min()) + 1e-6
    outside = (
        (stations["latitude"] - stations["era5_cell_latitude"]).abs().gt(half_cell)
        | (stations["longitude"] - stations["era5_cell_longitude"]).abs().gt(half_cell)
    )
    stations.loc[outside, "era5_sea_fraction"] = np.nan
    return stations[["src_id", "era5_sea_fraction", "era5_cell_latitude", "era5_cell_longitude"]]
