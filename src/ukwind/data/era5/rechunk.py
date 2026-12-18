"""Copy the ERA5 wind Zarr into a per-grid-cell layout for station time series.

Reads: `data/processed/era5_wind.zarr` (`era5.store`)
Writes: `data/processed/era5_wind_ts.zarr` (`era5.timeseries_store`)
Run: python -m ukwind.data.era5.rechunk
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import xarray as xr
from tqdm import tqdm

from ukwind import paths


CONFIG = paths.config("era5")
INPUT_STORE = paths.resolve(CONFIG["store"])
OUTPUT_STORE = paths.resolve(CONFIG["timeseries_store"])
# About 5 years of hours. Each shard is one file holding this time block for the whole
# grid, with one inner chunk per grid cell, so a station reads only its own cells.
TIME_BLOCK = 43_800


def rechunk(input_store: Path = INPUT_STORE, output_store: Path = OUTPUT_STORE) -> None:
    """Write `output_store` one time block at a time, so memory stays near one block."""
    if output_store.exists():
        print(f"Zarr store already exists; skipping: {output_store}")
        return

    ds = xr.open_zarr(input_store, consolidated=False)[["u10", "v10"]]
    # Drop the non-index coordinates (valid_time, number, step, surface): validation/match.py
    # uses only `time`.
    ds = ds.drop_vars([name for name in ds.coords if name not in ds.dims])
    for variable in ds.data_vars.values():
        variable.encoding.clear()
    time_block = min(TIME_BLOCK, ds.sizes["time"])
    encoding = {
        name: {
            "chunks": (time_block, 1, 1),
            "shards": (time_block, ds.sizes["latitude"], ds.sizes["longitude"]),
        }
        for name in ds.data_vars
    }

    temporary_store = output_store.with_suffix(output_store.suffix + ".tmp")
    if temporary_store.exists():
        shutil.rmtree(temporary_store)
    # Write the coordinates and empty arrays, then fill whole shards, one variable at a time.
    # The template is lazy (compute=False), so matching its blocks to the shards costs nothing.
    template = ds.chunk({"time": time_block, "latitude": -1, "longitude": -1})
    template.to_zarr(
        temporary_store,
        mode="w",
        compute=False,
        consolidated=False,
        zarr_format=3,
        encoding=encoding,
    )
    starts = range(0, ds.sizes["time"], time_block)
    shards = len(starts) * len(ds.data_vars)
    with tqdm(total=shards, desc="Rechunking ERA5", unit="shard", dynamic_ncols=True) as progress:
        for start in starts:
            region = {"time": slice(start, min(start + time_block, ds.sizes["time"]))}
            for name in ds.data_vars:
                block = ds[[name]].isel(region).drop_vars(["latitude", "longitude"]).load()
                block.to_zarr(temporary_store, region=region, consolidated=False)
                progress.update(1)
    temporary_store.replace(output_store)
    print(f"Wrote per-cell Zarr store: {output_store}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", type=Path, default=INPUT_STORE)
    parser.add_argument("--output", type=Path, default=OUTPUT_STORE)
    args = parser.parse_args()
    rechunk(args.input, args.output)


if __name__ == "__main__":
    main()
