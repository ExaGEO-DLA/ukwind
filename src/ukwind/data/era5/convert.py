"""Convert ERA5 GRIB wind components to a chunked Zarr store.

Reads: every GRIB file in `data/raw/era5/` (`era5.raw_dir`)
Writes: `data/processed/era5_wind.zarr` (`era5.store`); skipped if it exists
Run: python -m ukwind.data.era5.convert [--start-year 2016] [--end-year 2025]
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

from ukwind import paths
from ukwind.files import write_zarr
from ukwind.data.era5 import _grib  # noqa: F401  (sets up the ecCodes DLL before cfgrib is used)


CONFIG = paths.config("era5")
INPUT_DIR = paths.resolve(CONFIG["raw_dir"])
OUTPUT_STORE = paths.resolve(CONFIG["store"])
INDEX_DIR = paths.resolve(CONFIG["index_dir"])
GRIB_PATTERNS = ("*.grib", "*.grib2", "*.grb", "*.grb2")
SUPPORTED_SPEED_UNITS = {"m/s", "m s-1", "m s**-1", "m s^-1", "m s−1"}


def _find_grib_files(
    input_dir: Path,
    start_year: int | None = None,
    end_year: int | None = None,
) -> list[Path]:
    files = sorted(
        path
        for pattern in GRIB_PATTERNS
        for path in input_dir.rglob(pattern)
        if path.is_file()
    )
    if files:
        if start_year is not None or end_year is not None:
            selected = []
            for path in files:
                span = _file_years(path)
                if span is None:
                    continue
                file_start, file_end = span
                if (end_year is None or file_start <= end_year) and (
                    start_year is None or file_end >= start_year
                ):
                    selected.append(path)
            files = selected
        if not files:
            raise FileNotFoundError(
                f"No ERA5 GRIB files overlap years {start_year} to {end_year}"
            )
        return files

    patterns = ", ".join(GRIB_PATTERNS)
    raise FileNotFoundError(f"No GRIB files found in {input_dir} ({patterns})")


def _file_years(path: Path) -> tuple[int, int] | None:
    years = [int(value) for value in re.findall(r"(?<!\d)(?:18|19|20)\d{2}(?!\d)", path.stem)]
    return (min(years), max(years)) if years else None


def _check_same_grid(files: list[Path], datasets: list[xr.Dataset]) -> None:
    # Every file comes from the same request area, so a different grid means a bad download.
    # Intersecting the grids instead would silently crop the whole store to the smallest one.
    def extent(dataset: xr.Dataset) -> tuple[float, ...]:
        lat, lon = dataset.latitude.values, dataset.longitude.values
        return (
            lat.size,
            lon.size,
            *(float(value) for value in (lat.min(), lat.max(), lon.min(), lon.max())),
        )

    reference = datasets[0]
    for file, dataset in zip(files[1:], datasets[1:]):
        if not (
            np.array_equal(dataset.latitude.values, reference.latitude.values)
            and np.array_equal(dataset.longitude.values, reference.longitude.values)
        ):
            raise ValueError(
                f"{file.name} has a different grid from {files[0].name} "
                "(lat size, lon size, lat min/max, lon min/max): "
                f"{extent(dataset)} vs {extent(reference)}. "
                "Download it again with the configured area."
            )


def _warn_uncovered_files(input_dir: Path, output_store: Path) -> None:
    """Warn about GRIB files whose years are missing from an existing store."""
    store_years = set(
        pd.DatetimeIndex(xr.open_zarr(output_store, consolidated=False).time.values).year
    )
    for path in _find_grib_files(input_dir):
        span = _file_years(path)
        if span is None:
            continue
        missing = [year for year in range(span[0], span[1] + 1) if year not in store_years]
        if missing:
            print(
                f"Warning: {path.name} has years not in the store "
                f"({missing[0]}-{missing[-1]}); delete the store to rebuild"
            )


def _open_grib(files: list[Path]) -> xr.Dataset:
    total_start = time.perf_counter()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    datasets = []
    for file in tqdm(files, desc="Opening ERA5 GRIB files", unit="file"):
        index_path = INDEX_DIR / f"{file.name}.idx"
        dataset = xr.open_dataset(
            file,
            engine="cfgrib",
            backend_kwargs={"indexpath": str(index_path)},
        )
        for coordinate in ("latitude", "longitude"):
            values = dataset[coordinate].values
            if values.size > 1 and values[0] > values[-1]:
                dataset = dataset.sortby(coordinate)
        datasets.append(dataset)
    if len(datasets) == 1:
        return datasets[0]
    _check_same_grid(files, datasets)
    concat_start = time.perf_counter()
    combined = xr.concat(
        datasets,
        dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="exact",
        combine_attrs="override",
    ).sortby("time")
    print(
        f"Concatenated {len(datasets)} ERA5 files in {time.perf_counter() - concat_start:.1f}s "
        f"({time.perf_counter() - total_start:.1f}s total open/combine)",
        flush=True,
    )
    return combined


def _standardise_time(ds: xr.Dataset) -> xr.Dataset:
    if "time" not in ds.coords:
        if "valid_time" in ds.coords:
            ds = ds.rename({"valid_time": "time"})
        elif "time" in ds.variables:
            ds = ds.set_coords("time")
        else:
            raise ValueError("ERA5 dataset has no time or valid_time coordinate")

    if ds.time.ndim != 1:
        raise ValueError("ERA5 time coordinate must be one-dimensional")
    return ds.sortby("time")


def _check_wind_components(ds: xr.Dataset) -> None:
    missing = {"u10", "v10"} - set(ds.data_vars)
    if missing:
        raise ValueError(f"ERA5 dataset is missing wind component(s): {sorted(missing)}")

    for name in ("u10", "v10"):
        units = str(ds[name].attrs.get("units", "")).strip().lower()
        if units not in SUPPORTED_SPEED_UNITS:
            raise ValueError(
                f"{name} must be in m/s; found units {ds[name].attrs.get('units')!r}"
            )


def _report_quality(ds: xr.Dataset) -> pd.DatetimeIndex:
    """Print the time range, grid and gaps; return the missing hourly timestamps."""
    timestamps = pd.DatetimeIndex(pd.to_datetime(ds.time.values))
    if timestamps.empty:
        raise ValueError("ERA5 dataset contains no timestamps")

    expected = pd.date_range(timestamps.min(), timestamps.max(), freq="h")
    missing = expected.difference(timestamps)
    duplicates = timestamps[timestamps.duplicated()].unique()

    print(f"Time range: {timestamps.min().isoformat()} to {timestamps.max().isoformat()}")
    print(
        "Grid extent: "
        f"latitude {float(ds.latitude.min()):.6g} to {float(ds.latitude.max()):.6g}, "
        f"longitude {float(ds.longitude.min()):.6g} to {float(ds.longitude.max()):.6g}"
    )
    print(f"Hourly timestamps: {len(timestamps)} expected, {len(missing)} missing")
    if len(missing):
        sample = [value.isoformat() for value in missing[:3]]
        if len(missing) > 6:
            sample.append("...")
            sample.extend(value.isoformat() for value in missing[-3:])
        else:
            sample = [value.isoformat() for value in missing]
        print("Missing timestamp sample: " + ", ".join(sample))
    else:
        print("Missing hourly timestamps: none")
    if len(duplicates):
        sample = [value.isoformat() for value in duplicates[:3]]
        if len(duplicates) > 6:
            sample.append("...")
            sample.extend(value.isoformat() for value in duplicates[-3:])
        else:
            sample = [value.isoformat() for value in duplicates]
        print("Duplicate timestamp sample: " + ", ".join(sample))
    return missing


def _zarr_encoding(ds: xr.Dataset) -> dict[str, dict[str, tuple[int, ...]]]:
    encoding: dict[str, dict[str, tuple[int, ...]]] = {}
    variables = tqdm(ds.data_vars.items(), desc="Encoding ERA5 Zarr store", unit="variable")
    for name, variable in variables:
        chunks = tuple(
            min(size, 24 if dimension == "time" else 50)
            for dimension, size in zip(variable.dims, variable.shape)
        )
        encoding[str(name)] = {"chunks": chunks}
    return encoding


def convert(
    input_dir: Path = INPUT_DIR,
    output_store: Path = OUTPUT_STORE,
    start_year: int | None = None,
    end_year: int | None = None,
    rebuild_index: bool = False,
    allow_gaps: bool = False,
) -> None:
    """Convert every ERA5 GRIB file in `input_dir`, unless the output already exists."""
    if output_store.exists():
        print(f"Zarr store already exists; skipping: {output_store}")
        _warn_uncovered_files(input_dir, output_store)
        return

    if rebuild_index and INDEX_DIR.exists():
        for index_path in INDEX_DIR.glob("*.idx"):
            index_path.unlink()
        print(f"Removed cached cfgrib indexes from {INDEX_DIR}")
    files = _find_grib_files(input_dir, start_year=start_year, end_year=end_year)
    print(f"Opening {len(files)} GRIB file(s) with cfgrib")
    ds = _standardise_time(_open_grib(files))
    _check_wind_components(ds)
    if "latitude" not in ds.coords or "longitude" not in ds.coords:
        raise ValueError("ERA5 dataset must contain latitude and longitude coordinates")
    missing = _report_quality(ds)
    # A day or more missing means a GRIB file was left out or cut short, not a few absent hours.
    if len(missing) >= 24 and not allow_gaps:
        raise ValueError(
            f"{len(missing)} hourly timestamps are missing; "
            "check the GRIB files, or pass --allow-gaps"
        )

    # Through a .tmp store: an interrupted run must not leave a store the next run skips
    write_zarr(
        ds[["u10", "v10"]],
        output_store,
        consolidated=False,
        encoding=_zarr_encoding(ds[["u10", "v10"]]),
    )
    print(f"Wrote chunked Zarr store: {output_store}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_STORE)
    parser.add_argument("--start-year", type=int, default=None)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument(
        "--allow-gaps",
        action="store_true",
        help="write the store even if a day or more is missing",
    )
    args = parser.parse_args()
    convert(
        args.input_dir,
        args.output,
        args.start_year,
        args.end_year,
        args.rebuild_index,
        args.allow_gaps,
    )


if __name__ == "__main__":
    main()