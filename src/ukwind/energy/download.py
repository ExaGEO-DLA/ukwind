"""Download the ERA5 fields of the power models for one year over the UK domain.

Reads: the Copernicus Climate Data Store (needs `~/.cdsapirc`)
Writes: `data/raw/power/era5_<year>.grib` and `data/raw/power/era5_orography.grib`
    (`power.raw_dir`); with --inputs also `era5_levels_<year><month>.grib` (one per month)
    and `era5_inputs_<year>.grib`
Run: python -m ukwind.energy.download [--inputs]   (the year of `power.year`, or --year)

Hourly 10 and 100 m wind, which give each unit's hub-height wind, and 2 m temperature, 2 m dew
point and surface pressure, which give the air density for the power curve. The box is
`era5.area`, the grid of the other ERA5 data in this repo. About 0.3 GB for a year.

Also the orography (surface geopotential) on the same box, once: the ensemble power forecasts
(`ukwind.energy.forecast`) take the heights of the 1000 and 925 hPa levels above it, as the
hub-height work does for AIFS.

With --inputs, the fields of the comparison of the inputs of the weather-to-power models
(`ukwind.energy.quantile_models`), all of which AIFS also gives: wind, temperature, specific
humidity and geopotential on the pressure levels `power.input_levels`, one file per month to keep
each request small (about 0.75 GB for a year), and the skin temperature (`SURFACE_INPUTS`),
which with the 2 m and level temperatures tells how stable the air near the ground is. The
requests run `REQUEST_WORKERS` at a time; each file is skipped if it is already there, so a rerun
fetches only what is missing.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cdsapi

from ukwind import files, paths


CONFIG = paths.config("power")
RAW_DIR = paths.resolve(CONFIG["raw_dir"])
AREA = paths.config("era5")["area"]
DATASET = "reanalysis-era5-single-levels"
LEVELS_DATASET = "reanalysis-era5-pressure-levels"
VARIABLES = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
]
LEVEL_VARIABLES = [
    "u_component_of_wind",
    "v_component_of_wind",
    "temperature",
    "specific_humidity",
    "geopotential",
]
SURFACE_INPUTS = ["skin_temperature"]
# CDS requests in the queue at once
REQUEST_WORKERS = 4


def output(year: int = CONFIG["year"]) -> Path:
    """The GRIB file of `year`."""
    return RAW_DIR / f"era5_{year}.grib"


def levels_output(year: int, month: int) -> Path:
    """The GRIB file of the pressure-level inputs of one month."""
    return RAW_DIR / f"era5_levels_{year}{month:02d}.grib"


def inputs_output(year: int = CONFIG["year"]) -> Path:
    """The GRIB file of the single-level inputs beyond the baseline's (`SURFACE_INPUTS`)."""
    return RAW_DIR / f"era5_inputs_{year}.grib"


def orography_output() -> Path:
    """The GRIB file of the ERA5 orography (surface geopotential, m2/s2)."""
    return RAW_DIR / "era5_orography.grib"


def orography_request() -> dict:
    """One hour of the time-invariant surface geopotential: the same at every hour."""
    return {
        "product_type": ["reanalysis"],
        "variable": ["geopotential"],
        "year": ["2025"],
        "month": ["01"],
        "day": ["01"],
        "time": ["00:00"],
        "data_format": "grib",
        "download_format": "unarchived",
        "area": AREA,
    }


def request(year: int, variables: list[str] = VARIABLES, months: range = range(1, 13)) -> dict:
    """Every hour of `months` of `year` for `variables`, over `AREA`."""
    return {
        "product_type": ["reanalysis"],
        "variable": variables,
        "year": [str(year)],
        "month": [f"{month:02d}" for month in months],
        "day": [f"{day:02d}" for day in range(1, 32)],
        "time": [f"{hour:02d}:00" for hour in range(24)],
        "data_format": "grib",
        "download_format": "unarchived",
        "area": AREA,
    }


def levels_request(year: int, month: int) -> dict:
    """Every hour of one month of `LEVEL_VARIABLES` on `power.input_levels`."""
    levels = [str(level) for level in CONFIG["input_levels"]]
    return request(year, LEVEL_VARIABLES, range(month, month + 1)) | {"pressure_level": levels}


def _retrieve(request_: dict, target: Path, dataset: str = DATASET) -> Path:
    """Fetch `request_` from `dataset` into `target` unless the file is already there."""
    if target.exists():
        print(f"{target} exists: delete it to download again")
        return target
    temporary = files.temporary(target)
    cdsapi.Client().retrieve(dataset, request_).download(str(temporary))
    temporary.replace(target)
    print(f"Wrote {target}")
    return target


def download(year: int = CONFIG["year"]) -> Path:
    """Fetch `year` unless its file is already there."""
    return _retrieve(request(year), output(year))


def download_orography() -> Path:
    """Fetch the orography unless its file is already there."""
    return _retrieve(orography_request(), orography_output())


def download_inputs(year: int = CONFIG["year"]) -> list[Path]:
    """Fetch the pressure-level inputs of every month of `year` and its single-level inputs,
    `REQUEST_WORKERS` requests at a time, skipping the files already there.
    """
    jobs = [(request(year, SURFACE_INPUTS), inputs_output(year), DATASET)]
    jobs += [
        (levels_request(year, month), levels_output(year, month), LEVELS_DATASET)
        for month in range(1, 13)
    ]
    with ThreadPoolExecutor(max_workers=REQUEST_WORKERS) as pool:
        futures = [pool.submit(_retrieve, *job) for job in jobs]
        return [future.result() for future in futures]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--year", type=int, default=CONFIG["year"])
    parser.add_argument(
        "--inputs", action="store_true",
        help="also the pressure-level and extra single-level inputs of the input comparison",
    )
    args = parser.parse_args()
    download(args.year)
    download_orography()
    if args.inputs:
        download_inputs(args.year)


if __name__ == "__main__":
    main()
