"""Download ERA5 hourly 10 m wind components for the UK domain from the CDS.

Reads: the Copernicus Climate Data Store (needs `~/.cdsapirc`)
Writes: `data/raw/era5/wind_<start>_<end>.grib` (`era5.raw_dir`)
Run: python -m ukwind.data.era5.download --start-year 2016 --end-year 2025

`convert` reads the years back from the file name for its --start-year/--end-year.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cdsapi

from ukwind import files, paths


CONFIG = paths.config("era5")
OUTPUT_DIR = paths.resolve(CONFIG["raw_dir"])
DATASET = "reanalysis-era5-single-levels"


def request(years: list[int]) -> dict:
    return {
        "product_type": ["reanalysis"],
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
        "year": [str(year) for year in years],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "day": [f"{day:02d}" for day in range(1, 32)],
        "time": [f"{hour:02d}:00" for hour in range(24)],
        "data_format": "grib",
        "download_format": "unarchived",
        "area": CONFIG["area"],
    }


def download(start_year: int, end_year: int, output_dir: Path = OUTPUT_DIR) -> Path:
    output = output_dir / f"wind_{start_year}_{end_year}.grib"
    years = list(range(start_year, end_year + 1))
    # Through a .tmp file, which `convert` does not glob: a cut-short download must not be read
    temporary = files.temporary(output)
    cdsapi.Client().retrieve(DATASET, request(years)).download(str(temporary))
    temporary.replace(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--start-year", type=int, required=True)
    parser.add_argument("--end-year", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    print(f"Wrote {download(args.start_year, args.end_year, args.output_dir)}")


if __name__ == "__main__":
    main()
