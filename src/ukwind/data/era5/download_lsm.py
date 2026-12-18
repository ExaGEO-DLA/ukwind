"""Download the ERA5 land-sea mask (time-invariant) for the UK domain.

Reads: the Copernicus Climate Data Store (needs `~/.cdsapirc`)
Writes: `data/raw/era5_lsm/era5_land_sea_mask.grib` (`era5.lsm_path`)
Run: python -m ukwind.data.era5.download_lsm

The output sits outside the ERA5 wind raw directory on purpose: convert.py globs
every GRIB file there and would try to merge it with the wind.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cdsapi

from ukwind import files, paths
from ukwind.data.era5.download import CONFIG, DATASET


DEFAULT_OUTPUT = paths.resolve(CONFIG["lsm_path"])

REQUEST = {
    "product_type": ["reanalysis"],
    "variable": ["land_sea_mask"],
    # The mask is invariant, so a single timestamp is enough.
    "year": ["2002"],
    "month": ["01"],
    "day": ["01"],
    "time": ["00:00"],
    "data_format": "grib",
    "download_format": "unarchived",
    "area": CONFIG["area"],
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    temporary = files.temporary(args.output)
    cdsapi.Client().retrieve(DATASET, REQUEST).download(str(temporary))
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
