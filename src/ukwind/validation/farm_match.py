"""Sample UKV and ERA5 10 m wind at every located wind farm, hour by hour, for one year.

Reads: `data/raw/ukv/` (`ukv.raw_dir`), `data/processed/era5_wind_ts.zarr` and
`data/processed/wind_sites.parquet`
Writes: `data/processed/farm_wind.parquet` (`farm_wind.output_path`)
Run: python -m ukwind.validation.farm_match [--year 2025]

One row per farm and hour, to set a farm's metered output against the wind there
(`ukwind.data.elexon.summary.with_wind`):

- `era5_ws10`, `era5_wdir10`: ERA5 at the nearest 0.25° cell, every hour of the year.
- `ukv_ws10`, `ukv_wdir10`, `ukv_lead_h`: UKV at the nearest 2 km cell, from the run with the
  shortest lead time up to `ukv.max_lead` (as in `ukv_match`). Missing where the UKV archive
  has no run.

A farm's position is the one `sites.read()` gives every unit of it: the EMODnet outline
centre offshore, the REPD site onshore. Farms without a position are left out. The wind is
at 10 m, not hub height. Rebuilt from scratch on every call (a few minutes).
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import xarray as xr
from tqdm import tqdm

from ukwind import files, paths
from ukwind.data import sites
from ukwind.data.ukv import grid
from ukwind.validation import match, ukv_match


LOGGER = logging.getLogger(__name__)
COLUMNS = ["farm", "time", "era5_ws10", "era5_wdir10", "ukv_ws10", "ukv_wdir10", "ukv_lead_h"]


def farms() -> pd.DataFrame:
    """One row per located farm: `farm`, `lat`, `lon`, `offshore` and its nearest UKV cell."""
    located = sites.read().dropna(subset=["lat", "lon"])
    frame = located.groupby("farm", as_index=False).agg(
        lat=("lat", "first"), lon=("lon", "first"), offshore=("offshore", "first"),
    )
    row, col, inside = grid.cells(frame["lat"].to_numpy(), frame["lon"].to_numpy())
    if not inside.all():
        LOGGER.warning("Outside the UKV grid: %s", ", ".join(frame["farm"][~inside]))
    return frame.assign(ukv_row=row, ukv_col=col, ukv_inside=inside)


def era5_at_farms(located: pd.DataFrame, year: int) -> pd.DataFrame:
    """ERA5 10 m speed and direction at each farm's nearest cell, for every hour of `year`."""
    store = paths.resolve(paths.config("era5")["timeseries_store"])
    # Opened lazily: each farm reads only its own cell from the per-cell store (as match.py)
    ds = xr.open_zarr(store, chunks=None, consolidated=False)[["u10", "v10"]]
    ds = ds.sel({match._era5_time_name(ds): slice(str(year), str(year))})
    parts = []
    for farm in tqdm(located.itertuples(), total=len(located), desc="ERA5 at farms", unit="farm"):
        if not match._inside_grid(ds, farm.lat, farm.lon):
            LOGGER.warning("%s is outside the ERA5 grid", farm.farm)
            continue
        point = match._interpolate_station(ds, farm.lat, farm.lon, "nearest")
        parts.append(point.assign(farm=farm.farm))
    era5 = pd.concat(parts, ignore_index=True)
    names = {
        "timestamp": "time",
        "era5_wind_speed_m_s": "era5_ws10",
        "era5_wind_direction": "era5_wdir10",
    }
    return era5.rename(columns=names)[["farm", "time", "era5_ws10", "era5_wdir10"]]


def ukv_at_farms(located: pd.DataFrame, year: int, max_lead: int) -> pd.DataFrame:
    """UKV 10 m speed and direction at each farm's nearest cell, one run per hour of `year`."""
    raw_dir = paths.resolve(paths.config("ukv")["raw_dir"])
    cells = located[located["ukv_inside"]]
    start, end = datetime(year, 1, 1), datetime(year + 1, 1, 1)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ukv_at_farms.parquet"
        ukv_match.extract(raw_dir, path, cells, "farm", start, end)
        ukv = pd.read_parquet(path)
    ukv = ukv_match.freshest(ukv, "farm", max_lead)
    names = {
        "timestamp": "time",
        "ukv_wind_speed_m_s": "ukv_ws10",
        "ukv_wind_direction": "ukv_wdir10",
        "lead_h": "ukv_lead_h",
    }
    return ukv.rename(columns=names)[["farm", "time", "ukv_ws10", "ukv_wdir10", "ukv_lead_h"]]


def build(year: int | None = None) -> Path:
    """Write farm_wind.parquet for `year` (default `farm_wind.year`); returns its path."""
    config = paths.config("farm_wind")
    year = year or int(config["year"])
    output_path = paths.resolve(config["output_path"])
    located = farms()
    LOGGER.info("Sampling %d located farms over %d", len(located), year)
    era5 = era5_at_farms(located, year)
    ukv = ukv_at_farms(located, year, int(paths.config("ukv")["max_lead"]))
    frame = era5.merge(ukv, on=["farm", "time"], how="left", validate="one_to_one")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    files.write_parquet(frame[COLUMNS], output_path)
    ukv_share = frame["ukv_ws10"].notna().mean()
    LOGGER.info("Wrote %d farm-hours (UKV for %.1f%%) to %s", len(frame), 100 * ukv_share,
                output_path)
    return output_path


def load() -> pd.DataFrame:
    """farm_wind.parquet: ERA5 and UKV 10 m wind per farm and hour."""
    return pd.read_parquet(paths.resolve(paths.config("farm_wind")["output_path"]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--year", type=int, help="default: farm_wind.year")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(message)s")
    build(args.year)


if __name__ == "__main__":
    main()
