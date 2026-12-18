"""Download the Met Office UKV wind on height levels at every located wind unit, hour by hour,
for the power models on UKV wind (`ukwind.energy.ukv_power`).

Reads: Microsoft Planetary Computer (`met-office-uk-deterministic-height`, no key) and
    `data/processed/wind_sites.parquet`
Writes: `data/raw/power/ukv/<YYYYMMDD>.parquet` (`power.raw_dir`), one file per day
Run: python -m ukwind.energy.ukv_download [--month 2025-07]   (the year of `power.year`;
    a year is about 0.8 TB to fetch and keeps about 0.3 GB; a month takes 15-20 min on the
    cluster)

- **Source.** UKV (2 km) runs every hour; the archive keeps two files per run and lead time
  with the wind speed and the direction it blows from on 33 heights above the ground (5 m to
  6 km), on a 2 km Lambert azimuthal equal-area grid of 1042 x 970 cells. Each hour takes the
  T+0 files of the run at that hour, else the T+1 files of the run before (`lead_h`), as
  `ukwind.hub.download` does. Hours with neither are left out.
- **Heights.** `power.ukv_heights`, from 10 m to 300 m: the 10 and 100 m winds the ERA5 power
  inputs have, and the profile through every hub (median 65 m onshore, 96 m offshore, at most
  151 m) and rotor tip.
- **Sampling.** The wind components (u eastward, v northward, from the speed and the
  direction) are interpolated bilinearly in the grid's x and y to each unit's position, as
  `ukwind.energy.build` interpolates the ERA5 components. A unit's position is the one
  `sites.read()` gives (the EMODnet outline centre offshore, the REPD site onshore), so every
  located unit is sampled, modelled or not.
- **Days.** A day's file is written once all of its hours are done, so a rerun fetches only
  the days not yet written. Delete a day's file to fetch it again.
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ukwind import files, paths
from ukwind.data import sites
from ukwind.hub import download as hub_download


LOGGER = logging.getLogger(__name__)
CONFIG = paths.config("power")
RAW_DIR = paths.resolve(CONFIG["raw_dir"]) / "ukv"
HEIGHTS_M = [float(height) for height in CONFIG["ukv_heights"]]
FILE_URL = (
    "https://ukmoeuwest.blob.core.windows.net/deterministic/uk/height/"
    "{run:%Y%m%dT%H%MZ}/{valid:%Y%m%dT%H%MZ}-PT{lead:04d}H00M-{field}_on_height_levels.nc"
)
# The archive's file name for each field, and the variable inside it
FIELDS = {"wind_speed": "wind_speed", "wind_direction": "wind_from_direction"}
LEADS_H = (0, 1)
TIMEOUT_S = 120
RETRIES = 4
WORKERS = 8


def output(day: pd.Timestamp) -> Path:
    """The file of one day."""
    return RAW_DIR / f"{day:%Y%m%d}.parquet"


def located_units() -> pd.DataFrame:
    """Every unit of `sites.read()` with a position: `lat` and `lon`, indexed by its code."""
    units = sites.read().dropna(subset=["lat", "lon"])
    return units[["lat", "lon"]].rename_axis("unit")


class _Sampler:
    """Fetches an hour's two files and samples them at the units (bilinear in x and y)."""

    def __init__(self, units: pd.DataFrame) -> None:
        self.units = units
        self.token = hub_download._Token()
        # The netCDF-C library is not thread-safe
        self.parse_lock = threading.Lock()
        self.local = threading.local()
        self.corners = None

    def _session(self) -> requests.Session:
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        return self.local.session

    def _get(self, url: str) -> bytes | None:
        """The file's bytes, or None if the archive has no such file."""
        for attempt in range(RETRIES + 1):
            try:
                reply = self._session().get(f"{url}?{self.token.get()}", timeout=TIMEOUT_S)
                if reply.status_code == 404:
                    return None
                reply.raise_for_status()
                return reply.content
            except requests.RequestException as error:
                if attempt == RETRIES:
                    raise
                LOGGER.debug("retrying %s: %s", url, error)
                time.sleep(2.0**attempt)
        return None

    def fetch(self, valid: pd.Timestamp) -> tuple[dict[str, bytes], int] | None:
        """Both files of the hour `valid` and their lead time: T+0, else T+1 of the run
        before; None where the archive has neither.
        """
        for lead in LEADS_H:
            run = valid - pd.Timedelta(hours=lead)
            contents = {}
            for field in FIELDS:
                url = FILE_URL.format(run=run, valid=valid, lead=lead, field=field)
                content = self._get(url)
                if content is None:
                    break
                contents[field] = content
            if len(contents) == len(FIELDS):
                return contents, lead
        return None

    def _set_corners(self, ds) -> None:
        """The four grid cells around each unit and their bilinear weights, from the grid of
        the first file (every file has the same one).
        """
        from pyproj import CRS, Transformer

        x = np.asarray(ds["projection_x_coordinate"][:], dtype=float)
        y = np.asarray(ds["projection_y_coordinate"][:], dtype=float)
        crs = CRS.from_cf(ds["lambert_azimuthal_equal_area"].__dict__)
        to_grid = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        unit_x, unit_y = to_grid.transform(self.units.lon.to_numpy(), self.units.lat.to_numpy())
        # Both axes are regular and increasing
        column = (unit_x - x[0]) / (x[1] - x[0])
        row = (unit_y - y[0]) / (y[1] - y[0])
        inside = (column >= 0) & (column < len(x) - 1) & (row >= 0) & (row < len(y) - 1)
        if not inside.all():
            outside = self.units.index[~inside].tolist()
            raise ValueError(f"Units outside the UKV height-level grid: {outside}")
        left = np.floor(column).astype(int)
        bottom = np.floor(row).astype(int)
        across = column - left
        up = row - bottom
        self.corners = [
            (bottom, left, (1 - across) * (1 - up)),
            (bottom, left + 1, across * (1 - up)),
            (bottom + 1, left, (1 - across) * up),
            (bottom + 1, left + 1, across * up),
        ]

    def sample(self, contents: dict[str, bytes]) -> tuple[np.ndarray, np.ndarray]:
        """(heights, units) u and v [m/s] at the units."""
        import netCDF4

        fields = {}
        with self.parse_lock:
            for field, variable in FIELDS.items():
                with netCDF4.Dataset("ukv.nc", memory=contents[field]) as ds:
                    if self.corners is None:
                        self._set_corners(ds)
                    heights = np.asarray(ds["height"][:], dtype=float)
                    index = [int(np.flatnonzero(np.isclose(heights, h))[0]) for h in HEIGHTS_M]
                    values = np.ma.filled(ds[variable][index], np.nan)
                    fields[field] = values.astype(np.float32)
        radians = np.radians(fields["wind_direction"])
        # The direction is where the wind blows from
        u_grid = -fields["wind_speed"] * np.sin(radians)
        v_grid = -fields["wind_speed"] * np.cos(radians)
        u = sum(weight * u_grid[:, row, column] for row, column, weight in self.corners)
        v = sum(weight * v_grid[:, row, column] for row, column, weight in self.corners)
        return u, v


def _day(sampler: _Sampler, day: pd.Timestamp, pool: ThreadPoolExecutor) -> pd.DataFrame:
    """One row per unit and hour of `day` that the archive has: `unit`, `time` (naive UTC),
    `lead_h`, and `u_<height>` and `v_<height>` [m/s] for every height of `HEIGHTS_M`.
    """
    hours = pd.date_range(day, periods=24, freq="h")

    def one(valid: pd.Timestamp) -> pd.DataFrame | None:
        got = sampler.fetch(valid)
        if got is None:
            return None
        contents, lead = got
        u, v = sampler.sample(contents)
        columns = {"unit": sampler.units.index.to_numpy(), "time": valid, "lead_h": lead}
        for position, height in enumerate(HEIGHTS_M):
            columns[f"u_{height:g}"] = u[position]
            columns[f"v_{height:g}"] = v[position]
        return pd.DataFrame(columns)

    frames = [frame for frame in pool.map(one, hours) if frame is not None]
    missing = len(hours) - len(frames)
    if missing:
        print(f"{day:%Y-%m-%d}: {missing} hours missing from the archive", flush=True)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def download(days: pd.DatetimeIndex, workers: int = WORKERS) -> None:
    """Fetch and sample every day of `days` whose file is not there yet."""
    todo = [day for day in days if not output(day).exists()]
    print(f"UKV height levels: {len(todo)} of {len(days)} days to fetch", flush=True)
    if not todo:
        return
    sampler = _Sampler(located_units())
    started = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        for done, day in enumerate(todo, 1):
            frame = _day(sampler, day, pool)
            if frame.empty:
                continue
            files.write_parquet(frame, output(day))
            minutes = (time.perf_counter() - started) / 60
            print(f"{day:%Y-%m-%d}: {done}/{len(todo)} days, {minutes:.1f} min", flush=True)


def days_of(year: int, month: str | None = None) -> pd.DatetimeIndex:
    """Every day of `year`, or of `month` (YYYY-MM)."""
    if month:
        start = pd.Timestamp(f"{month}-01")
        return pd.date_range(start, start + pd.offsets.MonthEnd(0), freq="D")
    return pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")


def load(year: int = CONFIG["year"], units: list[str] | None = None) -> pd.DataFrame:
    """The table `python -m ukwind.energy.ukv_download` wrote for `year`: one row per unit
    and hour, with `unit`, `time` (naive UTC), `lead_h` and `u_<height>`, `v_<height>` [m/s];
    only `units` if given.
    """
    paths_of_year = sorted(RAW_DIR.glob(f"{year}????.parquet"))
    if not paths_of_year:
        raise FileNotFoundError(
            f"No UKV files for {year} in {RAW_DIR}: run python -m ukwind.energy.ukv_download",
        )
    frames = []
    for path in paths_of_year:
        frame = pd.read_parquet(path)
        if units is not None:
            frame = frame[frame.unit.isin(units)]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--year", type=int, default=CONFIG["year"])
    parser.add_argument("--month", help="YYYY-MM: only this month (default: the whole year)")
    parser.add_argument("--workers", type=int, default=WORKERS, help="hours fetched at once")
    args = parser.parse_args()
    download(days_of(args.year, args.month), args.workers)


if __name__ == "__main__":
    main()
