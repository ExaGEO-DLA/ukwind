"""Download Elexon Insights data for the GB wind BM units, one parquet file per dataset and month.

Reads: the Elexon Insights API
Writes: `data/raw/elexon/` (`elexon.raw_dir`)
Run: python -m ukwind.data.elexon.download [--datasets ...] [--start YYYY-MM] [--end YYYY-MM]

The API (`elexon.api`) is public and needs no key. Each run refreshes the BM unit reference
list (`elexon.raw_dir/bm_units.parquet`, every fuel type), then fetches the datasets for
the units whose `fuelType` is `elexon.fuel_type` into `<DATASET>/<YYYY-MM>.parquet`:

- `B1610`: metered generation per BM unit and half hour [MWh]. The dataset behind any
  per-farm power validation. From 2019, about 7 days behind real time.
- `PN`: Physical Notifications, the output each unit told the system operator to expect [MW].
- `MELS`: Maximum Export Limit, what each unit said it could export [MW].
- `BOALF`: Bid-Offer Acceptances, the operator's instructions (for wind, mostly curtailment) [MW].
- `FUELHH`: GB half-hourly generation of the fuel type as a whole [MW], not per unit.

Files keep the API's field names, with times as naive UTC and one added column, `startTime`,
the start of the half hour or of the segment the row covers. A month whose file exists is
skipped, unless the file was written within `elexon.settle_days` of the month's end (the
month was still filling). B1610 values are revised by later settlement runs for about 14
months; `--overwrite` fetches them again.

    python -m ukwind.data.elexon.download          # elexon.datasets, elexon.start to now
    python -m ukwind.data.elexon.download --datasets PN BOALF --start 2025-07 --end 2025-07
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ukwind import files, paths
from ukwind.data import http


CONFIG = paths.config("elexon")
RAW_DIR = paths.resolve(CONFIG["raw_dir"])
UNITS_PATH = RAW_DIR / "bm_units.parquet"
UNIT_NUMBERS = [
    "demandCapacity", "generationCapacity", "transmissionLossFactor",
    "workingDayCreditAssessmentImportCapability", "nonWorkingDayCreditAssessmentImportCapability",
    "workingDayCreditAssessmentExportCapability", "nonWorkingDayCreditAssessmentExportCapability",
]


@dataclass(frozen=True)
class Dataset:
    """How one dataset is requested and which field dates its rows."""

    path: str                               # under the API root
    time: str                               # field that `startTime` is taken from
    offset: pd.Timedelta = pd.Timedelta(0)  # added to `time` to get the start
    window: tuple[str, str] = ("from", "to")   # query parameters of the time window
    # The window is in settlement dates (local time), not instants
    dates: bool = False
    by_unit: bool = True                    # filtered by bmUnit; else by fuelType
    keys: list[str] = field(default_factory=list)   # sort order within a month


DATASETS = {
    "B1610": Dataset(
        "/datasets/B1610/stream",
        "halfHourEndTime",
        offset=pd.Timedelta(minutes=-30),
        keys=["bmUnit"],
    ),
    "PN": Dataset("/datasets/PN/stream", "timeFrom", keys=["bmUnit"]),
    "MELS": Dataset("/datasets/MELS/stream", "timeFrom", keys=["bmUnit"]),
    "BOALF": Dataset("/datasets/BOALF/stream", "timeFrom", keys=["bmUnit", "acceptanceNumber"]),
    "FUELHH": Dataset(
        "/datasets/FUELHH/stream",
        "startTime",
        window=("settlementDateFrom", "settlementDateTo"),
        dates=True,
        by_unit=False,
    ),
}

def get(path: str, params: list[tuple[str, str]] | None = None) -> list | dict:
    """GET `path` under the API root as JSON (`ukwind.data.http.get` retries stalled requests)."""
    return http.get(CONFIG["api"] + path, params).json()


def fetch_units() -> pd.DataFrame:
    """Download the BM unit reference list (every fuel type) and write it to `UNITS_PATH`."""
    units = pd.DataFrame(get("/reference/bmunits/all"))
    units[UNIT_NUMBERS] = units[UNIT_NUMBERS].apply(pd.to_numeric)
    units = units.drop_duplicates(["nationalGridBmUnit", "elexonBmUnit"]).reset_index(drop=True)
    files.write_parquet(units, UNITS_PATH)
    return units


def _tidy(rows: list[dict], dataset: Dataset) -> pd.DataFrame:
    """API rows as a frame: times as naive UTC, text as strings (so every month has one schema)."""
    frame = pd.DataFrame(rows).drop(columns="dataset", errors="ignore")
    for column in frame.columns:
        if column.lower().endswith("time") or column in ("timeFrom", "timeTo", "settlementDate"):
            naive_utc = pd.to_datetime(frame[column], utc=True).dt.tz_localize(None)
            frame[column] = naive_utc.astype("datetime64[s]")
        elif frame[column].dtype.kind not in "biuf":
            frame[column] = frame[column].astype("string")
    start = (frame[dataset.time] + dataset.offset).astype("datetime64[s]")
    return frame.drop(columns="startTime", errors="ignore").assign(startTime=start)


def fetch_month(
    name: str,
    month: pd.Period,
    units: list[str],
    workers: int | None = None,
) -> pd.DataFrame:
    """Return the rows of dataset `name` that start in `month` (UTC), for `units`."""
    dataset = DATASETS[name]
    first, last = month.start_time, (month + 1).start_time
    if dataset.dates:   # settlement dates are local days, so ask for a day more on each side
        window = [
            (dataset.window[0], f"{first - pd.Timedelta(days=1):%Y-%m-%d}"),
            (dataset.window[1], f"{last:%Y-%m-%d}"),
        ]
    else:
        window = [
            (dataset.window[0], f"{first:%Y-%m-%dT%H:%MZ}"),
            (dataset.window[1], f"{last:%Y-%m-%dT%H:%MZ}"),
        ]
    if dataset.by_unit:
        size = CONFIG["units_per_request"]
        requests_ = [
            window + [("bmUnit", unit) for unit in units[i:i + size]]
            for i in range(0, len(units), size)
        ]
    else:
        requests_ = [window + [("fuelType", CONFIG["fuel_type"])]]
    with ThreadPoolExecutor(workers or CONFIG["workers"]) as pool:
        rows = [
            row
            for chunk in pool.map(lambda params: get(dataset.path, params), requests_)
            for row in chunk
        ]
    if not rows:
        return pd.DataFrame()
    frame = _tidy(rows, dataset)
    frame = frame[(frame.startTime >= first) & (frame.startTime < last)].drop_duplicates()
    return frame.sort_values(dataset.keys + ["startTime"]).reset_index(drop=True)


def month_path(name: str, month: pd.Period) -> Path:
    return RAW_DIR / name / f"{month}.parquet"


def _settled(path: Path, month: pd.Period) -> bool:
    """Whether `path` was written late enough after `month` for the month to be complete."""
    written = pd.Timestamp(path.stat().st_mtime, unit="s")
    return written >= (month + 1).start_time + pd.Timedelta(days=CONFIG["settle_days"])


def run(names: list[str], start: str | None = None, end: str | None = None, overwrite: bool = False,
        workers: int | None = None) -> None:
    units = fetch_units()
    wanted = units[(units.fuelType == CONFIG["fuel_type"]) & units.elexonBmUnit.notna()]
    ids = sorted(wanted.elexonBmUnit.unique())
    print(
        f"BM units: {len(units):,} in the reference list, "
        f"{len(ids)} {CONFIG['fuel_type']} with an Elexon id -> {UNITS_PATH}",
        flush=True,
    )
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    months = pd.period_range(start or CONFIG["start"], end or now.to_period("M"), freq="M")
    for name in names:
        for month in months:
            path = month_path(name, month)
            if path.exists() and not overwrite and _settled(path, month):
                continue
            started = time.perf_counter()
            frame = fetch_month(name, month, ids, workers)
            if frame.empty:
                print(f"{name} {month}: no data", flush=True)
                continue
            files.write_parquet(frame, path)
            print(f"{name} {month}: {len(frame):,} rows to {frame.startTime.max():%Y-%m-%d %H:%M} "
                  f"({time.perf_counter() - started:.0f} s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=list(DATASETS), help="default: elexon.datasets",
    )
    parser.add_argument("--start", help="first month, YYYY-MM (default: elexon.start)")
    parser.add_argument("--end", help="last month, YYYY-MM (default: this month)")
    parser.add_argument(
        "--overwrite", action="store_true", help="fetch months that are already on disk",
    )
    parser.add_argument("--workers", type=int, help="parallel requests (default: elexon.workers)")
    args = parser.parse_args()
    run(args.datasets or CONFIG["datasets"], args.start, args.end, args.overwrite, args.workers)


if __name__ == "__main__":
    main()
