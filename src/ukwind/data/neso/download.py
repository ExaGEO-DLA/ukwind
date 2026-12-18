"""Download NESO's per-unit wind datasets, one parquet file per published resource.

Reads: the NESO data portal
Writes: `data/raw/neso/` (`neso.raw_dir`)
Run: python -m ukwind.data.neso.download [--datasets ...]

The NESO data portal (`neso.api`) is a public CKAN site and needs no key. Its units are the
same BM units as Elexon's, under the system operator's id (`HOWAO-1`, Elexon's
`nationalGridBmUnit`), here `Generator_Name`.

- `wind_forecast`: NESO's day-ahead forecast per wind unit and half hour [MW], one resource
  per year from 2018 plus the latest run (`latest.parquet`). Each row also has the unit's
  name, region and capacity on that day, which is the only dated capacity there is.
- `wind_boa`: how far each wind unit was instructed down, per half hour [MW, negative],
  one resource per financial year from 2018/19.

Files keep the portal's field names, with times as naive UTC. Rows are read in pages keyed on
the row id, because whole-file downloads of the large resources stall. A resource is skipped
when the file on disk already has as many rows as the portal.

After the forecasts, `wind_units.parquet` is rebuilt: one row per unit with its latest name,
region and capacity, and the first and last half hour it was forecast.

    python -m ukwind.data.neso.download                       # every dataset in neso.datasets
    python -m ukwind.data.neso.download --datasets wind_boa
"""

from __future__ import annotations

import argparse
import re
import time

import pandas as pd
import pyarrow.parquet as pq

from ukwind import files, paths
from ukwind.data import http


CONFIG = paths.config("neso")
RAW_DIR = paths.resolve(CONFIG["raw_dir"])
UNITS_PATH = RAW_DIR / "wind_units.parquet"
TIMEOUT = (10, 90)   # a page of 100,000 rows takes a few seconds to prepare


def action(name: str, **params: str | int) -> dict:
    """Call one CKAN action and return its result."""
    return http.get(f"{CONFIG['api']}/{name}", params, timeout=TIMEOUT).json()["result"]


def resources(dataset: str) -> dict[str, str]:
    """The resources of `dataset` to download, as file stem -> resource id.

    The stem is the year in the resource's name (`2024`, `2023-24`), or `latest`. Of the
    forecast package only the per-unit resources are kept.
    """
    found = {}
    for resource in action("package_show", id=CONFIG["datasets"][dataset])["resources"]:
        name = resource["name"]
        if dataset == "wind_forecast" and "BMU" not in name:
            continue
        year = re.search(r"(\d{4})(?:/(\d{2}))?$", name.strip())
        stem = "-".join(part for part in year.groups() if part) if year else "latest"
        found[stem] = resource["id"]
    return dict(sorted(found.items()))


def fetch(resource_id: str) -> pd.DataFrame:
    """Return every row of one resource, read in pages ordered by row id."""
    info = action("datastore_search", resource_id=resource_id, limit=0)
    fields = [f["id"] for f in info["fields"] if not f["id"].startswith("_")]
    columns = ", ".join(f'"{name}"' for name in ["_id"] + fields)
    pages, last = [], 0
    while True:
        sql = (
            f'SELECT {columns} FROM "{resource_id}" WHERE "_id" > {last} '
            f'ORDER BY "_id" LIMIT {CONFIG["page_rows"]}'
        )
        records = action("datastore_search_sql", sql=sql)["records"]
        if not records:
            break
        pages.append(pd.DataFrame.from_records(records))
        last = records[-1]["_id"]
        time.sleep(0.5)
    if not pages:
        return pd.DataFrame(columns=fields)
    frame = pd.concat(pages, ignore_index=True).drop(columns="_id")
    for column in frame.columns:
        if column in ("Datetime", "Timestamp", "Date"):
            frame[column] = pd.to_datetime(frame[column]).astype("datetime64[s]")
        elif column in ("Capacity", "Wind_Forecast", "BOA_Volume"):
            frame[column] = pd.to_numeric(frame[column]).astype("float32")
        elif frame[column].dtype.kind not in "biuf":
            frame[column] = frame[column].astype("string")
    return frame


def build_units() -> pd.DataFrame:
    """Write `UNITS_PATH`: each forecast unit's latest name, region and capacity, and its first and
    last half hour.
    """
    columns = ["Generator_Name", "Generator_Full_Name", "Region", "Capacity", "Datetime"]
    parts = []
    for path in sorted((RAW_DIR / "wind_forecast").glob("*.parquet")):
        frame = pq.read_table(path, columns=columns).to_pandas().sort_values("Datetime")
        per_unit = frame.groupby("Generator_Name").agg(
            name=("Generator_Full_Name", "last"),
            region=("Region", "last"),
            capacity=("Capacity", "last"),
            capacity_max=("Capacity", "max"),
            first=("Datetime", "first"),
            last=("Datetime", "last"),
        )
        parts.append(per_unit)
    if not parts:
        raise FileNotFoundError(f"No forecast files in {RAW_DIR / 'wind_forecast'}")
    every = pd.concat(parts).rename_axis("unit").reset_index().sort_values("last")
    units = every.groupby("unit").agg(
        name=("name", "last"),
        region=("region", "last"),
        capacity=("capacity", "last"),
        capacity_max=("capacity_max", "max"),
        first=("first", "min"),
        last=("last", "max"),
    )
    files.write_parquet(units.reset_index(), UNITS_PATH)
    return units


def run(datasets: list[str], overwrite: bool = False) -> None:
    for dataset in datasets:
        for stem, resource_id in resources(dataset).items():
            path = RAW_DIR / dataset / f"{stem}.parquet"
            total = action("datastore_search", resource_id=resource_id, limit=0)["total"]
            reusable = path.exists() and not overwrite and stem != "latest"
            if reusable and pq.ParquetFile(path).metadata.num_rows == total:
                continue
            started = time.perf_counter()
            frame = fetch(resource_id)
            files.write_parquet(frame, path)
            print(
                f"{dataset} {stem}: {len(frame):,} rows ({time.perf_counter() - started:.0f} s)",
                flush=True,
            )
    if "wind_forecast" in datasets:
        units = build_units()
        in_latest_run = (units["last"] == units["last"].max()).sum()
        print(
            f"Wind units: {len(units)} ever forecast, {in_latest_run} in the latest run "
            f"-> {UNITS_PATH}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=list(CONFIG["datasets"]), help="default: all",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="fetch resources that are already complete on disk",
    )
    args = parser.parse_args()
    run(args.datasets or list(CONFIG["datasets"]), args.overwrite)


if __name__ == "__main__":
    main()
