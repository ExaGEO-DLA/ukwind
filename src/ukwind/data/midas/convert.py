"""Convert the MIDAS Open hourly wind CSVs into one Parquet dataset.

Reads: the MIDAS CSVs in `data/raw/midas/` (`midas.input_dir`)
Writes: `data/processed/midas_wind.parquet` (`midas.output_path`)
Run: python -m ukwind.data.midas.convert [--workers N]

Each station is cached in `midas_wind.parquet.parts/` and read again only when one of its
CSVs is newer than its part, so a rerun after a new download reads just the stations it touched.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from ukwind import paths
from ukwind.files import is_current, read_parquet_compact


METADATA_FILENAME = "midas-open_uk-hourly-weather-obs_dv-202607_station-metadata.csv"
KNOT_UNIT_CODES = {3, 4, 6}
M_S_UNIT_CODES = {0, 1}


def _data_header(path: Path) -> tuple[list[str], int]:
    """Return the BADC-CSV data columns and the first data row line number."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle)
        for line_number, row in enumerate(rows):
            if row and row[0].strip().lower() == "data":
                header = next(rows, [])
                if not header:
                    raise ValueError(f"BADC-CSV data header is missing: {path}")
                return [column.strip() for column in header], line_number + 3
    raise ValueError(f"BADC-CSV data marker is missing: {path}")


def _read_observations(path: Path, columns: dict[str, str]) -> pd.DataFrame:
    header, data_start = _data_header(path)
    required = [
        columns["timestamp"],
        columns["station_id"],
        columns["wind_speed"],
        columns["wind_direction"],
    ]
    missing = set(required) - set(header)
    if missing:
        raise ValueError(f"{path} is missing configured columns: {sorted(missing)}")

    keep = set(required)
    if columns.get("speed_unit"):
        keep.add(columns["speed_unit"])
    for key in ("quality", "version"):
        if columns.get(key):
            keep.add(columns[key])
    usecols = [column for column in header if column in keep]
    return pd.read_csv(
        path,
        skiprows=data_start - 1,
        names=header,
        header=None,
        usecols=usecols,
        na_values=["NA", "", "-99.9", "-999"],
        low_memory=False,
    )


def _observation_files(input_dir: Path) -> list[Path]:
    # File names are unique per station, QC version and year, so a name seen twice is a
    # second copy of the same file (e.g. a mirrored badc/ tree) and is read only once.
    # Shallowest path first, so the main tree wins over a deeper mirror.
    files: dict[str, Path] = {}
    found = tqdm(
        input_dir.rglob("*.csv"), desc="Finding MIDAS CSVs", unit="file", dynamic_ncols=True,
    )
    for path in sorted(found, key=lambda path: (len(path.parts), path)):
        if path.name != METADATA_FILENAME and "capability" not in path.name:
            files.setdefault(path.name, path)
    return sorted(files.values())


def _station_id(path: Path) -> str:
    return path.parent.parent.name.split("_", 1)[0].zfill(5)


def _read_metadata(path: Path, metadata_columns: dict[str, str]) -> pd.DataFrame:
    header, data_start = _data_header(path)
    source_columns = list(metadata_columns.values())
    missing = set(source_columns) - set(header)
    if missing:
        raise ValueError(f"{path} is missing configured metadata columns: {sorted(missing)}")

    metadata = pd.read_csv(
        path,
        skiprows=data_start - 1,
        names=header,
        header=None,
        usecols=source_columns,
        na_values=["NA", ""],
        dtype={metadata_columns["station_id"]: "string"},
    )
    rename = {
        source: ("src_id" if target == "station_id" else target)
        for target, source in metadata_columns.items()
    }
    metadata = metadata.rename(columns=rename).drop_duplicates("src_id")
    metadata["start_date"] = pd.to_datetime(
        metadata["start_date"].astype("Int64").astype("string"), format="%Y", errors="coerce"
    )
    metadata["end_date"] = pd.to_datetime(
        metadata["end_date"].astype("Int64").astype("string"), format="%Y", errors="coerce"
    ) + pd.offsets.YearEnd(0)
    return metadata


def _normalise_observations(
    observations: pd.DataFrame,
    columns: dict[str, str],
) -> pd.DataFrame:
    rename = {
        columns["timestamp"]: "timestamp",
        columns["station_id"]: "src_id",
        columns["wind_speed"]: "wind_speed_raw",
        columns["wind_direction"]: "wind_direction",
    }
    if columns.get("speed_unit") in observations:
        rename[columns["speed_unit"]] = "wind_speed_unit_id"
    for key in ("quality", "version"):
        if columns.get(key) in observations:
            rename[columns[key]] = key
    observations = observations.rename(columns=rename)
    observations["timestamp"] = pd.to_datetime(observations["timestamp"], errors="coerce")
    station_ids = pd.to_numeric(observations["src_id"], errors="coerce")
    observations["src_id"] = station_ids.astype("Int64").astype("string").str.zfill(5)
    observations["wind_speed_raw"] = pd.to_numeric(
        observations["wind_speed_raw"], errors="coerce"
    )
    if "wind_speed_unit_id" in observations:
        # Compare numerically: the column is read as float64, so string matching on "4"
        # misses "4.0".
        unit_codes = pd.to_numeric(observations["wind_speed_unit_id"], errors="coerce")
        unknown_codes = set(unit_codes.dropna().unique()) - KNOT_UNIT_CODES - M_S_UNIT_CODES
        if unknown_codes:
            print(
                f"Warning: setting speeds with unit codes {sorted(unknown_codes)} to NaN",
                flush=True,
            )
        # A missing unit code means knots: MIDAS hourly wind_speed is reported in knots.
        knot_mask = unit_codes.isin(KNOT_UNIT_CODES) | unit_codes.isna()
        known_mask = knot_mask | unit_codes.isin(M_S_UNIT_CODES)
    else:
        knot_mask = pd.Series(True, index=observations.index)
        known_mask = pd.Series(True, index=observations.index)
    observations["wind_speed_m_s"] = observations["wind_speed_raw"]
    observations.loc[knot_mask, "wind_speed_m_s"] *= 0.514444
    observations.loc[~known_mask, "wind_speed_m_s"] = float("nan")
    observations["wind_direction"] = pd.to_numeric(observations["wind_direction"], errors="coerce")
    observations.loc[observations["wind_speed_m_s"] == 0, "wind_direction"] = float("nan")
    for name in ("wind_speed_unit_id", "quality", "version"):
        if name in observations:
            observations[name] = pd.to_numeric(observations[name], errors="coerce").astype("Int64")
    return observations.dropna(subset=["timestamp", "src_id"])


def _load_station(
    station_item: tuple[str, list[Path]],
    column_config: dict[str, str],
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    _, station_files = station_item
    station_observations = pd.concat(
        (
            _normalise_observations(_read_observations(path, column_config), column_config)
            for path in station_files
        ),
        ignore_index=True,
    )
    duplicate_mask = station_observations.duplicated(
        ["src_id", "timestamp"], keep="last"
    )
    duplicate_count = int(duplicate_mask.sum())
    station_observations = station_observations.loc[~duplicate_mask]
    result = station_observations.merge(
        metadata, on="src_id", how="left", validate="many_to_one"
    ).sort_values(["src_id", "timestamp"])
    return result, duplicate_count


def _part_path(station_id: str, parts_dir: Path) -> Path:
    return parts_dir / f"{station_id}.parquet"


def convert_midas(
    config_path: Path | None = None,
    input_dir: Path | None = None,
    output_path: Path | None = None,
    workers: int | None = None,
) -> None:
    """Load all configured MIDAS observations and write one Parquet file."""
    config = paths.config("midas", config_path)
    input_dir = input_dir or paths.resolve(config["input_dir"])
    output_path = output_path or paths.resolve(config["output_path"])
    files = _observation_files(input_dir)
    if not files:
        raise FileNotFoundError(f"No MIDAS observation CSVs found in {input_dir}")

    metadata_path = input_dir / config.get("metadata_file", METADATA_FILENAME)
    metadata = _read_metadata(metadata_path, config["metadata_columns"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = output_path.with_suffix(output_path.suffix + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = parts_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    # Duplicates removed per station, so a station read again is not counted twice
    duplicates: dict[str, int] = manifest.get("duplicates", {})

    # Group by station ID, not directory, so every file of a station is de-duplicated together.
    station_groups: dict[str, list[Path]] = {}
    for path in files:
        station_groups.setdefault(_station_id(path), []).append(path)
    # Read QC version 0 before 1 so the duplicate filter (keep="last") prefers QC version 1.
    for station_files in station_groups.values():
        station_files.sort(key=lambda path: (path.parent.name, path.name))

    column_config = config["columns"]
    workers = workers or int(config.get("workers", min(8, (os.cpu_count() or 2) + 4)))
    station_items = sorted(station_groups.items())
    # A station is read again when one of its CSVs is newer than its part (a new download)
    pending_items = [
        item for item in station_items if not is_current(_part_path(item[0], parts_dir), item[1])
    ]
    pending_ids = {station_id for station_id, _ in pending_items}
    completed_rows = sum(
        pq.ParquetFile(_part_path(station_id, parts_dir)).metadata.num_rows
        for station_id, _ in station_items
        if station_id not in pending_ids
    )
    total_rows = completed_rows
    with ThreadPoolExecutor(max_workers=workers) as executor:
        next_station = 0
        pending = {}
        for _ in range(min(workers * 2, len(pending_items))):
            item = pending_items[next_station]
            pending[executor.submit(_load_station, item, column_config, metadata)] = item
            next_station += 1
        with tqdm(
            total=len(station_items),
            initial=len(station_items) - len(pending_items),
            desc="MIDAS stations",
            unit="station",
            dynamic_ncols=True,
        ) as progress:
            progress.set_postfix(rows=total_rows, refresh=False)
            while pending:
                future = next(as_completed(pending))
                item = pending.pop(future)
                if next_station < len(pending_items):
                    next_item = pending_items[next_station]
                    future = executor.submit(_load_station, next_item, column_config, metadata)
                    pending[future] = next_item
                    next_station += 1
                try:
                    result, station_duplicates = future.result()
                except Exception as exc:
                    print(f"Retrying station {item[0]} after error: {exc}", flush=True)
                    result, station_duplicates = _load_station(item, column_config, metadata)
                part_path = _part_path(item[0], parts_dir)
                part_tmp = part_path.with_suffix(".tmp")
                pq.write_table(pa.Table.from_pandas(result, preserve_index=False), part_tmp)
                part_tmp.replace(part_path)
                duplicates[item[0]] = station_duplicates
                total_rows += len(result)
                manifest_path.write_text(json.dumps({"duplicates": duplicates}), encoding="utf-8")
                progress.update(1)
                progress.set_postfix(rows=total_rows, refresh=False)

    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary_path.exists():
        temporary_path.unlink()
    writer: pq.ParquetWriter | None = None
    try:
        # The parts of the stations on disk now, not of ones whose CSVs were removed
        part_paths = [_part_path(station_id, parts_dir) for station_id, _ in station_items]
        for part_path in tqdm(
            part_paths, desc="Writing Parquet", unit="station", dynamic_ncols=True,
        ):
            table = pq.read_table(part_path)
            if writer is None:
                writer = pq.ParquetWriter(temporary_path, table.schema)
            else:
                table = table.cast(writer.schema)
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    temporary_path.replace(output_path)
    print(f"Read {len(files)} observation files across {len(station_groups)} stations")
    print(f"Duplicate timestamps per station removed: {sum(duplicates.values())}")
    print(f"Wrote {total_rows} rows to {output_path}")


LOAD_COLUMNS = (
    "timestamp", "src_id", "station_name", "latitude", "longitude", "height",
    "wind_speed_m_s", "wind_direction",
)


def load(columns: tuple[str, ...] = LOAD_COLUMNS) -> pd.DataFrame:
    """Read midas_wind.parquet in compact dtypes: one row per station and hour (~94M rows, ~3 GB).
    """
    return read_parquet_compact(paths.resolve(paths.config("midas")["output_path"]), columns)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    convert_midas(args.config, workers=args.workers)


if __name__ == "__main__":
    main()