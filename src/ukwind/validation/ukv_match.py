"""Sample downloaded UKV 10 m wind at MIDAS stations and join it to the ERA5 matches.

Reads: `data/raw/ukv/` (`ukv.raw_dir`) and `data/processed/matched.parquet`
Writes: `data/processed/ukv_stations.parquet` and `data/processed/ukv_matched.parquet`
Run: python -m ukwind.validation.ukv_match

Two outputs in `data/processed/`:

- `ukv_stations.parquet`: UKV speed and direction at each station's nearest 2 km cell,
  one row per station, run and lead time, from every `<run>_ws10` / `<run>_wdir10` pair
  in `ukv.raw_dir`. A download still in progress is fine: only finished files exist
  under their final name.
- `ukv_matched.parquet`: `matched.parquet` (MIDAS + ERA5) inner-joined with UKV on
  station and hour. Each hour takes the UKV run with the shortest lead time, up to
  `ukv.max_lead` hours, so the runs form one continuous hourly series.

Both are rebuilt from scratch on every call.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from ukwind import paths
from ukwind.data.ukv import grid
from ukwind.validation import match
from ukwind.data.era5 import _grib  # noqa: F401  (ecCodes DLL setup)

import eccodes


LOGGER = logging.getLogger(__name__)
MATCHED_COLUMNS = [
    "timestamp", "src_id", "station_name", "latitude", "longitude", "height", "distance_to_coast",
    "obs_wind_speed_m_s", "obs_wind_direction", "era5_wind_speed_m_s", "era5_wind_direction",
]


def stations(matched_path: Path) -> pd.DataFrame:
    """One row per station in matched.parquet, with its nearest UKV cell (outside the grid dropped).
    """
    parquet = pq.ParquetFile(matched_path)
    rows = []
    # match.py writes one station at a time, so each row group belongs to a single station.
    for row_group in range(parquet.num_row_groups):
        table = parquet.read_row_group(row_group, columns=["src_id", "latitude", "longitude"])
        rows.append(table.slice(0, 1).to_pandas())
    frame = pd.concat(rows, ignore_index=True).drop_duplicates("src_id")
    row, col, inside = grid.cells(frame["latitude"].to_numpy(), frame["longitude"].to_numpy())
    frame = frame.assign(ukv_row=row, ukv_col=col)[inside].reset_index(drop=True)
    constants = grid.load_constants()
    rows = frame["ukv_row"]
    columns = frame["ukv_col"]
    frame["ukv_orography"] = constants["orography"].values[rows, columns]
    frame["ukv_land_fraction"] = constants["land_fraction"].values[rows, columns]
    return frame


def _read_points(path: Path, flat_index: np.ndarray) -> dict[int, np.ndarray]:
    """{lead hour: values at `flat_index`} for every message in one downloaded file."""
    out = {}
    with path.open("rb") as handle:
        while (message := eccodes.codes_grib_new_from_file(handle)) is not None:
            try:
                values = eccodes.codes_get_values(message)
                if eccodes.codes_get(message, "bitmapPresent"):
                    values[values == eccodes.codes_get(message, "missingValue")] = np.nan
                eccodes.codes_set(message, "stepUnits", "h")  # the files count lead time in minutes
                lead_hours = eccodes.codes_get_long(message, "endStep")
                out[lead_hours] = values[flat_index].astype("float32")
            finally:
                eccodes.codes_release(message)
    return out


def _run_time(path: Path) -> datetime:
    return datetime.strptime(path.name[:12], "%Y%m%d%H%M")


def extract(
    raw_dir: Path,
    output_path: Path,
    cells: pd.DataFrame,
    id_column: str = "src_id",
    start: datetime | None = None,
    end: datetime | None = None,
) -> int:
    """Write UKV values at every point for each downloaded ws10/wdir10 pair; returns rows written.

    `cells` has one row per point: its `ukv_row`, `ukv_col` and an `id_column` (MIDAS
    stations by default, written as a string). Only runs in [`start`, `end`) are read.
    """
    flat_index = (cells["ukv_row"] * grid.NX + cells["ukv_col"]).to_numpy()
    ids = cells[id_column].astype(str).to_numpy()
    pairs = [
        (speed, speed.with_name(speed.name.replace("_ws10", "_wdir10")))
        for speed in sorted(raw_dir.glob("[0-9]*/[0-9]*/[0-9]*/*_ws10.grib"))
    ]
    pairs = [(speed, direction) for speed, direction in pairs if direction.exists()]
    if start is not None:
        pairs = [pair for pair in pairs if _run_time(pair[0]) >= start]
    if end is not None:
        pairs = [pair for pair in pairs if _run_time(pair[0]) < end]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    writer, written, batch = None, 0, []
    schema = pa.schema([
        ("run", pa.timestamp("us")),
        ("lead_h", pa.int16()),
        ("timestamp", pa.timestamp("us")),
        (id_column, pa.string()),
        ("ukv_wind_speed_m_s", pa.float32()),
        ("ukv_wind_direction", pa.float32()),
    ])
    try:
        progress = tqdm(pairs, desc="Sampling UKV runs", unit="run")
        for index, (speed_path, direction_path) in enumerate(progress):
            run = _run_time(speed_path)
            speeds = _read_points(speed_path, flat_index)
            directions = _read_points(direction_path, flat_index)
            for lead in sorted(speeds.keys() & directions.keys()):
                batch.append(pd.DataFrame({
                    "run": run,
                    "lead_h": lead,
                    "timestamp": run + pd.Timedelta(hours=lead),
                    id_column: ids,
                    "ukv_wind_speed_m_s": speeds[lead],
                    "ukv_wind_direction": directions[lead],
                }))
            if batch and (len(batch) >= 2000 or index == len(pairs) - 1):
                table = pa.Table.from_pandas(
                    pd.concat(batch, ignore_index=True), schema=schema, preserve_index=False,
                )
                writer = writer or pq.ParquetWriter(temporary, schema)
                writer.write_table(table)
                written += len(table)
                batch = []
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise FileNotFoundError(f"No ws10/wdir10 pairs under {raw_dir}")
    temporary.replace(output_path)
    LOGGER.info("Sampled %d runs: %d rows -> %s", len(pairs), written, output_path)
    return written


def freshest(frame: pd.DataFrame, id_column: str, max_lead: int) -> pd.DataFrame:
    """One row per point and hour: the run with the shortest lead time, up to `max_lead` hours."""
    frame = frame[frame["lead_h"] <= max_lead]
    # Shortest lead first, so drop_duplicates keeps the freshest run for each hour.
    frame = frame.sort_values([id_column, "timestamp", "lead_h"])
    return frame.drop_duplicates([id_column, "timestamp"])


def join(
    matched_path: Path,
    ukv_path: Path,
    output_path: Path,
    station_cells: pd.DataFrame,
    max_lead: int,
) -> int:
    """Inner-join MIDAS + ERA5 with UKV on station and hour; returns rows written."""
    ukv = pd.read_parquet(ukv_path, filters=[("lead_h", "<=", max_lead)])
    ukv = freshest(ukv, "src_id", max_lead)
    ukv = ukv.merge(station_cells[["src_id", "ukv_orography", "ukv_land_fraction"]], on="src_id")
    by_station = dict(tuple(ukv.groupby("src_id", sort=False)))
    start, end = ukv["timestamp"].min(), ukv["timestamp"].max()
    del ukv

    parquet = pq.ParquetFile(matched_path)
    columns = [name for name in MATCHED_COLUMNS if name in parquet.schema_arrow.names]
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    writer, written = None, 0
    try:
        for row_group in tqdm(
            range(parquet.num_row_groups), desc="Joining with MIDAS + ERA5", unit="row group",
        ):
            station_id = parquet.read_row_group(row_group, columns=["src_id"]).column(0)[0].as_py()
            if station_id not in by_station:
                continue
            matched = parquet.read_row_group(row_group, columns=columns).to_pandas()
            matched = matched[(matched["timestamp"] >= start) & (matched["timestamp"] <= end)]
            result = matched.merge(
                by_station[station_id],
                on=["src_id", "timestamp"],
                how="inner",
                validate="one_to_one",
            )
            if result.empty:
                continue
            table = pa.Table.from_pandas(result, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temporary, table.schema)
            writer.write_table(table.cast(writer.schema))
            written += len(table)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError("No station-hour overlaps between UKV and matched.parquet")
    temporary.replace(output_path)
    LOGGER.info("Wrote %d station-hours to %s", written, output_path)
    return written


def build() -> Path:
    """Run both steps with the paths in config.yaml; returns the ukv_matched.parquet path."""
    config = paths.config("ukv")
    matched_path = paths.resolve(paths.config("match")["output_path"])
    station_path = paths.resolve(config["station_output"])
    output_path = paths.resolve(config["matched_output"])
    cells = stations(matched_path)
    LOGGER.info("%d stations inside the UKV grid", len(cells))
    extract(paths.resolve(config["raw_dir"]), station_path, cells)
    join(matched_path, station_path, output_path, cells, int(config["max_lead"]))
    return output_path


UKV_COLUMNS = ("ukv_wind_speed_m_s", "ukv_wind_direction", "ukv_orography", "ukv_land_fraction")
MODEL_COLUMNS = match.RESULT_COLUMNS + UKV_COLUMNS


def load() -> pd.DataFrame:
    """Read ukv_matched.parquet (MIDAS, ERA5 and UKV on the same station-hours) in compact dtypes.
    """
    return match.load(paths.resolve(paths.config("ukv")["matched_output"]), MODEL_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(message)s")
    build()


if __name__ == "__main__":
    main()
