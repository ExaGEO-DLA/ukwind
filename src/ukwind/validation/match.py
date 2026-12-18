"""Match ERA5 wind components to MIDAS station observations.

Reads: `data/processed/era5_wind_ts.zarr` and `data/processed/midas_wind.parquet`
Writes: `data/processed/matched.parquet` (`match.output_path`)
Run: python -m ukwind.validation.match [--method nearest|linear]
"""

from __future__ import annotations

import argparse
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import cartopy.feature as cfeature
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union
import xarray as xr
from tqdm import tqdm

from ukwind import files, paths, wind


LOGGER = logging.getLogger(__name__)
COAST_BOX = box(-15, 47, 5, 63)  # lon/lat around the UK, Ireland and Shetland
# British National Grid: metres, so the nearest coast point is the truly nearest one.
TO_BNG = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)


def _elevation_class(height: Any) -> str | None:
    if pd.isna(height):
        return None
    if height < 100:
        return "<100 m"
    if height <= 300:
        return "100-300 m"
    return ">300 m"


def _clip_to_bng(feature: Any) -> Any:
    shapes = [
        shape.intersection(COAST_BOX)
        for shape in feature.geometries()
        if shape.intersects(COAST_BOX)
    ]
    return transform(TO_BNG.transform, unary_union(shapes))


@lru_cache(maxsize=1)
def _uk_land() -> tuple[Any, Any]:
    """Natural Earth 1:10m land around the UK and its outline, in British National Grid metres.

    The default 1:110m coastline has no Shetland and smooths away estuaries, which put
    island stations 200+ km and Midlands stations ~190 km from the sea. The 1:10m land
    outline is used instead of the 1:10m coastline layer, which lacks some islands
    (North Rona, Bardsey). The clip edges of COAST_BOX are >200 km from every station.
    """
    land = _clip_to_bng(cfeature.LAND.with_scale("10m"))
    return land, land.boundary


def distance_to_coast_km(latitude: float, longitude: float) -> float:
    # Measured in projected metres: nearest points chosen in raw degrees overweight
    # longitude (a degree of it is ~0.6 of a degree of latitude here) and pick a farther point.
    land, coastline = _uk_land()
    station = Point(*TO_BNG.transform(longitude, latitude))
    # A station off the mapped land is on the shore or on a rock or islet too small for
    # 1:10m (Bell Rock, Sule Skerry); measuring to the mainland would be wrong.
    if not land.contains(station):
        return 0.0
    return coastline.distance(station) / 1000.0


def _as_utc_naive(values: Any) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).tz_localize(None)


def _era5_time_name(ds: xr.Dataset) -> str:
    if "time" in ds.coords:
        return "time"
    if "valid_time" in ds.coords:
        return "valid_time"
    raise ValueError("ERA5 Zarr has neither a time nor valid_time coordinate")


def _inside_grid(ds: xr.Dataset, latitude: float, longitude: float) -> bool:
    """Whether the point lies within half a cell of the grid, as in land_sea.station_sea_fraction.

    Beyond that, `nearest` would take an edge cell's value and `linear` would extrapolate.
    """
    lat, lon = ds["latitude"].values, ds["longitude"].values
    half_cell = 0.5 * float(np.abs(np.diff(lat)).min()) + 1e-6
    return bool(
        lat.min() - half_cell <= latitude <= lat.max() + half_cell
        and lon.min() - half_cell <= longitude <= lon.max() + half_cell
    )


def _interpolate_station(
    ds: xr.Dataset,
    latitude: float,
    longitude: float,
    method: str,
) -> pd.DataFrame:
    if method not in {"nearest", "linear"}:
        raise ValueError("interpolation_method must be 'nearest' or 'linear'")
    if method == "nearest":
        point = ds[["u10", "v10"]].sel(
            latitude=latitude,
            longitude=longitude,
            method="nearest",
        )
    else:
        point = ds[["u10", "v10"]].interp(
            latitude=latitude,
            longitude=longitude,
            method="linear",
            kwargs={"fill_value": None},
        )
    time_name = _era5_time_name(point)
    result = point[["u10", "v10"]].to_dataframe().reset_index()
    result = result.rename(columns={time_name: "timestamp", "u10": "era5_u10", "v10": "era5_v10"})
    result["timestamp"] = _as_utc_naive(result["timestamp"])
    result["era5_wind_speed_m_s"] = wind.speed(result["era5_u10"], result["era5_v10"])
    result["era5_wind_direction"] = wind.direction(result["era5_u10"], result["era5_v10"])
    columns = ["timestamp", "era5_u10", "era5_v10", "era5_wind_speed_m_s", "era5_wind_direction"]
    return result[columns]


def _match_station(
    station: pd.DataFrame,
    ds: xr.Dataset,
    method: str,
) -> tuple[pd.DataFrame, pd.Timestamp | None, pd.Timestamp | None]:
    station = station.copy()
    station["timestamp"] = _as_utc_naive(station["timestamp"])
    station = station.drop_duplicates(["src_id", "timestamp"], keep="last")
    station = station.dropna(subset=["timestamp", "latitude", "longitude"])
    if station.empty:
        return pd.DataFrame(), None, None

    station_id = station["src_id"].iloc[0]
    latitude = float(station["latitude"].iloc[0])
    longitude = float(station["longitude"].iloc[0])
    if not _inside_grid(ds, latitude, longitude):
        LOGGER.warning(
            "station=%s at %.3f, %.3f is outside the ERA5 grid; skipped",
            station_id,
            latitude,
            longitude,
        )
        return pd.DataFrame(), None, None
    era5 = _interpolate_station(ds, latitude, longitude, method)
    era5 = era5.dropna(subset=["era5_u10", "era5_v10"])
    if era5.empty:
        return pd.DataFrame(), None, None

    overlap_start = max(station["timestamp"].min(), era5["timestamp"].min())
    overlap_end = min(station["timestamp"].max(), era5["timestamp"].max())
    if overlap_start > overlap_end:
        return pd.DataFrame(), overlap_start, overlap_end

    station = station[station["timestamp"].between(overlap_start, overlap_end)]
    era5 = era5[era5["timestamp"].between(overlap_start, overlap_end)]
    result = station.merge(era5, on="timestamp", how="inner", validate="one_to_one")
    result = result.rename(
        columns={
            "wind_speed_m_s": "obs_wind_speed_m_s",
            "wind_direction": "obs_wind_direction",
        }
    )
    result["elevation_class"] = result["height"].map(_elevation_class)
    distance_to_coast = distance_to_coast_km(latitude, longitude)
    if "distance_to_coast" not in result:
        result["distance_to_coast"] = distance_to_coast
    else:
        result["distance_to_coast"] = result["distance_to_coast"].fillna(distance_to_coast)
    result["station_id"] = station_id
    return result, overlap_start, overlap_end


def match(
    config_path: Path | None = None,
    era5_store: Path | None = None,
    midas_input: Path | None = None,
    output_path: Path | None = None,
    method: str | None = None,
) -> None:
    config = paths.config("match", config_path)
    era5_store = era5_store or paths.resolve(paths.config("era5", config_path)["timeseries_store"])
    midas_input = midas_input or paths.resolve(config["midas_input"])
    output_path = output_path or paths.resolve(config["output_path"])
    method = method or config.get("interpolation_method", "nearest")
    if method not in {"nearest", "linear"}:
        raise ValueError("interpolation_method must be 'nearest' or 'linear'")

    # Opened lazily: each station reads only its own grid cells, which is fast with the
    # per-cell store from data/era5/rechunk.py. Loading all of ERA5 would take ~6 GB of RAM.
    ds = xr.open_zarr(era5_store, chunks=None, consolidated=False)[["u10", "v10"]]
    parquet = pq.ParquetFile(midas_input)
    row_groups_by_station: dict[str, list[int]] = {}
    for row_group in tqdm(
        range(parquet.num_row_groups), desc="Indexing MIDAS stations", unit="row group",
    ):
        ids = parquet.read_row_group(row_group, columns=["src_id"])["src_id"].unique().to_pylist()
        for station_id in ids:
            row_groups_by_station.setdefault(str(station_id), []).append(row_group)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary_path.exists():
        temporary_path.unlink()

    writer: pq.ParquetWriter | None = None
    matched_rows = 0
    try:
        stations = len(row_groups_by_station)
        with tqdm(total=stations, desc="Matching stations", unit="station") as progress:
            for row_groups in row_groups_by_station.values():
                station = pd.concat(
                    [parquet.read_row_group(row_group).to_pandas() for row_group in row_groups],
                    ignore_index=True,
                )
                result, overlap_start, overlap_end = _match_station(station, ds, method)
                station_id = str(station["src_id"].iloc[0]) if not station.empty else "unknown"
                if overlap_start is None or overlap_end is None or result.empty:
                    LOGGER.debug("station=%s overlap=none matched_hours=0", station_id)
                else:
                    LOGGER.debug(
                        "station=%s overlap=%s to %s matched_hours=%d",
                        station_id,
                        overlap_start.isoformat(),
                        overlap_end.isoformat(),
                        len(result),
                    )
                if not result.empty:
                    table = pa.Table.from_pandas(result, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(temporary_path, table.schema)
                    else:
                        table = table.cast(writer.schema)
                    writer.write_table(table)
                    matched_rows += len(result)
                progress.update(1)
                progress.set_postfix(rows=matched_rows, refresh=False)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError("No station had an overlapping ERA5/MIDAS time window")
    temporary_path.replace(output_path)
    LOGGER.info("Wrote %d matched rows to %s", matched_rows, output_path)


RESULT_COLUMNS = (
    "timestamp",
    "src_id",
    "station_name",
    "latitude",
    "longitude",
    "height",
    "distance_to_coast",
    "obs_wind_speed_m_s",
    "obs_wind_direction",
    "era5_wind_speed_m_s",
    "era5_wind_direction",
)


def load(path: Path | str | None = None, columns: tuple[str, ...] = RESULT_COLUMNS) -> pd.DataFrame:
    """Read matched.parquet (or a file like it at `path`): the plotted columns, in compact dtypes.

    The full file (~67M rows x 21 columns) needs more than 15 GB as plain pandas; this takes ~3 GB.
    `path` defaults to `match.output_path` in config.yaml.
    """
    return files.read_parquet_compact(
        path or paths.resolve(paths.config("match")["output_path"]), columns,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--method", choices=["nearest", "linear"], default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()), format="%(levelname)s %(message)s",
    )
    match(args.config, method=args.method)


if __name__ == "__main__":
    main()