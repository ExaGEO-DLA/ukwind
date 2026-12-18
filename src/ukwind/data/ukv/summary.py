"""Tables and fields for `ukv_eda.ipynb`: the downloaded UKV archive and UKV at the MIDAS stations.

Reads the GRIB files of `ukwind.data.ukv.download` (`ukv.raw_dir`) and `ukv_stations.parquet`
of `ukwind.validation.ukv_match`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xarray as xr

from ukwind import files, paths
from ukwind.data.ukv import grid


CONFIG = paths.config("ukv")
RAW_DIR = paths.resolve(CONFIG["raw_dir"])
STATIONS_PATH = paths.resolve(CONFIG["station_output"])
SAMPLE_PATH = paths.resolve(CONFIG["eda_sample"])
MIDAS_PATH = paths.resolve(paths.config("match")["midas_input"])
EXTENT = [-11, 3, 49.5, 61]   # west, east, south, north: the part of the UKV grid that is mapped
RUNS_PER_DAY = 8
ANALYSIS = pd.Timedelta(0)    # lead time of a run's first field


# --- The archive on disk -------------------------------------------------------------------

def runs() -> pd.DataFrame:
    """One row per downloaded run: the `path` of its 10 m speed file, its start `run`, `bytes`."""
    table = pd.DataFrame({"path": sorted(RAW_DIR.glob("[0-9]*/[0-9]*/[0-9]*/*_ws10.grib"))})
    table["run"] = pd.to_datetime(table.path.map(lambda path: path.name[:12]), format="%Y%m%d%H%M")
    table["bytes"] = table.path.map(lambda path: path.stat().st_size)
    return table


def _direction_path(speed_path: Path) -> Path:
    return speed_path.with_name(speed_path.name.replace("_ws10", "_wdir10"))


def open_speed(path: Path) -> xr.DataArray:
    """10 m wind speed of one run (step, y, x) [m/s]."""
    return grid.open_field(path)["si10"]


def open_direction(speed_path: Path) -> xr.DataArray:
    """10 m wind direction of the run whose speed file is `speed_path` [degrees, from]."""
    fields = grid.open_field(_direction_path(speed_path))
    return fields[list(fields.data_vars)[0]]


def _expected_runs(table: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.date_range(table.run.min(), table.run.max(), freq="3h")


def describe(table: pd.DataFrame) -> pd.DataFrame:
    """Runs on disk, their period and size, and how many of the 3-hourly runs are missing."""
    expected = _expected_runs(table)
    missing = expected.difference(pd.DatetimeIndex(table.run))
    missing_per_day = pd.Series(missing.normalize()).value_counts()
    facts = {
        "runs on disk (10 m speed, plus the same for direction)": f"{len(table):,}",
        "period": f"{table.run.min():%Y-%m-%d %H} to {table.run.max():%Y-%m-%d %H} UTC",
        "size of the speed files": f"{table.bytes.sum() / 1e9:.1f} GB",
        "runs expected (one every 3 hours)": f"{len(expected):,}",
        "runs missing": f"{len(missing):,} ({len(missing) / len(expected):.1%})",
        "whole days missing": int((missing_per_day == RUNS_PER_DAY).sum()),
    }
    return pd.Series(facts).to_frame("value")


def missing_by_year(table: pd.DataFrame) -> pd.DataFrame:
    """Missing runs per year."""
    missing = _expected_runs(table).difference(pd.DatetimeIndex(table.run))
    return pd.Series(missing.year).value_counts().sort_index().rename("missing runs").to_frame().T


def monthly_coverage(table: pd.DataFrame) -> pd.DataFrame:
    """Share of the expected 3-hourly runs that are on disk: years (rows) by months (columns)."""
    on_disk = pd.Series(1, index=table.run).resample("MS").sum()
    expected = pd.Series(1, index=_expected_runs(table)).resample("MS").sum()
    share = (on_disk / expected).rename("share")
    by_month = share.to_frame().assign(year=share.index.year, month=share.index.month)
    return by_month.pivot(index="year", columns="month", values="share")


def grib_checks(table: pd.DataFrame) -> pd.DataFrame:
    """Lead times, missing values and value ranges of the 00 UTC run that starts each month."""
    midnight = table[table.run.dt.hour == 0]
    first_of_month = midnight.groupby(midnight.run.dt.to_period("M")).head(1)
    rows = []
    for path in first_of_month.path:
        speed = open_speed(path)
        direction = open_direction(path)
        lead_hours = [str(int(step / np.timedelta64(1, "h"))) for step in speed.step.values]
        rows.append({
            "run": pd.Timestamp(path.name[:12]),
            "lead times (h)": ",".join(lead_hours),
            "speed NaN": int(speed.isnull().sum()),
            "speed min": float(speed.min()),
            "speed max": float(speed.max()),
            "direction NaN": int(direction.isnull().sum()),
            "direction min": float(direction.min()),
            "direction max": float(direction.max()),
        })
    return pd.DataFrame(rows).set_index("run")


# --- UKV at the MIDAS stations -------------------------------------------------------------

def station_analyses() -> pd.DataFrame:
    """UKV speed and direction at each MIDAS station at lead 0, per station and 3-hourly run."""
    columns = ["timestamp", "src_id", "ukv_wind_speed_m_s", "ukv_wind_direction"]
    table = pd.read_parquet(STATIONS_PATH, columns=columns, filters=[("lead_h", "==", 0)])
    table["src_id"] = table["src_id"].astype("category")
    return table


def station_quality(analyses: pd.DataFrame) -> pd.DataFrame:
    """Size of the station table, and the values that should not occur."""
    speed, direction = analyses.ukv_wind_speed_m_s, analyses.ukv_wind_direction
    checks = {
        "rows in ukv_stations.parquet (all leads)": pq.ParquetFile(STATIONS_PATH).metadata.num_rows,
        "rows at lead 0": len(analyses),
        "stations": analyses.src_id.nunique(),
        "duplicate station-hours": int(analyses.duplicated(["src_id", "timestamp"]).sum()),
        "missing speed": int(speed.isna().sum()),
        "missing direction": int(direction.isna().sum()),
        "negative speed": int((speed < 0).sum()),
        "direction outside 0-360": int((~direction.between(0, 360)).sum()),
        "calm (speed 0)": int((speed == 0).sum()),
    }
    return pd.Series(checks).to_frame("value")


def station_positions(analyses: pd.DataFrame) -> pd.DataFrame:
    """Name, latitude and longitude of the stations in `analyses`, from MIDAS."""
    columns = ["src_id", "station_name", "latitude", "longitude"]
    midas = pd.read_parquet(MIDAS_PATH, columns=columns)
    midas = midas.drop_duplicates("src_id").set_index("src_id")
    return midas[midas.index.isin(analyses.src_id.cat.categories)]


def network_speed(analyses: pd.DataFrame) -> pd.Series:
    """Mean UKV speed over the stations at each 3-hourly analysis [m/s]."""
    return analyses.groupby("timestamp").ukv_wind_speed_m_s.mean()


def strongest_easterly(
    analyses: pd.DataFrame,
    table: pd.DataFrame,
) -> tuple[pd.Timestamp, float, xr.Dataset]:
    """The analysis with the strongest mean easterly at the stations.

    Returns its time, that mean [m/s] and its fields.
    """
    from_direction = np.radians(analyses.ukv_wind_direction)
    eastward = -analyses.ukv_wind_speed_m_s * np.sin(from_direction)
    eastward = eastward.groupby(analyses.timestamp).mean()
    when = eastward.idxmin()   # the most negative eastward wind is the strongest easterly
    path = table.loc[table.run == when, "path"].iloc[0]
    fields = xr.Dataset({
        "speed": open_speed(path).sel(step=ANALYSIS),
        "direction": open_direction(path).sel(step=ANALYSIS),
    })
    return when, float(-eastward.min()), fields


def climatology(table: pd.DataFrame) -> xr.Dataset:
    """Mean and 99th percentile of analysed speed, 00 and 12 UTC on the 1st and 15th of each month.

    Cached in `ukv.eda_sample`; delete the file to recompute.
    """
    if not SAMPLE_PATH.exists():
        chosen = table[table.run.dt.hour.isin([0, 12]) & table.run.dt.day.isin([1, 15])]
        scalar_coords = ["step", "valid_time", "heightAboveGround"]
        analyses = [
            open_speed(path).sel(step=ANALYSIS).drop_vars(scalar_coords, errors="ignore")
            for path in chosen.path
        ]
        stack = xr.concat(analyses, dim="time")
        sample = xr.Dataset(
            {"mean": stack.mean("time"), "p99": stack.quantile(0.99, "time").drop_vars("quantile")}
        )
        sample.attrs["runs"] = len(analyses)
        files.write_netcdf(sample, SAMPLE_PATH)
    return xr.open_dataset(SAMPLE_PATH)


def speed_by_lead(year: int = 2025, max_lead: int = 2) -> pd.DataFrame:
    """Station speed in `year` at leads 0 to `max_lead`.

    `change` is the difference from the hour before and `step` names the step it crosses.
    """
    columns = ["timestamp", "src_id", "lead_h", "ukv_wind_speed_m_s"]
    in_year = [
        ("timestamp", ">=", pd.Timestamp(f"{year}-01-01")),
        ("timestamp", "<", pd.Timestamp(f"{year + 1}-01-01")),
    ]
    leads = pd.read_parquet(
        STATIONS_PATH, columns=columns, filters=[*in_year, ("lead_h", "<=", max_lead)],
    )
    leads = leads.sort_values(["src_id", "timestamp"], ignore_index=True)
    same_station = leads.src_id == leads.src_id.shift()
    one_hour_later = leads.timestamp - leads.timestamp.shift() == np.timedelta64(1, "h")
    leads["change"] = leads.ukv_wind_speed_m_s.diff().where(same_station & one_hour_later)
    steps = {
        0: "new run (lead 2 → next lead 0)",
        1: "within run (lead 0 → 1)",
        2: "within run (lead 1 → 2)",
    }
    leads["step"] = leads.lead_h.map(steps)
    return leads


def change_by_step(leads: pd.DataFrame) -> pd.DataFrame:
    """Mean and mean absolute hour-to-hour change, within a run and across the start of a run."""
    return leads.groupby("step").change.agg(
        mean="mean",
        mean_abs=lambda change: change.abs().mean(),
        n="count",
    )


def mean_speed_by_lead(leads: pd.DataFrame) -> pd.DataFrame:
    return leads.groupby("lead_h").ukv_wind_speed_m_s.mean().rename("mean speed [m/s]").to_frame().T


def change_by_hour(leads: pd.DataFrame) -> pd.Series:
    """Mean absolute change from the hour before, per UTC hour."""
    return leads.groupby(leads.timestamp.dt.hour).change.apply(lambda change: change.abs().mean())


def windiest_analyses(network: pd.Series, top_n: int = 20) -> pd.DataFrame:
    """The `top_n` analyses with the highest mean speed over the stations."""
    return network.nlargest(top_n).rename("station mean [m/s]").to_frame()


def strongest_station_values(
    analyses: pd.DataFrame,
    positions: pd.DataFrame,
    top_n: int = 15,
) -> pd.DataFrame:
    """The `top_n` highest UKV speeds at a single station."""
    top = analyses.nlargest(top_n, "ukv_wind_speed_m_s").join(positions.station_name, on="src_id")
    columns = ["timestamp", "station_name", "ukv_wind_speed_m_s", "ukv_wind_direction"]
    return top[columns].reset_index(drop=True)
