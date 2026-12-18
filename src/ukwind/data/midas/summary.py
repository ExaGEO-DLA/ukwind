"""Tables for `midas_eda.ipynb`, from the MIDAS frame of `ukwind.data.midas.convert.load()`."""

from __future__ import annotations

import pandas as pd


def describe(midas: pd.DataFrame) -> pd.DataFrame:
    """Size and period of the table."""
    first = midas.timestamp.min()
    last = midas.timestamp.max()
    facts = {
        "rows (station-hours)": f"{len(midas):,}",
        "stations": f"{midas.src_id.nunique():,}",
        "period": f"{first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M} UTC",
        "columns": ", ".join(midas.columns),
    }
    return pd.Series(facts).to_frame("value")


def stations(midas: pd.DataFrame) -> pd.DataFrame:
    """One row per station: name, position, height, first and last report, hours, mean and highest
    speed.
    """
    by_station = midas.groupby("src_id", observed=True)
    table = by_station[["station_name", "latitude", "longitude", "height"]].first()
    table["first_report"] = by_station.timestamp.min()
    table["last_report"] = by_station.timestamp.max()
    table["hours"] = by_station.size()
    table["hours_with_speed"] = by_station.wind_speed_m_s.count()
    table["mean_speed_m_s"] = by_station.wind_speed_m_s.mean()
    table["max_speed_m_s"] = by_station.wind_speed_m_s.max()
    decimals = ["latitude", "longitude", "height", "mean_speed_m_s", "max_speed_m_s"]
    table[decimals] = table[decimals].astype(float).round(3)   # float32 would print as 51.480000305
    return table


def quality(midas: pd.DataFrame) -> pd.DataFrame:
    """Repeated station-hours and missing values."""
    checks = {"repeated station-hours": int(midas.duplicated(["src_id", "timestamp"]).sum())}
    for column in ["wind_speed_m_s", "wind_direction", "latitude", "longitude", "height"]:
        checks[f"missing {column}"] = int(midas[column].isna().sum())
    table = pd.Series(checks).to_frame("rows")
    table["share"] = table.rows / len(midas)
    return table


def network_speed(midas: pd.DataFrame) -> pd.Series:
    """Hourly mean speed over the stations that report in that hour [m/s]."""
    return midas.groupby("timestamp").wind_speed_m_s.mean().sort_index()


def windiest_station_hours(midas: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """The `top_n` highest observed speeds, with the station they were measured at."""
    columns = ["src_id", "station_name", "timestamp", "wind_speed_m_s", "wind_direction", "height"]
    return midas.nlargest(top_n, "wind_speed_m_s")[columns].reset_index(drop=True)
