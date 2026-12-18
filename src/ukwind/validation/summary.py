"""Tables for the station validation notebooks (`era5_vs_midas`, `ukv_vs_midas`).

`results` is a matched frame from `match.load()` or `ukv_match.load()`: one row per station-hour
with `obs_*` columns and `<prefix>_wind_speed_m_s` / `<prefix>_wind_direction` per model.
Bias and error are always model − MIDAS.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import paths, wind
from ukwind.data.ukv import grid


MODELS = {"ERA5": "era5", "UKV": "ukv"}  # label -> column prefix


def speed_error(results: pd.DataFrame, model: str) -> pd.Series:
    """Hourly speed error of `model` (a label of `MODELS`): model − MIDAS [m/s]."""
    return results[f"{MODELS[model]}_wind_speed_m_s"] - results["obs_wind_speed_m_s"]


def station_summary(results: pd.DataFrame, models: tuple[str, ...] = tuple(MODELS)) -> pd.DataFrame:
    """One row per station: name, location, height and `<model>_bias`, `<model>_rmse` per model."""
    station = results["src_id"]
    summary = results.groupby("src_id", observed=True)[["latitude", "longitude", "height"]].first()
    for model in models:
        error = speed_error(results, model)
        summary[f"{model}_bias"] = error.groupby(station, observed=True).mean()
        summary[f"{model}_rmse"] = np.sqrt((error ** 2).groupby(station, observed=True).mean())
    if "station_name" in results:
        names = results.groupby("src_id", observed=True)["station_name"].first()
        summary["station_name"] = names.astype(str).str.title()
    else:
        summary["station_name"] = summary.index.astype(str)
    return summary.reset_index()


def model_scores(results: pd.DataFrame, models: tuple[str, ...] = tuple(MODELS)) -> pd.DataFrame:
    """Pooled speed bias, RMSE, correlation and direction error per model.

    Direction error is the median absolute difference, at hours with observed speed
    above 3 m/s, where the observed direction is meaningful.
    """
    windy = results["obs_wind_speed_m_s"] > 3
    observed_direction = results.loc[windy, "obs_wind_direction"]
    rows = {}
    for model in models:
        prefix = MODELS[model]
        error = speed_error(results, model)
        angle = wind.direction_difference(
            results.loc[windy, f"{prefix}_wind_direction"], observed_direction,
        )
        rows[model] = {
            "bias_m_s": error.mean(),
            "rmse_m_s": np.sqrt((error ** 2).mean()),
            "correlation": results[f"{prefix}_wind_speed_m_s"].corr(results["obs_wind_speed_m_s"]),
            "direction_mae_deg": angle.abs().median(),
        }
    return pd.DataFrame(rows).T


def reporting_hours(results: pd.DataFrame) -> pd.Series:
    """Number of distinct UTC hours at which each station has an observed speed.

    24 is an hourly station, 1 a station read once a day.
    """
    hour = results["timestamp"].dt.hour.where(results["obs_wind_speed_m_s"].notna())
    return hour.groupby(results["src_id"], observed=True).nunique()


def hourly_stations(results: pd.DataFrame, min_hours: int | None) -> tuple[pd.Series | None, str]:
    """Mask of the station-hours at stations reporting at >= `min_hours` UTC hours, and a subtitle.

    About 170 stations report only once a day, at 09 UTC. They are mostly low-lying and calm,
    so they make every model's bias jump at that hour; the hourly stations alone show the cycle.
    """
    if min_hours is None:
        return None, "All stations"
    hours = reporting_hours(results)
    keep = hours.index[hours >= min_hours]
    reporting = int((hours > 0).sum())
    solid = f"Solid: {keep.size} stations reporting at {min_hours}+ hours a day."
    note = f"{solid} Dashed: all {reporting}."
    return results["src_id"].isin(keep), note


def windiest_hour_fields(results: pd.DataFrame) -> tuple[pd.Timestamp, dict[str, xr.DataArray]]:
    """The hour with the highest mean observed speed, and the ERA5 and UKV 10 m speed at it."""
    hourly_observed = results.groupby("timestamp")["obs_wind_speed_m_s"].mean()
    when = hourly_observed.idxmax().tz_localize(None)
    run = when.floor("3h")
    ukv_dir = paths.resolve(paths.config("ukv")["raw_dir"])
    ukv = grid.open_field(ukv_dir / f"{run:%Y/%m/%d}" / f"{run:%Y%m%d%H%M}_ws10.grib")
    ukv_speed = ukv["si10"].sel(step=when - run)

    era5 = xr.open_zarr(paths.resolve(paths.config("era5")["store"]), consolidated=False)
    time_name = "time" if "time" in era5.coords else "valid_time"
    era5_hour = era5[["u10", "v10"]].sel({time_name: when}).load()
    era5_speed = wind.speed(era5_hour["u10"], era5_hour["v10"])
    return when, {"ERA5 (~31 km)": era5_speed, "UKV (2 km)": ukv_speed}


# --- era5_vs_midas -------------------------------------------------------------------------

def station_errors(results: pd.DataFrame, station_sea_fraction: pd.DataFrame) -> pd.DataFrame:
    """One row per station: ERA5 bias and RMSE, name, coast distance, elevation, sea fraction."""
    error = speed_error(results, "ERA5")
    station = results["src_id"]
    scores = pd.DataFrame({
        "bias_m_s": error.groupby(station, observed=True).mean(),
        "rmse_m_s": np.sqrt((error ** 2).groupby(station, observed=True).mean()),
    })
    by_station = results.groupby("src_id", observed=True)
    facts = by_station[["station_name", "distance_to_coast", "height"]].first()
    facts = facts.rename(
        columns={"distance_to_coast": "distance_to_coast_km", "height": "elevation_m"}
    )
    table = scores.join(facts).rename_axis("src_id").reset_index()
    return table.merge(station_sea_fraction, on="src_id")


def errors_by_sea_fraction(errors: pd.DataFrame) -> pd.DataFrame:
    """Mean station bias and RMSE, and the number of stations, per band of ERA5 sea fraction."""
    bands = pd.cut(errors["era5_sea_fraction"], [0, 0.05, 0.25, 0.5, 0.75, 1], include_lowest=True)
    return errors.groupby(bands, observed=True)[["bias_m_s", "rmse_m_s"]].agg(["mean", "count"])


def bias_correlations(errors: pd.DataFrame) -> pd.Series:
    """Spearman correlation of station mean bias with sea fraction and with distance to coast."""
    factors = errors[["era5_sea_fraction", "distance_to_coast_km"]]
    correlation = factors.corrwith(errors["bias_m_s"], method="spearman")
    return correlation.rename("Spearman correlation with station mean bias")


def worst_stations(errors: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """The `top_n` stations with the largest RMSE, with what could explain it."""
    columns = [
        "src_id", "station_name", "rmse_m_s", "bias_m_s", "era5_sea_fraction",
        "distance_to_coast_km", "elevation_m",
    ]
    return errors.nlargest(top_n, "rmse_m_s")[columns]


# --- ukv_vs_midas --------------------------------------------------------------------------

def high_stations(results: pd.DataFrame, min_height_m: float = 500) -> pd.DataFrame:
    """Stations above `min_height_m`: the station's height and the height of its UKV cell."""
    by_station = results.groupby("src_id", observed=True)
    stations = by_station[["height", "ukv_orography"]].first().dropna()
    return stations[stations.height > min_height_m]


def direction_bias_by_grid_convergence(results: pd.DataFrame, min_speed: float = 5) -> pd.DataFrame:
    """Median direction difference (model − MIDAS) per band of UKV grid convergence.

    Only hours with an observed speed above `min_speed` count.

    Grid convergence is the angle between the UKV grid's north and true north. A model whose
    direction is not rotated to true north would show a bias that grows with it.
    """
    windy = results[results.obs_wind_speed_m_s > min_speed]
    convergence = (windy.longitude + 2) * np.sin(np.radians(windy.latitude))
    bands = pd.cut(convergence, [-8, -4, -2, -0.5, 0.5, 2, 4])
    ukv = wind.direction_difference(windy.ukv_wind_direction, windy.obs_wind_direction)
    era5 = wind.direction_difference(windy.era5_wind_direction, windy.obs_wind_direction)
    return pd.DataFrame({
        "UKV": ukv.groupby(bands, observed=True).median(),
        "ERA5": era5.groupby(bands, observed=True).median(),
        "station-hours": windy.groupby(bands, observed=True).size(),
    }).rename_axis("grid convergence [deg]")
