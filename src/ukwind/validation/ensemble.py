"""Verify ensemble 10 m wind forecasts against MIDAS station observations.

Reads: `data/processed/forecasts/`, `midas_wind.parquet`, `era5_wind.zarr` and
    `ukv_stations.parquet`
Writes: `data/processed/ens_midas.parquet` (`forecast.verification_output`)
Run: python -m ukwind.validation.ensemble [--rebuild]

`build` reads the forecast stores written by `ukwind.forecast.opendata` and
`ukwind.forecast.aifs_ens` and, for every start date, lead time and MIDAS station with an
observation at the valid time, interpolates each member's u and v to the station and
computes speed afterwards (as `match` does for ERA5). One row per (system, init_time,
lead_h, station_id) holds the observation and the member speeds `m01`, `m02`, ...

Two references join the forecasts at the same cases as one-member systems: ERA5
(interpolated like the forecasts) and UKV at its shortest lead (0-2 h, nearest 2 km cell).
They are not forecasts but the best model estimate of the weather that happened, so their
error is the part that no forecast of a grid-box value can remove.

Each (system, start date) is cached in `ens_midas.parquet.parts/`, without the
observations, and only redone when its source or the MIDAS file is newer (or with
`--rebuild`), so adding dates or a system only processes what is new.

The scores are for a homogeneous sample: `common` keeps only the cases every system
has. Percentages are relative to the observed wind summed over the cases, so calm hours
do not dominate. Uncertainty comes from a bootstrap over start dates, because errors at
different stations and lead times of one forecast are strongly correlated.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads
import xarray as xr

from ukwind import files, paths, wind
from ukwind.forecast import grid, opendata


CONFIG = paths.config("forecast")
OUTPUT = paths.resolve(CONFIG["verification_output"])
PARTS = OUTPUT.with_name(OUTPUT.name + ".parts")
MIDAS = paths.resolve(paths.config("match")["midas_input"])
ERA5_STORE = paths.resolve(paths.config("era5")["store"])
UKV_STATIONS = paths.resolve(paths.config("ukv")["station_output"])
UKV_MAX_LEAD = int(paths.config("ukv")["max_lead"])
SYSTEMS = {
    "ifs-ens": "IFS ENS",
    "aifs-ens": "AIFS ENS (operational)",
    "aifs-ens-v2": "AIFS ENS v2 (local)",
    "era5": "ERA5 (reanalysis)",
    "ukv": "UKV (analysis)",
}
REFERENCES = ("era5", "ukv")
ENSEMBLES = tuple(s for s in SYSTEMS if s not in REFERENCES)


def midas(times: pd.DatetimeIndex) -> pd.DataFrame:
    """MIDAS speed at `times` for stations inside the forecast box, one row per (time, station)."""
    table = pads.dataset(MIDAS).to_table(
        columns=[
            "timestamp", "src_id", "wind_speed_m_s", "latitude", "longitude", "height",
            "station_name",
        ],
        filter=(pads.field("timestamp") >= times.min()) & (pads.field("timestamp") <= times.max()),
    )
    df = table.to_pandas()
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None).astype("datetime64[ns]")
    df = df[df["timestamp"].isin(times)].dropna(subset=["wind_speed_m_s", "latitude", "longitude"])
    df = df.drop_duplicates(["src_id", "timestamp"], keep="last")
    half = grid.RES / 2
    inside = (df["latitude"].between(grid.SOUTH - half, grid.NORTH + half)
              & df["longitude"].between(grid.WEST - half, grid.EAST + half))
    return df[inside].rename(columns={"src_id": "station_id", "wind_speed_m_s": "obs_speed_m_s"})


def stations(obs: pd.DataFrame) -> pd.DataFrame:
    """One position per station: the most recent in the period."""
    return (obs.sort_values("timestamp").groupby("station_id")
            [["latitude", "longitude", "height", "station_name"]].last())


def at_stations(ds: xr.Dataset, sites: pd.DataFrame, method: str) -> xr.DataArray:
    """Member wind speed (member, time, station) from the 10 m components."""
    lat = xr.DataArray(
        sites["latitude"].values, dims="station", coords={"station": sites.index.values},
    )
    lon = xr.DataArray(
        sites["longitude"].values, dims="station", coords={"station": sites.index.values},
    )
    uv = ds[["10u", "10v"]]
    if method == "nearest":
        point = uv.sel(lat=lat, lon=lon, method="nearest")
    else:
        point = uv.interp(lat=lat, lon=lon, method="linear")
    return wind.speed(point["10u"], point["10v"])


def valid_times(date: datetime) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([date + timedelta(hours=h) for h in opendata.lead_hours()])


def source_path(system: str, date: datetime) -> Path:
    """The file or store a part is computed from."""
    if system == "era5":
        return ERA5_STORE
    if system == "ukv":
        return UKV_STATIONS
    return opendata.store_path(system, date)


def part_path(system: str, date: datetime, method: str) -> Path:
    return PARTS / method / system / f"{date:%Y%m%dT%H}.parquet"


@lru_cache(maxsize=1)
def _era5() -> xr.Dataset:
    ds = xr.open_zarr(ERA5_STORE, consolidated=False)[["u10", "v10"]]
    return ds.rename({"latitude": "lat", "longitude": "lon", "u10": "10u", "v10": "10v"})


@lru_cache(maxsize=1)
def _ukv() -> pd.Series:
    """UKV speed per (timestamp, station_id) over the verification period, shortest lead per hour.
    """
    dates = opendata.start_dates()
    first, last = min(dates), max(dates) + timedelta(hours=max(opendata.lead_hours()))
    ukv = pd.read_parquet(
        UKV_STATIONS, columns=["timestamp", "src_id", "lead_h", "ukv_wind_speed_m_s"],
        filters=[
            ("lead_h", "<=", UKV_MAX_LEAD), ("timestamp", ">=", first), ("timestamp", "<=", last),
        ],
    )
    # The shortest lead of each station-hour
    ukv = ukv.sort_values(["src_id", "timestamp", "lead_h"])
    ukv = ukv.drop_duplicates(["src_id", "timestamp"])
    ukv["timestamp"] = ukv["timestamp"].astype("datetime64[ns]")
    ukv = ukv.rename(columns={"src_id": "station_id", "ukv_wind_speed_m_s": "m01"})
    return ukv.set_index(["timestamp", "station_id"])["m01"].astype("float64")


def member_speeds(system: str, date: datetime, sites: pd.DataFrame, method: str) -> pd.DataFrame:
    """Member speeds of one start date: index (timestamp, station_id), columns m01, m02, ..."""
    times = valid_times(date)
    if system == "ukv":
        ukv = _ukv()
        at_valid_time = ukv.index.get_level_values("timestamp").isin(times)
        at_site = ukv.index.get_level_values("station_id").isin(sites.index)
        return ukv[at_valid_time & at_site].to_frame()
    if system == "era5":
        ds = _era5().sel(time=times).load().expand_dims(member=[1])
    else:
        # Only the 10 m wind: AIFS ENS v2 stores hold every output field (~330 MB)
        ds = xr.open_zarr(source_path(system, date), consolidated=False)[["10u", "10v"]].load()
    speed = at_stations(ds, sites, method)
    n_members = speed.sizes["member"]
    frame = speed.transpose("time", "station", "member").values.reshape(-1, n_members)
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(ds["time"].values), sites.index], names=["timestamp", "station_id"],
    )
    member_columns = [f"m{number:02d}" for number in ds["member"].values]
    return pd.DataFrame(frame, index=index, columns=member_columns).dropna()


def build(
    systems: list[str],
    dates: list[datetime],
    method: str = "linear",
    rebuild: bool = False,
) -> pd.DataFrame:
    valid = pd.DatetimeIndex(sorted({t for d in dates for t in valid_times(d)}))
    obs = midas(valid)
    sites = stations(obs)
    obs = obs.set_index(["timestamp", "station_id"])["obs_speed_m_s"]
    midas_time = MIDAS.stat().st_mtime
    rows, missing, computed = [], [], 0
    for system in systems:
        for date in dates:
            source = source_path(system, date)
            if not source.exists():
                missing.append(f"{system} {date:%Y-%m-%d}")
                continue
            part = part_path(system, date, method)
            newest_input = max(source.stat().st_mtime, midas_time)
            if rebuild or not part.exists() or part.stat().st_mtime < newest_input:
                speeds = member_speeds(system, date, sites, method)
                files.write_parquet(speeds.reset_index(), part)
                computed += 1
            df = pd.read_parquet(part)
            df["timestamp"] = df["timestamp"].astype("datetime64[ns]")
            df = df.set_index(["timestamp", "station_id"]).join(obs, how="inner").reset_index()
            df.insert(0, "system", system)
            df.insert(1, "init_time", pd.Timestamp(date))
            df.insert(
                2,
                "lead_h",
                ((df["timestamp"] - pd.Timestamp(date)).dt.total_seconds() // 3600).astype(int),
            )
            rows.append(df.dropna())
    print(f"{computed} (system, start date) parts computed, the rest read from {PARTS}")
    if missing:
        print(f"{len(missing)} forecasts not found, e.g. {missing[:3]}")
    out = pd.concat(rows, ignore_index=True)
    return out.join(sites, on="station_id")


def members(df: pd.DataFrame) -> np.ndarray:
    """Member speeds (cases, members), without the member columns another system filled."""
    columns = [c for c in df.columns if c.startswith("m") and c[1:].isdigit()]
    return df[columns].dropna(axis=1, how="all").to_numpy()


def common(df: pd.DataFrame, systems: list[str] | None = None) -> pd.DataFrame:
    """Only the (init_time, lead_h, station_id) cases that every system in `systems` has."""
    systems = systems or sorted(df["system"].unique())
    df = df[df["system"].isin(systems)]
    key = ["init_time", "lead_h", "station_id"]
    counts = df.groupby(key)["system"].transform("nunique")
    return df[counts == len(systems)]


def fair_crps(ens: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Fair CRPS (Ferro 2014) of an ensemble with its members on the last axis, against `obs`.

    `ens` is (..., members) and `obs` is (...): (cases, members) and (cases,) here, or a grid of
    forecasts with a `member` core dimension in `forecast.case_summary`. With one member it is
    the absolute error.
    """
    m = ens.shape[-1]
    skill = np.abs(ens - obs[..., None]).mean(axis=-1)
    if m == 1:
        return skill
    # sum over pairs |xi - xj| from the sorted members: sum_i (2i - m - 1) x_(i)
    x = np.sort(ens, axis=-1)
    pairs = 2 * (x * (2 * np.arange(1, m + 1) - m - 1)).sum(axis=-1)
    return skill - pairs / (2 * m * (m - 1))


def _case_scores(df: pd.DataFrame) -> pd.DataFrame:
    ens, obs = members(df), df["obs_speed_m_s"].to_numpy()
    out = df[["system", "init_time", "lead_h", "station_id", "obs_speed_m_s"]].copy()
    out["mean"] = ens.mean(axis=1)
    out["error"] = out["mean"] - obs
    out["crps"] = fair_crps(ens, obs)
    out["variance"] = ens.var(axis=1, ddof=1) if ens.shape[1] > 1 else np.nan
    out["below"] = (ens < obs[:, None]).sum(axis=1)
    out["ties"] = (ens == obs[:, None]).sum(axis=1)
    out["n_members"] = ens.shape[1]
    return out


def add_case_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Per-case quantities that the aggregate scores are sums of (systems may differ in members)."""
    return pd.concat([_case_scores(g) for _, g in df.groupby("system", sort=False)])


SUMS = ["n", "obs", "error", "abs_error", "sq_error", "crps", "variance"]


def _sums(cases: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """The sums every score is made of, per group of `keys`, plus the members per group."""
    frame = pd.DataFrame({
        "n": 1.0,
        "obs": cases["obs_speed_m_s"],
        "error": cases["error"],
        "abs_error": cases["error"].abs(),
        "sq_error": cases["error"] ** 2,
        "crps": cases["crps"],
        "variance": cases["variance"],
        "members": cases["n_members"],
    })
    grouped = frame.join(cases[keys]).groupby(keys, observed=True)
    out = grouped[SUMS].sum()
    out["members"] = grouped["members"].max()
    return out


def _from_sums(s) -> dict:
    """Scores from summed quantities (Series or arrays, element-wise). `dates` counts start dates.
    """
    m = np.asarray(s["members"], dtype=float)
    rmse = np.sqrt(s["sq_error"] / s["n"])
    # Fortin et al. (2014); undefined for one member
    spread = np.where(m > 1, np.sqrt(s["variance"] / s["n"] * (m + 1) / np.maximum(m, 1)), np.nan)
    return {
        "bias %": 100 * s["error"] / s["obs"],
        "MAE %": 100 * s["abs_error"] / s["obs"],
        "CRPS %": 100 * s["crps"] / s["obs"],
        "bias (m/s)": s["error"] / s["n"],
        "MAE (m/s)": s["abs_error"] / s["n"],
        "RMSE (m/s)": rmse,
        "CRPS (m/s)": s["crps"] / s["n"],
        "spread (m/s)": spread,
        "spread / RMSE": spread / rmse,
        "mean obs (m/s)": s["obs"] / s["n"],
        "cases": s["n"],
        "start dates": s["dates"],
    }


def scores(cases: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    keys = ["system", *(by or [])]
    per_date = _sums(cases, [*keys, "init_time"])
    grouped = per_date.groupby(level=keys, observed=True)
    total = grouped[SUMS].sum()
    total["members"] = grouped["members"].max()
    total["dates"] = grouped.size().astype(float)
    return pd.DataFrame(_from_sums(total), index=total.index)


def bootstrap(cases: pd.DataFrame, score: str, by: list[str] | None = None, n: int = 1000,
              reference: str | None = None, seed: int = 0) -> pd.DataFrame:
    """Score per system with a 90 % interval from resampling start dates.

    Every system gets the same draw.
    With `reference`, also the difference from that system (negative = lower than the reference)
    and its interval, which is narrower than the separate intervals suggest because the
    systems are verified on the same weather.

    Every score is a ratio of sums, so each draw is the per-date sums weighted by how often
    the draw picked each date: one matrix product instead of re-scoring resampled cases.
    """
    keys = ["system", *(by or [])]
    per_date = _sums(cases, [*keys, "init_time"])
    table = per_date[SUMS].unstack("init_time", fill_value=0.0)
    dates = table.columns.get_level_values("init_time").unique()
    rng = np.random.default_rng(seed)
    # (dates, draws)
    counts = rng.multinomial(dates.size, np.full(dates.size, 1 / dates.size), size=n).T
    drawn = {name: table[name].reindex(columns=dates).to_numpy() @ counts for name in SUMS}
    present = (table["n"].reindex(columns=dates).to_numpy() > 0).astype(float)
    drawn["dates"] = present @ (counts > 0)
    members = per_date["members"].groupby(level=keys, observed=True).max()
    drawn["members"] = members.reindex(table.index).to_numpy()[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = pd.DataFrame(_from_sums(drawn)[score], index=table.index)
    point = scores(cases, by)[score]
    out = pd.DataFrame(
        {score: point, "low": draws.quantile(0.05, axis=1), "high": draws.quantile(0.95, axis=1)}
    )
    if reference is not None:
        level = 0 if not by else "system"
        ref_point = point.xs(reference, level=level) if by else point[reference]
        ref_draws = draws.xs(reference, level=level) if by else draws.loc[reference]
        diff = point - (ref_point.reindex(point.index, level=1) if by else ref_point)
        diff_draws = draws.sub(
            ref_draws.reindex(draws.index, level=1) if by else ref_draws, axis=0 if by else 1,
        )
        out[f"minus {reference}"] = diff
        out["diff low"] = diff_draws.quantile(0.05, axis=1)
        out["diff high"] = diff_draws.quantile(0.95, axis=1)
    return out


def bootstrap_table(boots: dict[str, pd.DataFrame], reference: str) -> pd.DataFrame:
    """The `bootstrap` result of each score (score -> frame) as one readable table, a row per score
    and system.
    """
    rows = []
    for score, boot in boots.items():
        for system, row in boot.dropna(subset=[score]).iterrows():
            rows.append({
                "score": score,
                "system": SYSTEMS[system],
                "value": row[score],
                "90% interval": f"{row['low']:.2f} to {row['high']:.2f}",
                f"minus {SYSTEMS[reference]}": row[f"minus {reference}"],
                "difference 90% interval": f"{row['diff low']:.2f} to {row['diff high']:.2f}",
            })
    return pd.DataFrame(rows).set_index(["score", "system"])


def outside_members(cases: pd.DataFrame) -> float:
    """Fraction of cases whose observation is below or above every member (2 / (m + 1) if
    calibrated).
    """
    below, ties, m = (cases[c].to_numpy() for c in ["below", "ties", "n_members"])
    return float((((below == 0) & (ties == 0)) | (below == m)).mean())


def pit(cases: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """Randomised PIT of each case: uniform on [0, 1] for a calibrated ensemble.

    The ensemble's CDF is a step function, so the observation's rank r (0 .. m, ties broken
    at random) only says the PIT lies in [r, r + 1) / (m + 1); a uniform draw inside that
    interval makes it continuous, so systems with different member counts share one set
    of bins.
    """
    rng = np.random.default_rng(seed)
    below, ties = cases["below"].to_numpy(), cases["ties"].to_numpy()
    m = cases["n_members"].to_numpy()
    return (below + rng.random(len(cases)) * (ties + 1)) / (m + 1)


def pit_histogram(cases: pd.DataFrame, n_bins: int = 10, seed: int = 0) -> pd.Series:
    """Fraction of cases in each of `n_bins` equal PIT bins (1 / n_bins each if calibrated).

    U shape: under-dispersed (over-confident). Dome: over-dispersed. Slope: biased (more
    weight in the low bins means the observation is often below the members, too windy).
    """
    counts = np.bincount(
        np.minimum((pit(cases, seed) * n_bins).astype(int), n_bins - 1), minlength=n_bins,
    )
    edges = np.arange(n_bins) / n_bins
    return pd.Series(counts / counts.sum(), index=pd.Index(edges + 0.5 / n_bins, name="PIT"))


def reliability_index(histogram: pd.Series) -> float:
    """Total absolute departure from a flat histogram (Delle Monache et al. 2006); 0 is flat.

    No significance test: cases from one forecast are strongly correlated, so a chi-squared
    test on the case counts would call any departure significant.
    """
    return float(np.abs(histogram - 1 / len(histogram)).sum())


def pit_summary(
    cases: pd.DataFrame,
    by: list[str] | None = None,
    n_bins: int = 10,
    seed: int = 0,
) -> pd.DataFrame:
    """Per system (and `by`): outer-bin mass, cases outside every member, mean PIT, reliability.

    Calibrated: outer mass 2 / n_bins, outside 2 / (m + 1), mean PIT 0.5 (below: too windy),
    reliability index 0.
    """
    keys = ["system", *(by or [])]
    rows = []
    for key, group in cases.groupby(keys, observed=True, sort=False):
        h = pit_histogram(group, n_bins, seed)
        rows.append({**dict(zip(keys, key)), "outer": h.iloc[0] + h.iloc[-1],
                     "outside members": outside_members(group), "mean PIT": pit(group, seed).mean(),
                     "reliability index": reliability_index(h), "cases": len(group)})
    return pd.DataFrame(rows).set_index(keys)


def load(systems: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read ens_midas.parquet, kept to the cases every system has: `raw`, `cases` and `sites`.

    `raw` has the member speeds per case, `cases` the per-case scores (`add_case_scores`),
    and `sites` one row per station with its position, height and name.
    """
    raw = pd.read_parquet(OUTPUT)
    cases = add_case_scores(common(raw, systems or list(SYSTEMS)))
    raw = raw.merge(cases[["system", "init_time", "lead_h", "station_id"]])
    stations = raw.drop_duplicates("station_id").set_index("station_id")
    sites = stations[["latitude", "longitude", "height", "station_name"]]
    return raw, cases, sites


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--method", choices=["linear", "nearest"], default="linear")
    parser.add_argument("--rebuild", action="store_true", help="recompute every cached part")
    args = parser.parse_args()
    df = build(list(SYSTEMS), opendata.start_dates(), args.method, args.rebuild)
    files.write_parquet(df, OUTPUT)
    summary = df.groupby("system").agg(
        start_dates=("init_time", "nunique"),
        stations=("station_id", "nunique"),
        cases=("obs_speed_m_s", "size"),
    )
    print(summary.to_string())
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
