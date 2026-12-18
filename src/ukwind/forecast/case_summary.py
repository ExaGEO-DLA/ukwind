"""Tables and derived fields for `aifs_ens_uk_wind.ipynb`, from the `ukwind.forecast.case` stores.

Wind-energy variables from the model's 10 m and 100 m winds, the same at a few wind farm
sites, ramp probabilities, and a check of the ensembles against IFS analyses.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import minimum_filter

from ukwind import wind
from ukwind.energy import turbine
from ukwind.forecast import case
from ukwind.hub import profiles
from ukwind.validation import ensemble


HUB_HEIGHT = 150.0        # m above ground
MIN_SHEAR_SPEED = 2.0     # m/s; below it the 10-100 m shear exponent is not computed
DEFAULT_SHEAR = 1 / 7     # the exponent used where it is not computed
MAX_SHEAR = 0.5           # the exponent is clipped to [0, MAX_SHEAR] for the extrapolation
DIMENSION_ORDER = ("member", "time", "level", "lat", "lon", "latitude", "longitude")
RAMP_CF = 0.3             # a ramp is a change in capacity factor of at least this in one 6 h step
# What the site products need of the ~120 fields
SITE_VARIABLES = ["10u", "10v", "100u", "100v", "msl"]

# Approximate centres of a few large wind farms
SITES = pd.DataFrame(
    [
        ("Hornsea", 53.88, 1.79, "offshore"),
        ("Dogger Bank", 54.75, 1.95, "offshore"),
        ("London Array", 51.63, 1.49, "offshore"),
        ("Walney", 54.05, -3.60, "offshore"),
        ("Moray East", 58.19, -2.72, "offshore"),
        ("Whitelee", 55.68, -4.27, "onshore"),
    ],
    columns=["name", "lat", "lon", "type"],
).set_index("name")


# --- One forecast --------------------------------------------------------------------------

def _dimension_rank(name: str) -> tuple[int, str]:
    """Sort key that lists dimensions in DIMENSION_ORDER, then any other by name.

    A store lists its variables, and so its dimensions, in no fixed order.
    """
    if name in DIMENSION_ORDER:
        return DIMENSION_ORDER.index(name), name
    return len(DIMENSION_ORDER), name


def stores(runs: dict[str, xr.Dataset | None]) -> pd.DataFrame:
    """The size of each store of the case, or that it has not been made yet."""
    sizes = {}
    for step, ds in runs.items():
        if ds is None:
            sizes[step] = "not made yet"
        else:
            names = sorted(ds.sizes, key=_dimension_rank)
            sizes[step] = ", ".join(f"{name} {ds.sizes[name]}" for name in names)
    return pd.Series(sizes).to_frame("size")


def global_summary(det: xr.Dataset) -> pd.DataFrame:
    """Global summary numbers of the single forecast at each valid time, computed at run time."""
    table = det[list(case.STAT_LABELS)].drop_vars("lead_h").to_dataframe()
    return table.rename(columns=case.STAT_LABELS).rename_axis("valid_time")


def deepest_lows(det: xr.Dataset, top_n: int = 10, below_hpa: float = 990) -> pd.DataFrame:
    """The deepest low-pressure centres of the last step: local MSLP minima in a ~10° window."""
    pressure = det.msl_global.values / 100
    latitude, longitude = det.latitude.values, det.longitude.values
    is_minimum = pressure == minimum_filter(pressure, size=41, mode=("nearest", "wrap"))
    away_from_poles = np.abs(latitude[:, None]) < 80
    rows, columns = np.where(is_minimum & (pressure < below_hpa) & away_from_poles)
    lows = pd.DataFrame({
        "MSLP [hPa]": pressure[rows, columns],
        "latitude": latitude[rows],
        "longitude": (longitude[columns] + 180) % 360 - 180,
    })
    return lows.nsmallest(top_n, "MSLP [hPa]").reset_index(drop=True)


# --- Wind-energy variables -----------------------------------------------------------------

def wind_energy_fields(ds: xr.Dataset) -> xr.Dataset:
    """Add 10 m and 100 m speed, 100 m direction, shear, hub-height speed and capacity factor.

    The hub-height wind is a power law from 100 m with the model's own 10-100 m shear exponent
    `alpha`, where both speeds are at least `MIN_SHEAR_SPEED`, and `DEFAULT_SHEAR` elsewhere.
    """
    ds = ds.copy()
    ds["ws10"] = wind.speed(ds["10u"], ds["10v"])
    ds["ws100"] = wind.speed(ds["100u"], ds["100v"])
    ds["dir100"] = wind.direction(ds["100u"], ds["100v"])
    enough_wind = (ds.ws10 >= MIN_SHEAR_SPEED) & (ds.ws100 >= MIN_SHEAR_SPEED)
    ds["alpha"] = profiles.shear_exponent(ds.ws10, 10.0, ds.ws100, 100.0).where(enough_wind)
    exponent = ds.alpha.fillna(DEFAULT_SHEAR).clip(0.0, MAX_SHEAR)
    ds["ws_hub"] = profiles.power_law(ds.ws100, 100.0, HUB_HEIGHT, exponent)
    ds["cf"] = turbine.capacity_factor(ds.ws_hub)
    return ds


def at_sites(ds: xr.Dataset, method: str = "linear") -> xr.Dataset:
    """`ds` at each of `SITES`: interpolated (`linear`) or the `nearest` grid cell."""
    coords = {"site": SITES.index.values}
    lat = xr.DataArray(SITES["lat"].values, dims="site", coords=coords)
    lon = xr.DataArray(SITES["lon"].values, dims="site", coords=coords)
    if method == "nearest":
        return ds.sel(lat=lat, lon=lon, method="nearest")
    return ds.interp(lat=lat, lon=lon, method="linear")


def site_products(ens: xr.Dataset, method: str = "linear") -> xr.Dataset:
    """The wind-energy fields at the sites: components interpolated first, then speed computed."""
    return wind_energy_fields(at_sites(ens[SITE_VARIABLES], method))


def at_lead(fields: xr.Dataset, date: datetime, lead_hours: int) -> xr.Dataset:
    """The fields valid `lead_hours` after the start `date`."""
    return fields.sel(time=np.datetime64(date + timedelta(hours=lead_hours)))


# --- Ensemble products ---------------------------------------------------------------------

def ramp_probabilities(
    capacity_factor: xr.DataArray,
    ramp: float = RAMP_CF,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Share of members whose capacity factor rises, and falls, by >= `ramp` in each 6 h step."""
    change = capacity_factor.diff("time")
    return (change >= ramp).mean("member"), (change <= -ramp).mean("member")


def risk_table(site: xr.Dataset, cut_out: float = turbine.IEA_15MW.cut_out) -> pd.DataFrame:
    """Per site over the whole forecast: capacity factor, its spread, chance of cut-out, ramps."""
    ramp_up, ramp_down = ramp_probabilities(site.cf)
    mean_cf = site.cf.mean("time")   # per member
    return pd.DataFrame({
        "mean CF": mean_cf.mean("member").to_series(),
        "P10 CF": mean_cf.quantile(0.1, "member").drop_vars("quantile").to_series(),
        "P90 CF": mean_cf.quantile(0.9, "member").drop_vars("quantile").to_series(),
        "P(cut-out at any step)": (site.ws_hub >= cut_out).any("time").mean("member").to_series(),
        "max P(ramp up)": ramp_up.max("time").to_series(),
        "max P(ramp down)": ramp_down.max("time").to_series(),
    })


def area_mean(field: xr.DataArray) -> xr.DataArray:
    """Mean over the box, weighted by the area of each grid cell."""
    return field.weighted(np.cos(np.deg2rad(field.lat))).mean(("lat", "lon"))


def spread_growth(fields: xr.Dataset) -> xr.DataArray:
    """Ensemble standard deviation of 100 m speed, averaged over the box, per lead time."""
    return area_mean(fields.ws100.std("member", ddof=1))


# --- Against IFS analyses ------------------------------------------------------------------

def _fair_crps(ens: xr.DataArray, analysis: xr.DataArray) -> xr.DataArray:
    return xr.apply_ufunc(ensemble.fair_crps, ens, analysis, input_core_dims=[["member"], []])


def grid_scores(ens: xr.DataArray, analysis: xr.DataArray) -> xr.Dataset:
    """Fair CRPS, ensemble-mean RMSE and spread over the box, per lead time."""
    members = ens.sizes["member"]
    squared_error = (ens.mean("member") - analysis) ** 2
    # sqrt((m+1)/m) * spread matches the ensemble-mean RMSE for a reliable ensemble
    # (Fortin et al. 2014)
    inflation = np.sqrt((members + 1) / members)
    return xr.Dataset({
        "crps": area_mean(_fair_crps(ens, analysis)),
        "rmse": np.sqrt(area_mean(squared_error)),
        "spread": np.sqrt(area_mean(ens.var("member", ddof=1))) * inflation,
    })


def rank_histogram(ens: xr.DataArray, analysis: xr.DataArray) -> np.ndarray:
    """Share of grid-point times at which the analysis has each rank among the members."""
    ranks = (ens < analysis).sum("member").values.ravel()
    return np.bincount(ranks, minlength=ens.sizes["member"] + 1) / ranks.size


def verify(
    runs: dict[str, xr.Dataset | None]
) -> tuple[dict[str, xr.Dataset], dict[str, np.ndarray]] | None:
    """100 m speed of both ensembles against the IFS analyses: scores per lead and rank histograms.

    None while the analyses are not made yet (the start date must be 5 days old).
    """
    analysis = runs["ifs-analysis"]
    if analysis is None:
        return None
    truth = wind.speed(analysis["100u"], analysis["100v"])
    forecasts = {
        "AIFS ENS": runs["aifs-ens-v2"],
        "IFS ENS": runs["ifs-ens"],
    }
    scores, ranks = {}, {}
    for name, run in forecasts.items():
        speed = wind.speed(run["100u"], run["100v"])
        scores[name] = grid_scores(speed, truth)
        ranks[name] = rank_histogram(speed, truth)
    return scores, ranks


def mean_scores(scores: dict[str, xr.Dataset]) -> pd.DataFrame:
    """The scores of `verify` averaged over the lead times, a row per ensemble."""
    return pd.DataFrame({name: score.mean("time").to_pandas() for name, score in scores.items()}).T
