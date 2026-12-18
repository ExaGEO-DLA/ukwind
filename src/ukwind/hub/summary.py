"""Tables for `hub_height_methods.ipynb` and `hub_height_validation.ipynb`, from `ukwind.hub.build`.

`ds` is `build.load()` (one month) or `build.load_months()` (several, for the validation
notebook), `refs` is `methods.references(ds)` and `common` is `methods.all_references(refs)`,
the cell-hours that are scored. Error is estimate − reference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

# profiles.STABILITY_ORDER is used from the notebook
from ukwind.hub import levels, methods, profiles  # noqa: F401
from ukwind.hub.methods import HUB, LABELS


REFERENCE_PAIRS = [
    ("ref_cerra", "ref_era5_ml"), ("ref_ukv", "ref_era5_ml"), ("ref_ukv", "ref_cerra"),
]
# name of each reference's profile in the store, and of its height dimension
PROFILES = {
    "ref_era5_ml": ("ml_ws", "height"),
    "ref_cerra": ("cerra_ws", "cerra_height"),
    "ref_ukv": ("ukv_ws", "ukv_height"),
}
# The methods shown where the notebook breaks scores down, and the ones it maps
KEY_METHODS = [
    "pow_1/7", "log_neutral", "most_bh91", "most_linear", "gryning", "persist_100", "pow_dynamic",
    "log_fit_z0", "most_bh91_100", "gryning_100", "pl_era5", "pl_aifs", "rf_alpha", "rf_increment",
]
MAP_METHODS = ["pow_1/7", "most_bh91", "pow_dynamic", "pl_aifs", "rf_alpha", "persist_100"]
FORECAST_METHODS = ["pow_dynamic", "pl_aifs", "persist_100"]
AIFS_LAYER = "AIFS: 10 m, 100 m + 1000/925 hPa"
SHEAR_LOW = "α 10→100 m"
SHEAR_HUB = "α 100→150 m (ERA5 model levels)"
QUANTILES = {"5%": 0.05, "median": 0.5, "95%": 0.95}


def present(names: list[str], estimates: xr.Dataset) -> list[str]:
    """The `names` that `estimates` has (the ML methods are missing until they are trained)."""
    return [name for name in names if name in estimates]


# --- Data and the scoring mask -------------------------------------------------------------

def coverage(refs: xr.Dataset, common: xr.DataArray) -> pd.DataFrame:
    """Share of cell-hours each reference has, and that all of them have."""
    shares = {LABELS[name]: float(np.isfinite(refs[name]).mean()) for name in refs}
    shares["all three"] = float(common.mean())
    return pd.DataFrame(shares, index=["share of cell-hours"])


def mean_reference_speed(refs: xr.Dataset, common: xr.DataArray) -> pd.DataFrame:
    """Mean hub-height speed of each reference over the scored cell-hours."""
    means = refs.where(common).mean(("time", "lat", "lon")).to_pandas()
    return means.rename(LABELS).to_frame(f"mean {HUB:.0f} m speed [m/s]")


# --- Where the hub height sits in each vertical grid ---------------------------------------

def model_level_heights(ds: xr.Dataset, first: int = 129, last: int = 135) -> pd.DataFrame:
    """Height above ground of the ERA5 model levels around the hub: standard and this month."""
    heights = ds.ml_h.sel(ml_level=slice(first, last))
    table = heights.quantile(list(QUANTILES.values()), dim=("time", "lat", "lon")).to_pandas().T
    table.columns = list(QUANTILES)
    table.insert(
        0,
        "standard atmosphere",
        ds.ml_level_h_standard.sel(ml_level=slice(first, last)).to_pandas(),
    )
    return table


def pressure_level_heights(ds: xr.Dataset) -> pd.DataFrame:
    """Per pressure level: share of cell-hours below ground, and its height above ground [m]."""
    heights = ds.pl_h.where(np.isfinite(ds.sp))
    rows = {}
    for level in ds.plev.values:
        height = heights.sel(plev=level)
        rows[f"{level} hPa"] = {"below ground": float(height.isnull().mean())}
        for name, quantile in QUANTILES.items():
            rows[f"{level} hPa"][name] = float(height.quantile(quantile))
    return pd.DataFrame(rows).T


def _surface_and_pressure_heights(ds: xr.Dataset, pressure_levels: list[int]) -> np.ndarray:
    """Heights of the 10 m and 100 m winds and of `pressure_levels`, stacked on a last axis."""
    fixed = np.stack([np.full(ds.u10.shape, 10.0), np.full(ds.u10.shape, 100.0)], axis=-1)
    pressure = ds.pl_h.sel(plev=pressure_levels).transpose("time", "lat", "lon", "plev").values
    return np.concatenate([fixed, pressure], axis=-1)


def layers_around_hub(ds: xr.Dataset) -> dict[str, np.ndarray]:
    """Thickness [m] of the layer containing the hub height, per set of levels: (time, lat, lon)."""
    model_levels = ds.ml_h.transpose("time", "lat", "lon", "ml_level").values
    era5_levels = _surface_and_pressure_heights(ds, list(ds.plev.values))
    aifs_levels = _surface_and_pressure_heights(ds, methods.AIFS_LEVELS)
    return {
        "ERA5 model levels": levels.layer_around(model_levels, HUB),
        "ERA5 10 m, 100 m + 1000–900 hPa": levels.layer_around(era5_levels, HUB),
        AIFS_LAYER: levels.layer_around(aifs_levels, HUB),
    }


def layer_thickness(layers: dict[str, np.ndarray]) -> pd.DataFrame:
    """5 %, median and 95 % of the thickness of the layer that contains the hub height."""
    table = pd.DataFrame(
        {name: np.nanpercentile(layer, [5, 50, 95]) for name, layer in layers.items()},
        index=list(QUANTILES),
    )
    return table.T.rename_axis(f"layer containing {HUB:.0f} m [m]")


def below_ground_share(ds: xr.Dataset, level: int = 1000) -> xr.DataArray:
    """Share of hours [%] in which pressure `level` is below the ground, per cell."""
    return ds.pl_h.sel(plev=level).isnull().mean("time") * 100


def median_layer(ds: xr.Dataset, layer: np.ndarray) -> xr.DataArray:
    """Median over time of a layer thickness of `layers_around_hub`, per cell."""
    return xr.DataArray(np.nanmedian(layer, axis=0), coords={"lat": ds.lat, "lon": ds.lon})


def diagnostic_check(ds: xr.Dataset) -> pd.DataFrame:
    """ERA5's 10 m and 100 m wind diagnostics against its model levels at the same height."""
    rows = {}
    for height in (100, 10):
        difference = ds.ml_ws.sel(height=float(height)) - methods.speed(ds, height)
        rows[f"model levels at {height} m − the {height} m diagnostic"] = {
            "mean": float(difference.mean()),
            "mean |difference|": float(abs(difference).mean()),
            "99th percentile |difference|": float(abs(difference).quantile(0.99)),
        }
    return pd.DataFrame(rows).T


# --- The references against each other -----------------------------------------------------

def reference_differences(refs: xr.Dataset, common: xr.DataArray) -> pd.DataFrame:
    """Bias, RMSE and correlation between each pair of references."""
    rows = {}
    for first, second in REFERENCE_PAIRS:
        difference = (refs[first] - refs[second]).where(common)
        rows[f"{LABELS[first]} − {LABELS[second]}"] = {
            "bias": float(difference.mean()),
            "rmse": float(np.sqrt((difference**2).mean())),
            "r": float(xr.corr(refs[first].where(common), refs[second].where(common))),
        }
    return pd.DataFrame(rows).T


def reference_means(refs: xr.Dataset, common: xr.DataArray) -> dict[str, xr.DataArray]:
    """Time-mean hub-height speed of each reference, per cell."""
    return {LABELS[name]: refs[name].where(common).mean("time") for name in refs}


def reference_mean_differences(refs: xr.Dataset, common: xr.DataArray) -> dict[str, xr.DataArray]:
    """Time-mean difference between each pair of references, per cell."""
    differences = {}
    for first, second in REFERENCE_PAIRS:
        difference = refs[first] - refs[second]
        differences[f"{LABELS[first]} − {LABELS[second]}"] = difference.where(common).mean("time")
    return differences


def regime_profiles(ds: xr.Dataset, surface: xr.DataArray, night: xr.DataArray,
                    common: xr.DataArray) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Mean wind profile of each reference over land and sea, by day and by night.

    regime -> reference -> (heights, mean speeds).
    """
    regimes = {
        "land, day": (surface == "land") & ~night,
        "land, night": (surface == "land") & night,
        "sea, day": (surface == "sea") & ~night,
        "sea, night": (surface == "sea") & night,
    }
    result = {}
    for regime, where in regimes.items():
        result[regime] = {}
        for name, (variable, dim) in PROFILES.items():
            mean = ds[variable].where(where & common).mean(("time", "lat", "lon"))
            result[regime][name] = (ds[variable][dim].values, mean.values)
    return result


# --- Stability -----------------------------------------------------------------------------

def stability_shares(surface: xr.DataArray, stability: xr.DataArray) -> pd.DataFrame:
    """Share of cell-hours in each stability class, per surface."""
    shares = pd.crosstab(surface.values.ravel(), stability.values.ravel(), normalize="index",
                         rownames=["surface"], colnames=["stability"])
    return shares[profiles.STABILITY_ORDER]


def shear(ds: xr.Dataset, refs: xr.Dataset, surface: xr.DataArray, stability: xr.DataArray,
          night: xr.DataArray, min_speed: float = 2) -> pd.DataFrame:
    """Shear exponent below and above 100 m, per cell-hour with a 100 m speed >= `min_speed`."""
    speed_10 = methods.speed(ds, 10)
    speed_100 = methods.speed(ds, 100)
    shear_below_100 = profiles.shear_exponent(speed_10, 10.0, speed_100, 100.0)
    shear_above_100 = profiles.shear_exponent(speed_100, 100.0, refs["ref_era5_ml"], HUB)
    frame = pd.DataFrame({
        "surface": surface.values.ravel(),
        "stability": stability.values.ravel(),
        "night": night.values.ravel(),
        SHEAR_LOW: shear_below_100.values.ravel(),
        SHEAR_HUB: shear_above_100.values.ravel(),
        "ws100": speed_100.values.ravel(),
    })
    return frame[frame.ws100 >= min_speed]


def shear_by_stability(frame: pd.DataFrame) -> pd.DataFrame:
    """Median shear exponents per stability class and surface."""
    medians = frame.groupby(["surface", "stability"])[[SHEAR_LOW, SHEAR_HUB]].median()
    return medians.unstack("surface").reindex(profiles.STABILITY_ORDER)


def shear_by_night(frame: pd.DataFrame) -> pd.DataFrame:
    """Median shear exponents by surface, for day and night."""
    return frame.groupby(["surface", "night"])[[SHEAR_LOW, SHEAR_HUB]].median()


# --- Scores --------------------------------------------------------------------------------

def score_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bias, RMSE and correlation of every method against every reference.

    Best first against ERA5 model levels. `tables` is reference id -> `methods.score_table`.
    The `AIFS` column marks the methods that need only what AIFS outputs.
    """
    summary = pd.concat(
        {LABELS[ref]: table[["bias", "rmse", "r"]] for ref, table in tables.items()}, axis=1,
    )
    needs_only_aifs = methods.method_table()["aifs"].reindex(summary.index)
    summary.insert(0, ("AIFS", ""), needs_only_aifs.map({True: "yes", False: ""}))
    summary.index = [LABELS[method] for method in summary.index]
    return summary.sort_values((LABELS["ref_era5_ml"], "rmse"))


def rmse_maps(
    estimates: xr.Dataset,
    ref: xr.DataArray,
    common: xr.DataArray,
    names: list[str],
) -> dict[str, xr.DataArray]:
    """RMSE over time of each of `names` against `ref`, per cell."""
    return {
        LABELS[name]: np.sqrt(((estimates[name] - ref) ** 2).where(common).mean("time"))
        for name in names
    }


# --- Low-level jets ------------------------------------------------------------------------

def jets(ds: xr.Dataset) -> dict[str, xr.DataArray]:
    """Where each reference's profile has a low-level jet (`methods.low_level_jet`)."""
    return {
        name: methods.low_level_jet(ds[variable], dim)
        for name, (variable, dim) in PROFILES.items()
    }


def jet_shares(
    jet: dict[str, xr.DataArray],
    surface: xr.DataArray,
    common: xr.DataArray,
) -> pd.DataFrame:
    """Share of cell-hours with a jet in each reference, per surface."""
    shares = {}
    for name, flagged in jet.items():
        shares[LABELS[name]] = {
            kind: float(flagged.where(common & (surface == kind)).mean())
            for kind in ("land", "coast", "sea")
        }
    return pd.DataFrame(shares)


def jet_frequency(jet: dict[str, xr.DataArray], common: xr.DataArray) -> dict[str, xr.DataArray]:
    """Share of hours [%] with a jet in each reference, per cell."""
    return {LABELS[name]: flagged.where(common).mean("time") * 100 for name, flagged in jet.items()}


def strongest_jet(ds: xr.Dataset, era5_jet: xr.DataArray, common: xr.DataArray,
                  estimates: xr.Dataset) -> tuple[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """The strongest jet of the month in the ERA5 profile: when and where, and every profile there.

    The last profile is what a power law through ERA5's 10 m and 100 m winds gives.
    """
    strength = (ds.ml_ws.max("height") - ds.ml_ws.sel(height=500.0)).where(era5_jet & common)
    cell = {dim: int(index) for dim, index in strength.argmax(...).items()}
    point = ds.isel(cell)
    longitude = float(point.lon)
    where = (f"{pd.Timestamp(point.time.values):%Y-%m-%d %H} UTC at {float(point.lat):.2f}°N "
             f"{abs(longitude):.2f}°{'E' if longitude >= 0 else 'W'}")
    power_law = [float(methods.speed(ds, 10).isel(cell)), float(methods.speed(ds, 100).isel(cell)),
                 float(estimates["pow_dynamic"].isel(cell))]
    profiles_there = {
        "ERA5 model levels": (ds.height.values, point.ml_ws.values),
        "CERRA": (ds.cerra_height.values, point.cerra_ws.values),
        "UKV": (ds.ukv_height.values, point.ukv_ws.values),
        "ERA5 10/100 m + power law": (np.array([10, 100, HUB]), np.array(power_law)),
    }
    return where, profiles_there


# --- The 100 -> 150 m step inside each model -----------------------------------------------

def inside_each_model(ds: xr.Dataset, refs: xr.Dataset, common: xr.DataArray) -> pd.DataFrame:
    """Bias and RMSE of the two-height methods fed with each model's own low and 100 m wind."""
    # CERRA's lowest level is 15 m
    low_heights = {"ref_era5_ml": 10.0, "ref_cerra": 15.0, "ref_ukv": 10.0}
    tables = {}
    for name, (variable, dim) in PROFILES.items():
        low = ds[variable].sel({dim: low_heights[name]})
        at_100 = ds[variable].sel({dim: 100.0})
        estimates = methods.speed_only_estimates(low, low_heights[name], at_100)
        estimates = estimates.drop_vars(["height", "cerra_height", "ukv_height"], errors="ignore")
        label = "ERA5 model levels" if name == "ref_era5_ml" else LABELS[name]
        tables[label] = methods.score_table(estimates, refs[name], common)[["bias", "rmse"]]
    table = pd.concat(tables, axis=1)
    table.index = [LABELS[method] for method in table.index]
    return table


# --- AIFS forecasts ------------------------------------------------------------------------

def forecast_rmse(
    ds: xr.Dataset,
    refs: xr.Dataset,
    forecasts: xr.Dataset,
) -> dict[str, pd.DataFrame]:
    """RMSE per lead time of the AIFS-ready methods on the AIFS forecasts, against each reference.

    The table against ERA5 model levels also has `u100`: the forecast 100 m speed against ERA5's.
    """
    lead = forecasts["lead"].broadcast_like(forecasts["pow_dynamic"])
    tables = {}
    for name in refs:
        truth = methods.at_valid_times(refs[name], forecasts)
        tables[name] = methods.scores_by(forecasts[methods.AIFS_METHODS], truth, lead, "rmse")
    era5_100m = methods.at_valid_times(methods.speed(ds, 100), forecasts)
    scores_100m = methods.scores_by(forecasts[["u100"]], era5_100m, lead, "rmse")
    tables["ref_era5_ml"]["u100"] = scores_100m["u100"]
    return tables


def forecast_period(forecasts: xr.Dataset) -> str:
    """The start dates and members of the forecasts, for a subtitle."""
    starts = pd.DatetimeIndex(forecasts.init.values)
    return (f"{starts.size} starts, {starts[0].day} to {starts[-1].day} {starts[-1]:%B %Y}; "
            f"ensemble mean of {forecasts.attrs['members']} members")


def forecast_summary(forecast_tables: dict[str, pd.DataFrame], tables: dict[str, pd.DataFrame],
                     leads: tuple[int, ...] = (6, 24, 48, 72, 120)) -> pd.DataFrame:
    """RMSE of the ensemble-mean hub-height wind at a few lead times, and with ERA5 inputs."""
    parts = {LABELS[ref]: table.loc[list(leads), FORECAST_METHODS].rename(columns=LABELS)
             for ref, table in forecast_tables.items()}
    summary = pd.concat(parts, axis=1)
    summary.index = [f"{lead} h" for lead in summary.index]
    summary.loc["ERA5 inputs (section 6)"] = [
        tables[ref].loc[method, "rmse"]
        for ref in forecast_tables
        for method in FORECAST_METHODS
    ]
    return summary


# --- Across months (hub_height_validation.ipynb) -------------------------------------------
# There `ds` is `build.load_months()`, several months joined along time.

# Every AIFS-ready method, plus Gryning anchored at 100 m, the physics with the smallest bias
VALIDATION_METHODS = [
    "persist_100", "pow_1/7", "pow_dynamic", "log_fit_z0", "gryning_100", "pl_aifs",
    "rf_alpha", "rf_increment", "rf_alpha_ukv", "rf_increment_ukv",
]
# The predictors whose range decides whether a forest extrapolates
RANGE_FEATURES = {
    "ws100": "100 m wind",
    "alpha_10_100": SHEAR_LOW,
    "t2m_minus_skt": "2 m − skin temperature",
}


def coverage_by_month(refs: xr.Dataset, common: xr.DataArray) -> pd.DataFrame:
    """`coverage` for each month of the store: one row per month."""
    rows = {}
    for month, in_month in methods.month_masks(refs).items():
        hours = in_month.values
        rows[month] = coverage(refs.isel(time=hours), common.isel(time=hours)).iloc[0]
    return pd.DataFrame(rows).T


def month_contrast(ds: xr.Dataset, common: xr.DataArray) -> pd.DataFrame:
    """How the months differ in what drives the 100 → 150 m step, over the scored cell-hours."""
    ws10 = methods.speed(ds, 10)
    ws100 = methods.speed(ds, 100)
    shear_below_100 = profiles.shear_exponent(ws10, 10.0, ws100, 100.0)
    strong = ws100 >= methods.STRONG_WIND
    very_stable = methods.stability(ds) == "very stable"
    # The shear exponent is noise at near-calm 100 m wind
    land_night = (methods.surface_class(ds) == "land") & methods.is_night(ds) & (ws100 >= 2)
    rows = {}
    for month, in_month in methods.month_masks(ds).items():
        scored = common & in_month
        speeds = ws100.where(scored).values
        night_shear = shear_below_100.where(scored & land_night).values
        rows[month] = {
            "mean 100 m wind [m/s]": float(np.nanmean(speeds)),
            "99th percentile [m/s]": float(np.nanquantile(speeds, 0.99)),
            f"share ≥ {methods.STRONG_WIND:.0f} m/s": float(strong.where(scored).mean()),
            "share very stable": float(very_stable.where(scored).mean()),
            f"median {SHEAR_LOW}, land at night": float(np.nanmedian(night_shear)),
        }
    return pd.DataFrame(rows).T


def training_range(ds: xr.Dataset, common: xr.DataArray, low: float = 0.01,
                   high: float = 0.99) -> pd.DataFrame:
    """Share of each month's scored cell-hours with a predictor outside the other months' range.

    The range is the `low`-`high` quantiles of the other months: the cases where a forest
    trained on those months (`folds="space+time"`) has to extrapolate.
    """
    X = methods.features(ds)[list(RANGE_FEATURES)]
    rows = {}
    for month, in_month in methods.month_masks(ds).items():
        here = common & in_month
        other = common & ~in_month
        outside_any = xr.zeros_like(here)
        row = {}
        for name, label in RANGE_FEATURES.items():
            lowest, highest = np.nanquantile(X[name].where(other).values, [low, high])
            outside = (X[name] < lowest) | (X[name] > highest)
            row[label] = float(outside.where(here).mean())
            outside_any = outside_any | outside
        row["any of them"] = float(outside_any.where(here).mean())
        rows[month] = row
    return pd.DataFrame(rows).T


def fold_comparison(by_folds: dict[str, xr.Dataset], refs: xr.Dataset,
                    common: xr.DataArray) -> pd.DataFrame:
    """RMSE of every forest per month and reference, with each fold scheme, and the difference.

    `by_folds` is fold scheme (`methods.FOLD_SCHEMES`) -> out-of-fold predictions of
    `methods.ml_estimates`. The difference is what not having seen the month costs.
    """
    space, space_time = methods.FOLD_SCHEMES
    rows = {}
    for month, in_month in methods.month_masks(refs).items():
        mask = common & in_month
        for method in by_folds[space].data_vars:
            row = {}
            for ref in refs:
                for scheme in methods.FOLD_SCHEMES:
                    table = methods.score_table(by_folds[scheme][[method]], refs[ref], mask)
                    row[(LABELS[ref], scheme)] = table.loc[method, "rmse"]
                difference = row[(LABELS[ref], space_time)] - row[(LABELS[ref], space)]
                row[(LABELS[ref], "difference")] = difference
            rows[(LABELS[method], month)] = row
    table = pd.DataFrame(rows).T
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


def month_scores(estimates: xr.Dataset, refs: xr.Dataset, common: xr.DataArray,
                 names: list[str], metric: str = "rmse") -> pd.DataFrame:
    """`metric` of each of `names` (rows) per reference and month (columns)."""
    columns = {}
    for ref in refs:
        for month, in_month in methods.month_masks(refs).items():
            table = methods.score_table(estimates[names], refs[ref], common & in_month)
            columns[(LABELS[ref], month)] = table[metric]
    frame = pd.DataFrame(columns).reindex(names)
    frame.index = [LABELS[name] for name in frame.index]
    return frame


def subset_scores(estimates: xr.Dataset, ref: xr.DataArray, masks: dict[str, xr.DataArray],
                  common: xr.DataArray, metric: str = "rmse") -> pd.DataFrame:
    """`metric` of every estimate (columns) in each subset (rows) of the scored cell-hours.

    `masks` is `methods.subsets(ds)`. Each row label carries the subset's share of the scored
    cell-hours, so a row backed by few cases shows it.
    """
    rows = {}
    for name, mask in masks.items():
        selected = common & mask
        share = float(selected.sum() / common.sum())
        table = methods.score_table(estimates, ref, selected)
        rows[f"{name} ({share:.1%})"] = table[metric]
    return pd.DataFrame(rows).T[list(estimates.data_vars)]


def band_scores(estimates: xr.Dataset, ref: xr.DataArray, bands: xr.DataArray,
                common: xr.DataArray, metric: str = "rmse") -> pd.DataFrame:
    """`metric` of every estimate per ERA5 100 m wind band (`methods.speed_band`), in order."""
    table = methods.scores_by(estimates, ref, bands, metric, common)
    return table.reindex([band for band in methods.SPEED_BANDS if band in table.index])
