"""Tables for `power_quantiles.ipynb`: the probabilistic weather-to-power models
(`ukwind.energy.quantile_models`) against each other and the power curves, on the same half
hours.

`table` is `quantile_models.load()`, `folds` `quantile_models.load_folds()`. Scores are in % of
capacity. A curve gives one value, so its CRPS is its absolute error; a quantile model's
CRPS comes from its quantiles (`quantile_models.quantile_crps`), its MAE from its median and
its bias and RMSE from its mean (the mean of its quantiles). Every model in a table is scored
on the same half hours: those where all of them have a value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ukwind.data.twp import build as twp_build
from ukwind.energy import quantile_models


PERCENT = 100.0
CURVES = {
    "model_mw": "TWP curve",
    "fitted_mw": "fitted curve, month held out",
    "fitted_ordered_mw": "fitted curve, months before",
}
QUANTILE_MODELS = {
    "binned": "binned quantiles",
    "idr": "IDR",
    "forest_hub": "forest, hub wind",
    "forest": "forest",
    "catboost_global": "CatBoost, one model",
    "catboost_unit": "CatBoost, per unit",
}
# The models that learn from more than the hub wind of one farm, and report input importances
LEARNED = ["forest_hub", "forest", "catboost_global", "catboost_unit"]
LABELS = CURVES | QUANTILE_MODELS
# Every modelled unit has a fitted curve; only some have a TWP curve
EVERY_UNIT = ["fitted_mw", "fitted_ordered_mw", *QUANTILE_MODELS]
TWP_UNITS = ["model_mw", *EVERY_UNIT]
# What CatBoost is compared with: the curve and its quantiles, from the same months
REFERENCE = "fitted_ordered_mw"
PROBABILISTIC_REFERENCE = "binned"
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 0
# The central interval of the quantiles: from the lowest to the highest level
INTERVAL = (quantile_models.QUANTILES[0], quantile_models.QUANTILES[-1])


def _quantiles(table: pd.DataFrame, model: str) -> np.ndarray:
    """(rows, levels) capacity factors of a quantile model."""
    columns = [f"{model}_{column}" for column in quantile_models.QUANTILE_COLUMNS]
    return table[columns].to_numpy(dtype=float) / table.capacity.to_numpy()[:, None]


def _observed(table: pd.DataFrame) -> np.ndarray:
    return (table.metered_mw / table.capacity).to_numpy(dtype=float)


def point_cf(table: pd.DataFrame, model: str, median: bool = False) -> np.ndarray:
    """A model's single value as a capacity factor: a curve's output, or a quantile model's
    mean (or `median`: the mean of its two middle quantiles).
    """
    if model in CURVES:
        return (table[model] / table.capacity).to_numpy(dtype=float)
    quantiles = _quantiles(table, model)
    if median:
        middle = quantile_models.QUANTILE_COUNT // 2
        return quantiles[:, middle - 1:middle + 1].mean(axis=1)
    return quantiles.mean(axis=1)


def crps(table: pd.DataFrame, model: str) -> np.ndarray:
    """Each half hour's CRPS (capacity factor) of a model."""
    if model in CURVES:
        return np.abs(point_cf(table, model) - _observed(table))
    return quantile_models.quantile_crps(_quantiles(table, model), _observed(table))


def common(table: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """The rows where every model of `models` has a value, with a `location` column."""
    has_all = np.ones(len(table), dtype=bool)
    for model in models:
        has_all &= np.isfinite(crps(table, model))
    rows = table[has_all]
    location = np.where(rows.offshore.astype(bool), "offshore", "onshore")
    return rows.assign(location=location)


def _scores(rows: pd.DataFrame, model: str) -> dict[str, float]:
    observed = _observed(rows)
    error = point_cf(rows, model) - observed
    out = {
        "CRPS %": PERCENT * crps(rows, model).mean(),
        "MAE %": PERCENT * np.abs(point_cf(rows, model, median=True) - observed).mean(),
        "RMSE %": PERCENT * np.sqrt((error**2).mean()),
        "bias %": PERCENT * error.mean(),
    }
    if model not in CURVES:
        quantiles = _quantiles(rows, model)
        inside = (observed >= quantiles[:, 0]) & (observed <= quantiles[:, -1])
        out["in interval %"] = PERCENT * inside.mean()
        out["interval width %"] = PERCENT * (quantiles[:, -1] - quantiles[:, 0]).mean()
    return out


def _locations(rows: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    return [("all", rows), *rows.groupby("location")]


def scores(table: pd.DataFrame, models: list[str] = EVERY_UNIT,
           labels: dict[str, str] = LABELS) -> pd.DataFrame:
    """Per location (all, onshore, offshore) and model: the half hours and units, CRPS, MAE,
    RMSE and bias [% of capacity], and for a quantile model the share of half hours inside its
    central interval (`INTERVAL`, ideally its width in probability) and the interval's mean
    width. Models are named by `labels`.
    """
    rows = common(table, models)
    out = {}
    for location, rows_of in _locations(rows):
        for model in models:
            counts = {"half hours": len(rows_of), "units": rows_of.unit.nunique()}
            out[(location, labels[model])] = counts | _scores(rows_of, model)
    frame = pd.DataFrame.from_dict(out, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["location", "model"])
    return frame


def day_bootstrap(days: pd.Series, difference: np.ndarray) -> tuple[float, float]:
    """95 % interval of the mean of `difference`, resampling whole days (half hours of one day
    are not independent).
    """
    totals = pd.DataFrame({"day": days.to_numpy(), "sum": difference, "count": 1})
    per_day = totals.groupby("day")[["sum", "count"]].sum().to_numpy()
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    picks = generator.integers(0, len(per_day), size=(BOOTSTRAP_SAMPLES, len(per_day)))
    sampled = per_day[picks].sum(axis=1)
    means = sampled[:, 0] / sampled[:, 1]
    return tuple(np.percentile(means, [2.5, 97.5]))


def gaps(table: pd.DataFrame, reference: str = REFERENCE,
         compared: list[str] | None = None) -> pd.DataFrame:
    """Per location and model of `compared` (every quantile model by default): its mean CRPS
    minus the reference's [% of capacity] (negative is better), with a 95 % interval from
    resampling days, on the half hours of `scores`.
    """
    rows = common(table, EVERY_UNIT)
    compared = compared or [model for model in QUANTILE_MODELS if model != reference]
    out = {}
    for location, rows_of in _locations(rows):
        baseline = crps(rows_of, reference)
        days = rows_of.time.dt.floor("D")
        for model in compared:
            difference = PERCENT * (crps(rows_of, model) - baseline)
            low, high = day_bootstrap(days, difference)
            out[(location, LABELS[model])] = {
                "gap": difference.mean(), "low": low, "high": high,
            }
    frame = pd.DataFrame.from_dict(out, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["location", "model"])
    return frame


def by_month(table: pd.DataFrame, models: list[str] = EVERY_UNIT,
             labels: dict[str, str] = LABELS) -> pd.DataFrame:
    """Mean CRPS [% of capacity] per test month and model, with the half hours scored."""
    rows = common(table, models)
    frame = pd.DataFrame({labels[model]: PERCENT * crps(rows, model) for model in models})
    frame["month"] = rows.month.to_numpy()
    out = frame.groupby("month").mean()
    out.insert(0, "half hours", frame.groupby("month").size())
    return out


def by_unit(table: pd.DataFrame, models: list[str] = EVERY_UNIT) -> pd.DataFrame:
    """Per unit: its location, capacity, half hours and each model's mean CRPS [%]."""
    rows = common(table, models)
    frame = pd.DataFrame({LABELS[model]: PERCENT * crps(rows, model) for model in models})
    frame["unit"] = rows.unit.to_numpy()
    out = frame.groupby("unit").mean()
    facts = rows.groupby("unit").agg(
        location=("location", "first"), capacity=("capacity", "first"),
        half_hours=("time", "size"),
    )
    return facts.join(out)


def units_better(units: pd.DataFrame, reference: str = REFERENCE) -> pd.DataFrame:
    """Per location and quantile model: the share of units (of `by_unit`) whose CRPS is below
    the reference's (the reference itself, if a quantile model, at 0).
    """
    out = {}
    groups = [("all", units), *units.groupby("location")]
    for location, units_of in groups:
        for model in QUANTILE_MODELS:
            better = units_of[LABELS[model]] < units_of[LABELS[reference]]
            out[(location, LABELS[model])] = {
                "units": len(units_of), "better %": PERCENT * better.mean(),
            }
    frame = pd.DataFrame.from_dict(out, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["location", "model"])
    return frame


def fleet(table: pd.DataFrame, models: list[str] = EVERY_UNIT) -> pd.DataFrame:
    """Scores [% of capacity] of the fleet sum in each half hour over the units scored in it:
    MAE, RMSE, bias and correlation of each model's single value (a quantile model's mean).
    Quantiles do not add up, so a quantile model has no fleet CRPS here.
    """
    rows = common(table, models)
    capacity = rows.groupby("time").capacity.sum()
    metered = rows.groupby("time").metered_mw.sum() / capacity
    out = {}
    for model in models:
        model_mw = pd.Series(point_cf(rows, model) * rows.capacity.to_numpy(), index=rows.index)
        model_cf = model_mw.groupby(rows.time).sum() / capacity
        error = model_cf - metered
        out[LABELS[model]] = {
            "half hours": len(error),
            "MAE %": PERCENT * error.abs().mean(),
            "RMSE %": PERCENT * np.sqrt((error**2).mean()),
            "bias %": PERCENT * error.mean(),
            "correlation": model_cf.corr(metered),
        }
    return pd.DataFrame.from_dict(out, orient="index").rename_axis("model")


def rank_histogram(table: pd.DataFrame) -> pd.DataFrame:
    """Per quantile model and location: the share of half hours whose metered output falls in
    each interval between consecutive quantiles (below the first and above the last at the
    ends), and the share a calibrated model would have. An output equal to some quantiles goes
    to one of their intervals at random.
    """
    rows = common(table, EVERY_UNIT)
    edges = np.concatenate([[0.0], quantile_models.QUANTILES, [1.0]])
    expected = np.diff(edges)
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    out = {}
    for location, rows_of in _locations(rows):
        observed = _observed(rows_of)[:, None]
        for model in QUANTILE_MODELS:
            quantiles = _quantiles(rows_of, model)
            # Where the output equals quantiles (an idle unit at 0), any of their intervals
            above = (observed > quantiles).sum(axis=1)
            ties = (observed == quantiles).sum(axis=1)
            interval = above + np.floor(generator.random(len(above)) * (ties + 1)).astype(int)
            counts = np.bincount(interval, minlength=len(expected))
            out[(location, LABELS[model])] = counts / counts.sum()
    out[("expected", "calibrated")] = expected
    frame = pd.DataFrame.from_dict(out, orient="index")
    frame.columns.name = "interval"
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["location", "model"])
    return frame


def importances(folds: pd.DataFrame) -> pd.DataFrame:
    """The mean importance of each input [%] per model over its folds (and units)."""
    columns = [column for column in folds.columns if column.startswith("importance_")]
    learned = folds[folds.model.isin(LEARNED)]
    means = learned.groupby("model")[columns].mean().T
    means.index = means.index.str.removeprefix("importance_")
    ordered = [model for model in LEARNED if model in means.columns]
    return means[ordered].rename(columns=QUANTILE_MODELS).rename_axis("input")


def settings(folds: pd.DataFrame) -> pd.DataFrame:
    """How often each value of the tuned setting (`quantile_models.SETTINGS`) was chosen,
    per model and fold (and farm or unit).
    """
    tuned = folds[folds.model.isin(quantile_models.SETTINGS)]
    counts = tuned.groupby(["model", "setting"]).size().rename("folds").reset_index()
    counts["setting name"] = counts.model.map(lambda model: quantile_models.SETTINGS[model][0])
    counts["model"] = counts.model.map(QUANTILE_MODELS)
    return counts.set_index(["model", "setting name", "setting"])


def unit_name(unit: str) -> str:
    """A unit's name and code, for a figure title."""
    turbines = twp_build.load()
    return f"{turbines.loc[unit, 'name']} ({unit})"


def unit_window(table: pd.DataFrame, unit: str, start: str, days: int) -> pd.DataFrame:
    """One unit's half hours from `start` for `days` days, every half hour present (NaN where
    not scored): metered output, the curves and the quantiles [% of capacity].
    """
    rows = table[table.unit == unit].set_index("time").sort_index()
    times = pd.date_range(start, periods=days * 48, freq="30min")
    rows = rows.reindex(times)
    capacity = table.loc[table.unit == unit, "capacity"].iloc[0]
    columns = ["metered_mw", *CURVES]
    columns += [f"{model}_{column}" for model in QUANTILE_MODELS
                for column in quantile_models.QUANTILE_COLUMNS]
    return PERCENT * rows[columns] / capacity
