"""Tables for `power_input_sets.ipynb`: the forest of `ukwind.energy.input_sets` on each set of
inputs, scored as `ukwind.energy.quantile_summary` scores the models.

`table` is `input_sets.load()`, `folds` `input_sets.load_folds()`. Scores are in % of
capacity, every set on the same half hours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ukwind.data.twp import build as twp_build
from ukwind.energy import input_sets
from ukwind.energy import quantile_summary as summary


LABELS = {
    "hub": "hub wind",
    "surface": "10 and 100 m wind",
    "levels": "10 m and pressure-level wind",
    "profile": "whole wind profile",
    "stability": "profile and stability",
    "everything": "everything, with hub wind and shear",
    "quantile_models": "inputs of the model comparison",
}
SETS = list(LABELS)
# Each comparison: a set and the set it adds to, or the route it is compared with
STEPS = [
    ("surface", "hub"),
    ("levels", "hub"),
    ("levels", "surface"),
    ("profile", "surface"),
    ("profile", "levels"),
    ("stability", "profile"),
    ("everything", "stability"),
    ("quantile_models", "hub"),
]
# Onshore hubs below this sit well between the 10 and 100 m levels
LOW_HUB_M = 80.0


def scores(table: pd.DataFrame) -> pd.DataFrame:
    """Per location and set: half hours, units, CRPS, MAE, RMSE, bias, and the share inside
    and width of the 2.5-97.5 % range (`quantile_summary.scores`).
    """
    return summary.scores(table, SETS, LABELS)


def _step_name(step: tuple[str, str]) -> str:
    added, previous = step
    return f"{LABELS[added]} − {LABELS[previous]}"


def steps(table: pd.DataFrame) -> pd.DataFrame:
    """Per location and step of `STEPS`: the set's mean CRPS minus the other's [% of capacity]
    (negative: the set is better), with a 95 % interval from resampling days.
    """
    rows = summary.common(table, SETS)
    out = {}
    for location, rows_of in [("all", rows), *rows.groupby("location")]:
        days = rows_of.time.dt.floor("D")
        for step in STEPS:
            added, previous = step
            difference = summary.PERCENT * (
                summary.crps(rows_of, added) - summary.crps(rows_of, previous)
            )
            low, high = summary.day_bootstrap(days, difference)
            out[(location, _step_name(step))] = {
                "gap": difference.mean(), "low": low, "high": high,
            }
    frame = pd.DataFrame.from_dict(out, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["location", "step"])
    return frame


def by_month(table: pd.DataFrame) -> pd.DataFrame:
    """Mean CRPS [% of capacity] per test month and set."""
    return summary.by_month(table, SETS, LABELS)


def hub_band(table: pd.DataFrame) -> pd.Series:
    """Each row's kind of unit: offshore, or onshore with its hub below or above
    `LOW_HUB_M` (as `wind_turbines.parquet` gives it).
    """
    hub_height = table.unit.map(twp_build.load().hub_height_m)
    onshore = np.where(
        hub_height < LOW_HUB_M,
        f"onshore, hub below {LOW_HUB_M:.0f} m",
        f"onshore, hub {LOW_HUB_M:.0f} m or more",
    )
    band = np.where(table.offshore.astype(bool), "offshore", onshore)
    return pd.Series(band, index=table.index, name="units")


def by_hub_band(table: pd.DataFrame) -> pd.DataFrame:
    """Mean CRPS [% of capacity] per kind of unit (`hub_band`) and set, with the units and
    half hours of each kind.
    """
    rows = summary.common(table, SETS)
    band = hub_band(rows)
    frame = pd.DataFrame(
        {LABELS[name]: summary.PERCENT * summary.crps(rows, name) for name in SETS},
        index=rows.index,
    )
    out = frame.groupby(band).mean()
    out.insert(0, "half hours", band.value_counts())
    out.insert(0, "units", rows.unit.groupby(band).nunique())
    return out


def gain_by_hour(table: pd.DataFrame, added: str, previous: str) -> pd.DataFrame:
    """Per location and hour of the day: the mean CRPS of `added` minus `previous`'s
    [% of capacity], to see when a set's inputs help (night or day).
    """
    rows = summary.common(table, SETS)
    difference = summary.PERCENT * (summary.crps(rows, added) - summary.crps(rows, previous))
    frame = pd.DataFrame({
        "gap": difference,
        "hour": rows.time.dt.hour.to_numpy(),
        "location": rows.location.to_numpy(),
    })
    return frame.pivot_table(index="hour", columns="location", values="gap", aggfunc="mean")


def importances(folds: pd.DataFrame) -> pd.DataFrame:
    """The mean importance of each input [%] per set over its folds, NaN where a set lacks the
    input; inputs in the order of the largest set.
    """
    columns = [column for column in folds.columns if column.startswith("importance_")]
    means = folds.groupby("model")[columns].mean().T
    means.index = means.index.str.removeprefix("importance_")
    order = [name for name in input_sets.INPUT_SETS["everything"] if name in means.index]
    order += [name for name in means.index if name not in order]
    return means.loc[order, SETS].rename(columns=LABELS).rename_axis("input")


def leaf_sizes(folds: pd.DataFrame) -> pd.DataFrame:
    """How often each leaf size was chosen, per set (folds of ten test months)."""
    counts = folds.groupby(["model", "setting"]).size().unstack(fill_value=0)
    counts.columns = [f"leaf {int(size)}" for size in counts.columns]
    return counts.loc[SETS].rename(index=LABELS).rename_axis("set")
