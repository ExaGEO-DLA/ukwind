"""Tables for `power_ukv.ipynb`: the forest of `ukwind.energy.ukv_power` on UKV wind against
the same forest on ERA5 wind, overall and period by period.

`table` is `prepare(ukv_power.load())`, `folds` `ukv_power.load_folds()`. `prepare` keeps the
half hours every set scores and adds each set's CRPS once, since the table has two million half
hours and every table here compares the sets on them. Scores are in % of capacity, scored as
`ukwind.energy.quantile_summary` scores the models. A gap is the first set's CRPS minus the
second's: negative where the first is better.

The tables after the scores ask when the 2 km wind helps, the questions of the supervisors'
meeting of 14/12/2026: where the two winds agree and disagree, and which the metered output
sides with; in which air (the 10-100 m shear, the hour of the day) and weather (wind speed,
fast changes of wind); whether the large errors are the same for both, as an error in the
timing of a front would be; and day by day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ukwind.data.twp import build as twp_build
from ukwind.energy import forecast_wind, quantile_models
from ukwind.energy import quantile_summary as summary


LABELS = {
    "era5_hub": "ERA5 hub wind",
    "ukv_hub": "UKV hub wind",
    "era5_10m": "ERA5 10 m wind",
    "ukv_10m": "UKV 10 m wind",
    "era5_surface": "ERA5 10 and 100 m wind",
    "ukv_surface": "UKV 10 and 100 m wind",
    "ukv_profile": "UKV 10-300 m profile",
    "both": "ERA5 and UKV 10 and 100 m wind",
}
SETS = list(LABELS)
# Each comparison: a set and the set it is compared with
PAIRS = [
    ("ukv_hub", "era5_hub"),
    ("ukv_10m", "era5_10m"),
    ("ukv_surface", "era5_surface"),
    ("ukv_profile", "ukv_surface"),
    ("both", "era5_surface"),
    ("both", "ukv_surface"),
]
# The pair the period-by-period tables look at: each source's best set of the same inputs
FINE = "ukv_surface"
COARSE = "era5_surface"
# How far apart the two sets' expected outputs are [% of capacity]: edges and labels
DISAGREEMENT_EDGES = [0, 2, 5, 10, 20, 100]
DISAGREEMENT_LABELS = ["under 2", "2-5", "5-10", "10-20", "20 or more"]
# UKV's 10-100 m shear exponent: edges and labels (1/7 is the textbook neutral value)
SHEAR_EDGES = [-np.inf, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, np.inf]
SHEAR_LABELS = ["under 0.05", "0.05-0.1", "0.1-0.15", "0.15-0.2", "0.2-0.3", "0.3-0.5",
                "0.5 or more"]
# The mean of the two 100 m speeds [m/s]: edges and labels
SPEED_EDGES = [0, 4, 7, 10, 13, 16, np.inf]
SPEED_LABELS = ["under 4", "4-7", "7-10", "10-13", "13-16", "16 or more"]
# How much the 100 m wind changed over the previous `CHANGE_HOURS` (the mean of the two
# sources) [m/s]: edges and labels
CHANGE_HOURS = 3
CHANGE_EDGES = [0, 1, 2, 3, 5, np.inf]
CHANGE_LABELS = ["under 1", "1-2", "2-3", "3-5", "5 or more"]
# A miss: the median more than this far from the metered output [% of capacity]
MISS_PERCENT = 20.0
# A day is listed among the best or worst only with this many scored half hours
MIN_DAY_HALF_HOURS = 2000
# A daily gap this large [% of capacity] counts as a clear win for one source
CLEAR_GAP = 0.5


def prepare(table: pd.DataFrame) -> pd.DataFrame:
    """The half hours of `table` (`ukv_power.load()`) where every set has a value, with a
    `location` column (onshore or offshore), each set's CRPS `crps_<set>` [% of capacity], the
    metered capacity factor `metered_cf`, and the expected output (the mean of the quantiles)
    `expected_<set>` and median `median_<set>` of `FINE` and `COARSE` as capacity factors.
    """
    scores = {model: summary.crps(table, model) for model in SETS}
    has_all = np.logical_and.reduce([np.isfinite(values) for values in scores.values()])
    rows = table[has_all].copy()
    rows["location"] = np.where(rows.offshore.astype(bool), "offshore", "onshore")
    for model, values in scores.items():
        rows[f"crps_{model}"] = (summary.PERCENT * values[has_all]).astype("float32")
    rows["metered_cf"] = (rows.metered_mw / rows.capacity).astype("float32")
    for model in (FINE, COARSE):
        rows[f"expected_{model}"] = summary.point_cf(rows, model).astype("float32")
        rows[f"median_{model}"] = summary.point_cf(rows, model, median=True).astype("float32")
    return rows


def _gap(rows: pd.DataFrame, first: str = FINE, second: str = COARSE) -> np.ndarray:
    """Each half hour's CRPS of `first` minus `second`'s [% of capacity]."""
    first_crps = rows[f"crps_{first}"].to_numpy(dtype=float)
    return first_crps - rows[f"crps_{second}"].to_numpy(dtype=float)


def _locations(rows: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    return [("all", rows), *rows.groupby("location")]


def _pair_name(pair: tuple[str, str]) -> str:
    first, second = pair
    return f"{LABELS[first]} − {LABELS[second]}"


def scores(table: pd.DataFrame) -> pd.DataFrame:
    """Per location and set: half hours, units, CRPS, MAE, RMSE, bias, and the share inside
    and width of the 2.5-97.5 % range (`quantile_summary.scores`).
    """
    return summary.scores(table, SETS, LABELS)


def gaps(table: pd.DataFrame) -> pd.DataFrame:
    """Per location and pair of `PAIRS`: the gap's mean [% of capacity] with a 95 % interval
    from resampling days.
    """
    out = {}
    for location, rows_of in _locations(table):
        days = rows_of.time.dt.floor("D")
        for pair in PAIRS:
            difference = _gap(rows_of, *pair)
            low, high = summary.day_bootstrap(days, difference)
            out[(location, _pair_name(pair))] = {
                "gap": difference.mean(), "low": low, "high": high,
            }
    frame = pd.DataFrame.from_dict(out, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["location", "pair"])
    return frame


def by_month(table: pd.DataFrame) -> pd.DataFrame:
    """Mean CRPS [% of capacity] per test month and set, with the half hours scored."""
    columns = {f"crps_{model}": LABELS[model] for model in SETS}
    out = table.groupby("month")[list(columns)].mean().rename(columns=columns)
    out.insert(0, "half hours", table.groupby("month").size())
    return out


def _compare(rows: pd.DataFrame, key: pd.Series | pd.Categorical, name: str) -> pd.DataFrame:
    """Per value of `key` (and location), in the order of its categories: the half hours,
    their share of the location's, the CRPS of `COARSE` and `FINE` and their gap [% of
    capacity], with a 95 % interval of the gap from resampling days.
    """
    frame = rows[["time", "location", f"crps_{COARSE}", f"crps_{FINE}"]]
    # A Series keeps a categorical key's order, which an array would lose
    frame = frame.assign(**{name: pd.Series(key, index=rows.index)}).dropna(subset=[name])
    out = {}
    for location, rows_of in _locations(frame):
        for value, group in rows_of.groupby(name, observed=True):
            gap = _gap(group)
            low, high = summary.day_bootstrap(group.time.dt.floor("D"), gap)
            out[(location, value)] = {
                "half hours": len(group),
                "share %": summary.PERCENT * len(group) / len(rows_of),
                LABELS[COARSE]: group[f"crps_{COARSE}"].mean(),
                LABELS[FINE]: group[f"crps_{FINE}"].mean(),
                "gap": gap.mean(), "low": low, "high": high,
            }
    result = pd.DataFrame.from_dict(out, orient="index")
    result.index = pd.MultiIndex.from_tuples(result.index, names=["location", name])
    return result


def by_group(table: pd.DataFrame) -> pd.DataFrame:
    """`_compare` per kind of unit: offshore, or onshore by the height of the ERA5 ground
    (`forecast_wind.ground_groups`), where a 31 km grid smooths hills most.
    """
    labels = forecast_wind.GROUND_LABELS
    order = ["offshore", *[f"onshore, {label}" for label in labels]]
    groups = pd.Categorical(table.unit.map(forecast_wind.ground_groups()), categories=order)
    out = _compare(table, groups, "group")
    return out.xs("all", level="location")


def by_unit(table: pd.DataFrame) -> pd.DataFrame:
    """Per unit: its position, whether offshore, its ERA5 ground height, capacity, half hours,
    the CRPS of `COARSE` and `FINE` and their gap [% of capacity].
    """
    columns = {f"crps_{COARSE}": LABELS[COARSE], f"crps_{FINE}": LABELS[FINE]}
    out = table.groupby("unit")[list(columns)].mean().rename(columns=columns)
    out["gap"] = out[LABELS[FINE]] - out[LABELS[COARSE]]
    facts = table.groupby("unit").agg(
        offshore=("offshore", "first"), capacity=("capacity", "first"),
        ground_m=("ground_m", "first"), half_hours=("time", "size"),
    )
    positions = twp_build.load()[["name", "lat", "lon"]]
    return positions.join(facts, how="inner").join(out)


def by_disagreement(table: pd.DataFrame) -> pd.DataFrame:
    """`_compare` per band of how far apart the two sets' expected outputs are
    (`DISAGREEMENT_EDGES`, % of capacity), with the share of half hours in which the UKV
    set's median is closer to the metered output than ERA5's ("UKV closer %"): when the two
    winds disagree, which one the output sides with.
    """
    apart = summary.PERCENT * (table[f"expected_{FINE}"] - table[f"expected_{COARSE}"]).abs()
    band = pd.cut(apart, DISAGREEMENT_EDGES, labels=DISAGREEMENT_LABELS, right=False)
    out = _compare(table, band, "apart %")
    fine_error = (table[f"median_{FINE}"] - table.metered_cf).abs()
    coarse_error = (table[f"median_{COARSE}"] - table.metered_cf).abs()
    closer = pd.DataFrame({
        "band": band, "location": table.location,
        "closer": fine_error < coarse_error, "tie": fine_error == coarse_error,
    })
    shares = {}
    for location, group in _locations(closer):
        decided = group[~group.tie]
        by_band = decided.groupby("band", observed=True).closer.mean()
        for value, share in by_band.items():
            shares[(location, value)] = summary.PERCENT * share
    out["UKV closer %"] = pd.Series(shares)
    return out


def by_shear(table: pd.DataFrame) -> pd.DataFrame:
    """`_compare` per band of UKV's 10-100 m shear exponent (`SHEAR_EDGES`): a stable layer at
    night shears the wind most, which a 31 km grid may not resolve. Also the mean of ERA5's
    exponent in each band.
    """
    band = pd.cut(table.ukv_shear, SHEAR_EDGES, labels=SHEAR_LABELS)
    out = _compare(table, band, "UKV shear")
    frame = pd.DataFrame({"band": band, "location": table.location, "shear": table.shear})
    means = {}
    for location, group in _locations(frame):
        for value, mean in group.groupby("band", observed=True).shear.mean().items():
            means[(location, value)] = mean
    out.insert(2, "ERA5 shear", pd.Series(means))
    return out


def by_hour(table: pd.DataFrame) -> pd.DataFrame:
    """The gap [% of capacity] by hour of the day (UTC), a column per location."""
    frame = pd.DataFrame({
        "gap": _gap(table), "hour": table.time.dt.hour.to_numpy(),
        "location": table.location.to_numpy(),
    })
    return frame.pivot_table(index="hour", columns="location", values="gap", aggfunc="mean")


def by_speed(table: pd.DataFrame) -> pd.DataFrame:
    """`_compare` per band of the mean of the two 100 m speeds (`SPEED_EDGES`, m/s): below
    cut-in, the steep part of the curves, and near or above rated.
    """
    speed = (table.speed_100m + table.ukv_speed_100m) / 2
    band = pd.cut(speed, SPEED_EDGES, labels=SPEED_LABELS, right=False)
    return _compare(table, band, "100 m speed")


def _change(rows: pd.DataFrame, column: str) -> pd.Series:
    """How much `column` changed at each unit over the previous `CHANGE_HOURS` [m/s]; NaN
    where that half hour is not in `rows`.
    """
    earlier = rows[["unit", "time", column]].copy()
    earlier["time"] = earlier.time + pd.Timedelta(hours=CHANGE_HOURS)
    joined = rows[["unit", "time", column]].merge(
        earlier, on=["unit", "time"], how="left", suffixes=("", "_before"),
    )
    change = (joined[column] - joined[f"{column}_before"]).abs()
    return pd.Series(change.to_numpy(), index=rows.index)


def by_change(table: pd.DataFrame) -> pd.DataFrame:
    """`_compare` per band of how much the 100 m wind changed over the previous
    `CHANGE_HOURS` hours (the mean of the two sources', `CHANGE_EDGES`, m/s): fronts and other
    fast changes, whose timing a finer grid does not fix.
    """
    change = (_change(table, "speed_100m") + _change(table, "ukv_speed_100m")) / 2
    band = pd.cut(change, CHANGE_EDGES, labels=CHANGE_LABELS, right=False)
    return _compare(table, band, f"{CHANGE_HOURS} h change")


def shared_errors(table: pd.DataFrame) -> pd.DataFrame:
    """Per location: how much of the error the two winds share. The CRPS of `COARSE`, `FINE`
    and the set on both, and of the better of the two in each half hour (what knowing which
    wind to trust would give); the correlation of the two sets' errors (expected output
    minus metered); and the share of half hours in which both medians, one or neither miss
    the metered output by more than `MISS_PERCENT`, with the share of `COARSE`'s CRPS in the
    half hours both miss.
    """
    out = {}
    limit = MISS_PERCENT / summary.PERCENT
    for location, rows_of in _locations(table):
        observed = rows_of.metered_cf.to_numpy(dtype=float)
        coarse = rows_of[f"crps_{COARSE}"].to_numpy(dtype=float)
        fine = rows_of[f"crps_{FINE}"].to_numpy(dtype=float)
        coarse_error = rows_of[f"expected_{COARSE}"].to_numpy(dtype=float) - observed
        fine_error = rows_of[f"expected_{FINE}"].to_numpy(dtype=float) - observed
        coarse_miss = np.abs(rows_of[f"median_{COARSE}"].to_numpy() - observed) > limit
        fine_miss = np.abs(rows_of[f"median_{FINE}"].to_numpy() - observed) > limit
        both_miss = coarse_miss & fine_miss
        out[location] = {
            LABELS[COARSE]: coarse.mean(),
            LABELS[FINE]: fine.mean(),
            LABELS["both"]: rows_of.crps_both.mean(),
            "better of the two": np.minimum(coarse, fine).mean(),
            "error correlation": np.corrcoef(coarse_error, fine_error)[0, 1],
            "both miss %": summary.PERCENT * both_miss.mean(),
            "only ERA5 misses %": summary.PERCENT * (coarse_miss & ~fine_miss).mean(),
            "only UKV misses %": summary.PERCENT * (fine_miss & ~coarse_miss).mean(),
            "ERA5 CRPS in both-miss half hours %": (
                summary.PERCENT * coarse[both_miss].sum() / coarse.sum()
            ),
        }
    return pd.DataFrame.from_dict(out, orient="index").rename_axis("location")


def daily(table: pd.DataFrame) -> pd.DataFrame:
    """Per day: the scored half hours, the CRPS of `COARSE` and `FINE` and their gap
    [% of capacity], the metered capacity factor [%], the mean ERA5 and UKV 100 m speeds
    [m/s], their mean absolute difference [m/s] and the mean UKV shear exponent, over every
    unit scored that day.
    """
    frame = pd.DataFrame({
        "day": table.time.dt.floor("D").to_numpy(),
        LABELS[COARSE]: table[f"crps_{COARSE}"].to_numpy(),
        LABELS[FINE]: table[f"crps_{FINE}"].to_numpy(),
        "metered %": summary.PERCENT * table.metered_cf.to_numpy(),
        "ERA5 100 m": table.speed_100m.to_numpy(),
        "UKV 100 m": table.ukv_speed_100m.to_numpy(),
        "100 m apart": np.abs(table.ukv_speed_100m - table.speed_100m).to_numpy(),
        "UKV shear": table.ukv_shear.to_numpy(),
    })
    out = frame.groupby("day").mean()
    out.insert(0, "half hours", frame.groupby("day").size())
    out.insert(3, "gap", out[LABELS[FINE]] - out[LABELS[COARSE]])
    return out


def extreme_days(days: pd.DataFrame, count: int = 5) -> pd.DataFrame:
    """The `count` days of `daily` on which UKV gains most and loses most, of those with at
    least `MIN_DAY_HALF_HOURS` scored half hours.
    """
    full = days[days["half hours"] >= MIN_DAY_HALF_HOURS].sort_values("gap")
    best = full.head(count).assign(kind="UKV better")
    worst = full.tail(count).iloc[::-1].assign(kind="ERA5 better")
    return pd.concat([best, worst]).set_index("kind", append=True).swaplevel()


def day_spread(days: pd.DataFrame) -> pd.Series:
    """How the daily gap (`daily`) is spread: the days, the share on which UKV is better, the
    mean and standard deviation of the daily gap, the share of days on which either source is
    better by more than `CLEAR_GAP`, and the correlation of each day's gap with the next
    day's: near 0 if good days for UKV come one at a time, near 1 if they come in spells.
    """
    return pd.Series({
        "days": len(days),
        "UKV better, % of days": summary.PERCENT * (days.gap < 0).mean(),
        "mean gap": days.gap.mean(),
        "standard deviation": days.gap.std(),
        f"UKV better by over {CLEAR_GAP}, % of days": (
            summary.PERCENT * (days.gap < -CLEAR_GAP).mean()
        ),
        f"ERA5 better by over {CLEAR_GAP}, % of days": (
            summary.PERCENT * (days.gap > CLEAR_GAP).mean()
        ),
        "day-to-day correlation": days.gap.autocorr(lag=1),
    })


def fleet_day(table: pd.DataFrame, day: str) -> pd.DataFrame:
    """One day's fleet, per half hour, over the units scored in it: the metered output and
    the median and 2.5-97.5 % range of `COARSE` and `FINE`, summed over the units, as a share of
    their capacity [%], and the mean 100 m speed of each source [m/s]. The sums of quantiles
    are not quantiles of the sum: the range shows the spread, not a calibrated interval.
    """
    rows = table[table.time.dt.floor("D") == pd.Timestamp(day)]
    middle = quantile_models.QUANTILE_COUNT // 2
    picks = {"median": [middle - 1, middle], "low": [0], "high": [-1]}
    frame = {"metered": rows.metered_mw}
    for model in (COARSE, FINE):
        columns = [f"{model}_{column}" for column in quantile_models.QUANTILE_COLUMNS]
        values = rows[columns].to_numpy(dtype=float)
        for name, positions in picks.items():
            frame[f"{model} {name}"] = values[:, positions].mean(axis=1)
    frame = pd.DataFrame(frame, index=rows.index)
    frame["capacity"] = rows.capacity
    sums = frame.groupby(rows.time).sum()
    out = summary.PERCENT * sums.drop(columns="capacity").div(sums.capacity, axis=0)
    speeds = rows.groupby("time")[["speed_100m", "ukv_speed_100m"]].mean()
    return out.join(speeds.rename(columns={"speed_100m": "ERA5 100 m",
                                           "ukv_speed_100m": "UKV 100 m"}))


def importances(folds: pd.DataFrame) -> pd.DataFrame:
    """The mean importance of each input [%] per set over its folds, NaN where a set lacks the
    input; the inputs in the order the sets first use them.
    """
    columns = [column for column in folds.columns if column.startswith("importance_")]
    means = folds.groupby("model")[columns].mean().T
    means.index = means.index.str.removeprefix("importance_")
    return means[SETS].rename(columns=LABELS).rename_axis("input")


def leaf_sizes(folds: pd.DataFrame) -> pd.DataFrame:
    """How often each leaf size was chosen, per set (folds of ten test months)."""
    counts = folds.groupby(["model", "setting"]).size().unstack(fill_value=0)
    counts.columns = [f"leaf {int(size)}" for size in counts.columns]
    return counts.loc[SETS].rename(index=LABELS).rename_axis("set")


def speeds_by_month(table: pd.DataFrame) -> pd.DataFrame:
    """Per test month: the mean ERA5 and UKV 10 and 100 m speeds [m/s] over the scored half
    hours and UKV's over ERA5's: a step from one month to the next would be a change to the
    operational UKV rather than the weather.
    """
    columns = ["speed_10m", "ukv_speed_10m", "speed_100m", "ukv_speed_100m"]
    out = table.groupby("month")[columns].mean()
    out.columns = ["ERA5 10 m", "UKV 10 m", "ERA5 100 m", "UKV 100 m"]
    out["UKV / ERA5 10 m"] = out["UKV 10 m"] / out["ERA5 10 m"]
    out["UKV / ERA5 100 m"] = out["UKV 100 m"] / out["ERA5 100 m"]
    return out


def speeds(table: pd.DataFrame) -> pd.DataFrame:
    """Per location: the mean ERA5 and UKV 10 and 100 m speeds [m/s] over the scored half
    hours, and the correlation of each height's two speeds.
    """
    out = {}
    for location, rows_of in _locations(table):
        out[location] = {
            "ERA5 10 m": rows_of.speed_10m.mean(),
            "UKV 10 m": rows_of.ukv_speed_10m.mean(),
            "10 m correlation": rows_of.speed_10m.corr(rows_of.ukv_speed_10m),
            "ERA5 100 m": rows_of.speed_100m.mean(),
            "UKV 100 m": rows_of.ukv_speed_100m.mean(),
            "100 m correlation": rows_of.speed_100m.corr(rows_of.ukv_speed_100m),
            "ERA5 hub": rows_of.hub_speed.mean(),
            "UKV hub": rows_of.ukv_hub_speed.mean(),
        }
    return pd.DataFrame.from_dict(out, orient="index").rename_axis("location")
