"""Tables for the ensemble power forecasts (`ukwind.energy.forecast`).

The forecasts are scored as the capacity factor of the sum over the scored units at each valid
time (the fleet, or its offshore or onshore part), with the members summed unit by unit, so
each member stays one coherent weather scenario. `cases` puts these in the layout of
`ukwind.validation.ensemble`, so its fair CRPS, paired bootstrap over start dates and PIT
apply unchanged: there `obs_speed_m_s` holds the metered capacity factor, the members
`m01`, ... the forecast ones, and `station_id` the part of the fleet.

ERA5 joins as a one-member system, as in the 10 m verification: the baseline's power from the
weather that happened, the floor no forecast of these curves can be expected to beat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ukwind.data.twp import build as twp_build
from ukwind.energy import build, calibration, fitted, forecast
from ukwind.validation import ensemble


# Prefix of the member columns of each curve in `forecast.load()`, and the ERA5 baseline column
CURVES = {"fitted": ("f", "era5_fitted_mw"), "twp": ("p", "era5_twp_mw")}
# The same for the columns `own_curves` adds, for `unit_members`
OWN_CURVE = ("o", "era5_fitted_mw")
REFERENCE = "era5"
# ERA5 keeps the label of the 10 m verification, which `ensemble.bootstrap_table` uses
LABELS = {**forecast.SYSTEMS, REFERENCE: ensemble.SYSTEMS[REFERENCE]}
PARTS = {"fleet": None, "offshore": True, "onshore": False}


def member_columns(table: pd.DataFrame, prefix: str) -> list[str]:
    return [c for c in table.columns if c.startswith(prefix) and c[1:].isdigit()]


def fleet_sums(table: pd.DataFrame, curve: str = "fitted", part: str = "fleet") -> pd.DataFrame:
    """Per system, method, start date and lead time: the sums over the scored units of `part`
    of capacity, metered output, ERA5 and each member [MW]. With the TWP curve, only units that
    have one.
    """
    prefix, era5_column = CURVES[curve]
    members = member_columns(table, prefix)
    rows = table if PARTS[part] is None else table[table.offshore == PARTS[part]]
    rows = rows[rows[members[0]].notna()]
    keys = ["system", "method", "init_time", "lead_h"]
    columns = ["capacity", "metered_mw", era5_column, *members]
    sums = rows.groupby(keys, observed=True)[columns].sum()
    return sums.rename(columns=dict(zip(members, [f"m{c[1:]}" for c in members])))


def cases(
    table: pd.DataFrame,
    method: str = "levels",
    curve: str = "fitted",
    part: str = "fleet",
    systems: list[str] | None = None,
) -> pd.DataFrame:
    """Per-case scores (`ensemble.add_case_scores`) of `fleet_members`."""
    return ensemble.add_case_scores(fleet_members(table, method, curve, part, systems))


def fleet_members(
    table: pd.DataFrame,
    method: str = "levels",
    curve: str = "fitted",
    part: str = "fleet",
    systems: list[str] | None = None,
) -> pd.DataFrame:
    """Fleet capacity factors in the case layout of `ukwind.validation.ensemble` (see the module
    docstring), for `method` and `curve`, with ERA5 as one more system; only the cases every
    system has. `method="best"` takes the power law where a system has it, else the levels.
    One row per system and case, with the metered value and the members.
    """
    sums = fleet_sums(table, curve, part).reset_index()
    if method == "best":
        has_power_law = set(sums.loc[sums.method == "power law", "system"])
        best = np.where(sums.system.isin(has_power_law), "power law", "levels")
        sums = sums[sums.method.astype(str) == best]
    else:
        sums = sums[sums.method == method]
    if systems is not None:
        sums = sums[sums.system.isin(systems)]
    capacity = sums.capacity.to_numpy()
    members = [c for c in sums.columns if c.startswith("m") and c[1:].isdigit()]
    base = pd.DataFrame({
        "init_time": sums.init_time.to_numpy(),
        "lead_h": sums.lead_h.to_numpy(),
        "station_id": part,
        "obs_speed_m_s": sums.metered_mw.to_numpy() / capacity,
    })
    forecasts = base.assign(system=sums.system.astype(str).to_numpy())
    forecasts[members] = sums[members].to_numpy() / capacity[:, None]
    era5_column = CURVES[curve][1]
    era5 = base.assign(system=REFERENCE, m01=sums[era5_column].to_numpy() / capacity)
    era5 = era5.drop_duplicates(["init_time", "lead_h"])
    combined = pd.concat([forecasts, era5], ignore_index=True)
    combined["time"] = combined.init_time + pd.to_timedelta(combined.lead_h, unit="h")
    return ensemble.common(combined)


def configurations(table: pd.DataFrame, part: str = "fleet") -> pd.DataFrame:
    """CRPS %, MAE % and bias % of every system under each hub-height method and curve, on the
    cases all of them share. Rows: system, method; columns: score, curve.
    """
    frames = []
    for curve in CURVES:
        for method in forecast.METHODS:
            scored = cases(table, method, curve, part)
            scored = scored[scored.system != REFERENCE]
            frame = ensemble.scores(scored)[["CRPS %", "MAE %", "bias %"]]
            frames.append(frame.assign(method=method, curve=curve))
    out = pd.concat(frames).reset_index().set_index(["system", "method", "curve"])
    return out.astype(float).unstack("curve").rename(index=LABELS, level="system")


def by_part(table: pd.DataFrame, method: str = "levels", curve: str = "fitted") -> pd.DataFrame:
    """CRPS %, MAE %, bias % and spread / RMSE of every system for the fleet, its offshore and its
    onshore units. Rows: part, system.
    """
    frames = {
        part: score_table(cases(table, method, curve, part))[
            ["CRPS %", "MAE %", "bias %", "spread / RMSE", "mean metered CF"]
        ]
        for part in PARTS
    }
    out = pd.concat(frames, names=["part"]).astype(float)
    return out.rename(index=LABELS, level="system")


def debiased(members: pd.DataFrame) -> pd.DataFrame:
    """`fleet_members` with each system's members scaled, per lead time, by the metered over the
    ensemble-mean capacity factor summed over the other start dates: a multiplicative bias
    correction with the start date held out, so no case is corrected with its own error.
    ERA5 is left as it is.
    """
    member_cols = [c for c in members.columns if c.startswith("m") and c[1:].isdigit()]
    frame = members.assign(mean=members[member_cols].mean(axis=1))
    keys = ["system", "lead_h"]
    per_date = frame.groupby([*keys, "init_time"])[["obs_speed_m_s", "mean"]].transform("sum")
    totals = frame.groupby(keys)[["obs_speed_m_s", "mean"]].transform("sum")
    others = totals - per_date
    factor = (others.obs_speed_m_s / others["mean"]).to_numpy()
    factor = np.where(frame.system.to_numpy() == REFERENCE, 1.0, factor)
    out = members.copy()
    out[member_cols] = members[member_cols].to_numpy() * factor[:, None]
    return out


def debiased_gaps(
    table: pd.DataFrame,
    methods: tuple[str, ...] = ("levels", "10 m"),
    reference: str = "ifs-ens",
    n: int = 1000,
) -> pd.DataFrame:
    """Fleet CRPS % of each system and its paired difference from `reference` (90 % interval),
    as forecast and after `debiased`, for each hub-height method in `methods` and each curve.
    Rows: method, curve, correction, system.
    """
    frames = {}
    for method in methods:
        for curve in CURVES:
            members = fleet_members(table, method, curve)
            corrections = (("as forecast", members), ("bias removed", debiased(members)))
            for correction, frame in corrections:
                boot = ensemble.bootstrap(
                    ensemble.add_case_scores(frame), "CRPS %", n=n, reference=reference,
                )
                frames[(method, curve, correction)] = boot.drop(index=[reference, REFERENCE])
    out = pd.concat(frames, names=["method", "curve", "correction", "system"])
    out = out.rename(columns={
        f"minus {reference}": f"minus {LABELS[reference]}",
        "diff low": "difference low",
        "diff high": "difference high",
    })
    return out.drop(columns=["low", "high"]).rename(index=LABELS, level="system")


# (method, curve, part) of the calibration table: the main setup, then the checks of section 5
CALIBRATION_SETUPS = [
    ("levels", "fitted", "fleet"),
    ("levels", "twp", "fleet"),
    ("10 m", "fitted", "fleet"),
    ("levels", "fitted", "offshore"),
    ("levels", "fitted", "onshore"),
]


def calibrated_gaps(
    table: pd.DataFrame,
    setups: list[tuple[str, str, str]] = CALIBRATION_SETUPS,
    reference: str = "ifs-ens",
    n: int = 1000,
) -> pd.DataFrame:
    """CRPS % of each system as forecast and after `calibration.calibrated`, and the calibrated
    paired difference from `reference` with its 90 % interval, for each (method, curve, part).
    Rows: method, curve, part, system.
    """
    rows = {}
    for method, curve, part in setups:
        members = fleet_members(table, method, curve, part)
        raw = ensemble.scores(ensemble.add_case_scores(members))
        corrected = ensemble.add_case_scores(calibration.calibrated(members)[0])
        boot = ensemble.bootstrap(corrected, "CRPS %", n=n, reference=reference)
        after = ensemble.scores(corrected)
        frame = pd.DataFrame({
            "CRPS % as forecast": raw["CRPS %"],
            "CRPS % calibrated": boot["CRPS %"],
            f"minus {LABELS[reference]}": boot[f"minus {reference}"],
            "difference low": boot["diff low"],
            "difference high": boot["diff high"],
            "spread / RMSE calibrated": after["spread / RMSE"],
        })
        rows[(method, curve, part)] = frame.drop(index=[REFERENCE])
    out = pd.concat(rows, names=["method", "curve", "part", "system"])
    return out.rename(index=LABELS, level="system")


def calibration_parameters(members: pd.DataFrame) -> pd.DataFrame:
    """The calibration's a, b and c per system and forecast day, averaged over the held-out
    blocks. Identity: a = 0, b = 1, c = 1; c above 1 widens the spread.
    """
    params = calibration.calibrated(members)[1]
    means = params.groupby(["system", "day"])[["a", "b", "c"]].mean()
    return means.unstack("system").rename(columns=LABELS, level="system")


def brier(members: pd.DataFrame, threshold: float, below: bool = True) -> pd.DataFrame:
    """Brier score of the event "fleet capacity factor below (or above) `threshold`", per
    system: the share of members with the event as its probability. With it, the observed
    frequency of the event and the Brier skill score against that frequency as a constant
    forecast (positive: better than climatology).
    """
    member_cols = [c for c in members.columns if c.startswith("m") and c[1:].isdigit()]
    observed = members.obs_speed_m_s.to_numpy()
    values = members[member_cols].to_numpy()
    with np.errstate(invalid="ignore"):
        hits = values < threshold if below else values > threshold
    counted = np.isfinite(values)
    probability = (hits & counted).sum(axis=1) / counted.sum(axis=1)
    event = (observed < threshold) if below else (observed > threshold)
    frame = pd.DataFrame({
        "system": members.system.to_numpy(),
        "squared": (probability - event) ** 2,
        "event": event.astype(float),
    })
    per_system = frame.groupby("system").agg(brier=("squared", "mean"), frequency=("event", "mean"))
    climatology = per_system.frequency * (1 - per_system.frequency)
    per_system["skill"] = 1 - per_system.brier / climatology
    return per_system.rename(index=LABELS)


def score_table(scored: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """`ensemble.scores`, with the speed units relabelled for a capacity factor."""
    table = ensemble.scores(scored, by)
    renamed = {c: c.replace("(m/s)", "(CF)") for c in table.columns}
    return table.rename(columns=renamed).drop(columns=["mean obs (CF)"]).assign(
        **{"mean metered CF": table["mean obs (m/s)"]},
    )


# From one unit to the fleet. Unit groupings of the ladder, from the smallest to the whole fleet
LADDER = {
    "unit": "each unit",
    "farm": "each farm",
    "region": "each region, onshore and offshore apart",
    "part": "onshore and offshore",
    "fleet": "fleet",
}
# Group sizes of the random partitions, and how many partitions are drawn per size
RANDOM_SIZES = (1, 2, 4, 8, 16, 32, 64, 128)
RANDOM_DRAWS = 5


def unit_groups() -> pd.DataFrame:
    """The group of each modelled unit at every level of `LADDER`."""
    units = build.modelled_units(twp_build.load())
    part = np.where(units.offshore.eq(True), "offshore", "onshore")
    return pd.DataFrame(
        {
            "unit": units.index.astype(str),
            "farm": units.farm.astype(str),
            "region": units.region.astype(str) + ", " + part,
            "part": part,
            "fleet": "fleet",
        },
        index=units.index.astype(str),
    )


def unit_members(
    table: pd.DataFrame,
    method: str = "levels",
    curve: str = "fitted",
    systems: list[str] | None = None,
) -> pd.DataFrame:
    """Every scored unit and case in the layout of `ukwind.validation.ensemble`, in MW:
    `obs_speed_m_s` the metered output, `m01`, ... the members, `station_id` the unit, with its
    `capacity`, and ERA5 as one more system. Only the cases every system has. `curve="own"`
    reads the columns of `own_curves`.
    """
    prefix, era5_column = OWN_CURVE if curve == "own" else CURVES[curve]
    members = member_columns(table, prefix)
    rows = table[(table.method == method) & table[members[0]].notna()]
    if systems is not None:
        rows = rows[rows.system.isin(systems)]
    renamed = dict(zip(members, [f"m{c[1:]}" for c in members]))
    base = pd.DataFrame({
        "init_time": rows.init_time.to_numpy(),
        "lead_h": rows.lead_h.to_numpy(),
        "station_id": rows.unit.astype(str).to_numpy(),
        "obs_speed_m_s": rows.metered_mw.to_numpy(dtype=float),
        "capacity": rows.capacity.to_numpy(dtype=float),
    })
    forecasts = base.assign(system=rows.system.astype(str).to_numpy())
    forecasts[list(renamed.values())] = rows[members].to_numpy(dtype=float)
    era5 = base.assign(system=REFERENCE, m01=rows[era5_column].to_numpy(dtype=float))
    era5 = era5.drop_duplicates(["init_time", "lead_h", "station_id"])
    return ensemble.common(pd.concat([forecasts, era5], ignore_index=True))


def summed(units: pd.DataFrame, group_of_unit: pd.Series) -> pd.DataFrame:
    """`unit_members` summed over the units of each group at each case, members unit by unit,
    with `station_id` the group. A member column no unit of a system has stays NaN.
    """
    groups = units.station_id.map(group_of_unit)
    members = [c for c in units.columns if c[0] == "m" and c[1:].isdigit()]
    columns = ["obs_speed_m_s", "capacity", *members]
    keys = [units.system, units.init_time, units.lead_h, groups.rename("group")]
    sums = units[columns].groupby(keys, observed=True).sum(min_count=1).reset_index()
    return sums.rename(columns={"group": "station_id"})


def _gap_row(cases: pd.DataFrame, reference: str, n: int) -> pd.DataFrame:
    """CRPS %, its paired difference from `reference` (90 % interval), MAE % and spread / RMSE."""
    boot = ensemble.bootstrap(cases, "CRPS %", n=n, reference=reference)
    scores = ensemble.scores(cases)[["MAE %", "spread / RMSE"]]
    out = boot.drop(columns=["low", "high"]).join(scores)
    return out.rename(columns={
        f"minus {reference}": f"minus {LABELS[reference]}",
        "diff low": "difference low",
        "diff high": "difference high",
    })


def aggregation_ladder(
    units: pd.DataFrame,
    reference: str = "ifs-ens",
    n: int = 1000,
) -> pd.DataFrame:
    """Scores of `units` (`unit_members`) summed to each level of `LADDER`, from each unit
    alone to the fleet; the percentages are of the metered output, so units count by size.
    Rows: level, system.
    """
    groups = unit_groups()
    frames = {}
    for level, label in LADDER.items():
        cases = ensemble.add_case_scores(summed(units, groups[level]))
        count = cases.station_id.nunique()
        frames[f"{label} ({count})"] = _gap_row(cases, reference, n)
    out = pd.concat(frames, names=["level", "system"])
    return out.rename(index=LABELS, level="system")


def random_aggregation(
    units: pd.DataFrame,
    sizes: tuple[int, ...] = RANDOM_SIZES,
    draws: int = RANDOM_DRAWS,
    reference: str = "ifs-ens",
    n: int = 1000,
) -> pd.DataFrame:
    """Scores of `units` summed in random groups of each size in `sizes`: the units are
    shuffled and cut into groups of that size (the last one smaller), `draws` times, and the
    groups of every draw scored together. Groups mix units from anywhere in GB, so the size
    alone sets how much of the local error averages out. Rows: units summed, system.
    """
    names = np.sort(units.station_id.unique())
    rng = np.random.default_rng(0)
    frames = {}
    for size in sizes:
        parts = []
        for draw in range(draws if size > 1 else 1):
            order = rng.permutation(len(names))
            group = pd.Series(
                [f"{draw}-{position // size}" for position in np.argsort(order)], index=names,
            )
            parts.append(summed(units, group))
        cases = ensemble.add_case_scores(pd.concat(parts, ignore_index=True))
        frames[size] = _gap_row(cases, reference, n)
    out = pd.concat(frames, names=["units summed", "system"])
    return out.rename(index=LABELS, level="system")


def unit_error_split(units: pd.DataFrame) -> pd.DataFrame:
    """RMSE of the units' ensemble-mean capacity factor, weighted by capacity, and its two
    parts: `shared`, the error of the summed capacity factor at each case (the fleet's, or its
    onshore or offshore part's), and `local`, each unit's departure from it
    (total² = shared² + local²). A sum over the units keeps only the shared part.
    Rows: part, system.
    """
    groups = unit_groups()
    member_cols = [c for c in units.columns if c[0] == "m" and c[1:].isdigit()]
    capacity = units.capacity
    error = (units[member_cols].mean(axis=1) - units.obs_speed_m_s) / capacity
    frames = {}
    for part, wanted in (("fleet", None), ("offshore", "offshore"), ("onshore", "onshore")):
        keep = np.ones(len(units), bool) if wanted is None else (
            units.station_id.map(groups.part) == wanted
        ).to_numpy()
        frame = pd.DataFrame({
            "system": units.system.to_numpy()[keep],
            "case": units.init_time.astype(str).to_numpy()[keep]
            + units.lead_h.astype(str).to_numpy()[keep],
            "capacity": capacity.to_numpy()[keep],
            "error": error.to_numpy()[keep],
        })
        keys = ["system", "case"]
        weight = frame.capacity / frame.groupby(keys).capacity.transform("sum")
        shared = (weight * frame.error).groupby([frame.system, frame.case]).transform("sum")
        per_case = pd.DataFrame({
            "system": frame.system,
            "case": frame.case,
            "total RMSE": weight * frame.error ** 2,
            "local RMSE": weight * (frame.error - shared) ** 2,
        }).groupby(keys).sum()
        per_case["shared RMSE"] = (
            pd.DataFrame({"system": frame.system, "case": frame.case, "shared": shared})
            .groupby(keys).shared.first() ** 2
        )
        frames[part] = np.sqrt(per_case.groupby("system").mean())[
            ["total RMSE", "shared RMSE", "local RMSE"]
        ]
    out = pd.concat(frames, names=["part", "system"])
    return out.rename(index=LABELS, level="system")


def unit_debiased(units: pd.DataFrame, folds: int = calibration.FOLDS) -> pd.DataFrame:
    """`unit_members` with each system's members scaled, unit by unit, by the metered over the
    ensemble-mean output summed over the start dates of the other blocks (contiguous blocks, as
    in `calibration`), at most the capacity: each system's own mean level at each farm removed,
    with no case corrected with its own weather. ERA5 is left as it is.
    """
    member_cols = [c for c in units.columns if c[0] == "m" and c[1:].isdigit()]
    mean = units[member_cols].mean(axis=1)
    blocks = calibration.date_blocks(units.init_time, folds)
    keys = [units.system, units.station_id]
    factor = np.ones(len(units))
    for block in range(folds):
        train = blocks != block
        metered = units.obs_speed_m_s.where(train).groupby(keys).transform("sum")
        forecast_sum = mean.where(train).groupby(keys).transform("sum")
        test = blocks == block
        factor[test] = (metered / forecast_sum).to_numpy()[test]
    factor = np.where(units.system.to_numpy() == REFERENCE, 1.0, np.nan_to_num(factor, nan=1.0))
    out = units.copy()
    scaled = units[member_cols].to_numpy() * factor[:, None]
    out[member_cols] = np.minimum(scaled, units.capacity.to_numpy()[:, None])
    return out


def unit_debiased_gaps(
    units: pd.DataFrame,
    reference: str = "ifs-ens",
    n: int = 1000,
) -> pd.DataFrame:
    """Scores at each unit and for the fleet, as forecast and after `unit_debiased`.
    Rows: correction, level, system.
    """
    groups = unit_groups()
    frames = {}
    for correction, frame in (("as forecast", units), ("unit bias removed", unit_debiased(units))):
        for level in ("unit", "fleet"):
            cases = ensemble.add_case_scores(summed(frame, groups[level]))
            frames[(correction, LADDER[level])] = _gap_row(cases, reference, n)
    out = pd.concat(frames, names=["correction", "level", "system"])
    return out.rename(index=LABELS, level="system")


# Curves fitted to each system's own forecasts (`own_curves`). A farm gets one with at least
# this many cases out of block; a bin of `bins` enters with this many (a member counts as a
# share of its case)
OWN_MIN_FARM_CASES = 300
OWN_MIN_BIN_CASES = 20
OWN_QUANTILES = np.linspace(0, 1, 201)
OWN_CURVE_LABELS = {
    "fitted": "fitted to ERA5",
    "bins": "own forecasts, mean per speed bin",
    "quantiles": "own forecasts, quantile mapping",
}


def _bin_curve(speeds: np.ndarray, metered_cf: np.ndarray):
    """Speeds and capacity factors of the method of bins of `ukwind.energy.fitted` on
    (cases, members) speeds, or None with too few cases.
    """
    present = np.isfinite(speeds)
    weight = present / np.maximum(present.sum(axis=1, keepdims=True), 1)
    samples = pd.DataFrame({
        "speed_bin": fitted.speed_bin(speeds.ravel()),
        "cases": weight.ravel(),
        "cf_sum": (weight * metered_cf[:, None]).ravel(),
    })
    totals = samples.groupby("speed_bin")[["cf_sum", "cases"]].sum()
    kept = totals[totals.cases >= OWN_MIN_BIN_CASES]
    if totals.cases.sum() < OWN_MIN_FARM_CASES or kept.empty:
        return None
    return kept.index.to_numpy() * fitted.SPEED_BIN_M_S, (kept.cf_sum / kept.cases).to_numpy()


def _quantile_curve(speeds: np.ndarray, metered_cf: np.ndarray):
    """The members' speed and the metered capacity factor at the same quantiles, or None with
    too few cases.
    """
    if len(metered_cf) < OWN_MIN_FARM_CASES:
        return None
    return np.nanquantile(speeds, OWN_QUANTILES), np.quantile(metered_cf, OWN_QUANTILES)


def own_curves(
    table: pd.DataFrame,
    kind: str = "quantiles",
    method: str = "levels",
    folds: int = calibration.FOLDS,
) -> pd.DataFrame:
    """The rows of `method` in `table`, with each member's power on its farm's curve fitted to
    the system's own forecasts (`o01`, ... [MW], at most MELS), out of block: per system and
    farm, on the start dates of the other contiguous blocks (as in `calibration`), so no case
    is modelled with a curve fitted to its own weather. NaN where the farm has fewer than
    `OWN_MIN_FARM_CASES` out of block. Two kinds of curve:

    - `bins`: the method of bins of `ukwind.energy.fitted` with the members' hub speed in place
      of ERA5's, the mean metered capacity factor in each 0.5 m/s bin. That is the expected
      output given a forecast speed, so it takes in the forecast error too: the longer the
      lead, the flatter the curve.
    - `quantiles`: quantile mapping, the speed at each quantile of the members' speeds to the
      metered capacity factor at the same quantile. It gives each system's forecasts the
      metered distribution of output at the farm, whatever its wind climatology there, and
      keeps the curve as steep as the output is.
    """
    fit_curve = {"bins": _bin_curve, "quantiles": _quantile_curve}[kind]
    rows = table[table.method == method].reset_index(drop=True)
    speed_columns = member_columns(rows, "s")
    speeds = rows[speed_columns].to_numpy(dtype=float)
    has_speed = np.isfinite(speeds).any(axis=1)
    metered_cf = (rows.metered_mw / rows.capacity).to_numpy(dtype=float)
    blocks = calibration.date_blocks(rows.init_time, folds)
    keys = pd.DataFrame({
        "system": rows.system.astype(str).to_numpy(),
        "farm": rows.unit.astype(str).map(unit_groups().farm).to_numpy(),
    })
    power = np.full(speeds.shape, np.nan)
    for positions in keys.groupby(["system", "farm"]).indices.values():
        for block in np.unique(blocks[positions]):
            in_block = blocks[positions] == block
            train = positions[~in_block & has_speed[positions]]
            curve = fit_curve(speeds[train], metered_cf[train])
            if curve is None:
                continue
            test = positions[in_block]
            power[test] = np.interp(speeds[test], *curve)

    power *= rows.capacity.to_numpy(dtype=float)[:, None]
    power = np.minimum(power, rows.mels_mw.to_numpy(dtype=float)[:, None])
    out = rows.copy()
    out[[f"o{column[1:]}" for column in speed_columns]] = power
    return out


def own_curve_gaps(
    table: pd.DataFrame,
    reference: str = "ifs-ens",
    n: int = 1000,
    method: str = "levels",
) -> pd.DataFrame:
    """Scores with the curves fitted to ERA5 and with each kind of `own_curves`, on the cases
    all three have: at each unit, and summed over the offshore units, the onshore units and the
    fleet. ERA5 keeps its own curve throughout. Rows: curve, scale, system.
    """
    by_curve = {"fitted": unit_members(table, method, curve="fitted")}
    for kind in ("bins", "quantiles"):
        by_curve[kind] = unit_members(own_curves(table, kind, method), method, curve="own")
    key = ["init_time", "lead_h", "station_id"]
    shared = None
    for units in by_curve.values():
        cases = pd.MultiIndex.from_frame(units[key].drop_duplicates())
        shared = cases if shared is None else shared.intersection(cases)
    groups = unit_groups()
    frames = {}
    for curve, units in by_curve.items():
        units = units[pd.MultiIndex.from_frame(units[key]).isin(shared)]
        part = units.station_id.map(groups.part)
        scales = {
            "each unit": (units, "unit"),
            "offshore": (units[part == "offshore"], "fleet"),
            "onshore": (units[part == "onshore"], "fleet"),
            "fleet": (units, "fleet"),
        }
        for scale, (subset, level) in scales.items():
            cases = ensemble.add_case_scores(summed(subset, groups[level]))
            bias = ensemble.scores(cases)["bias %"]
            frames[(OWN_CURVE_LABELS[curve], scale)] = _gap_row(cases, reference, n).join(bias)
    out = pd.concat(frames, names=["curve", "scale", "system"])
    return out.rename(index=LABELS, level="system")
