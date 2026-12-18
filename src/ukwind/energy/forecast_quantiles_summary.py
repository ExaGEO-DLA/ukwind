"""Tables for `power_forecast_quantiles.ipynb`: the AIFS ENS members through the forest
(`ukwind.energy.forecast_quantiles`) against the same members through the ERA5-fitted curves
(`ukwind.energy.forecast`), on the same cases.

Every forecast goes into the layout of `ukwind.validation.ensemble` (`station_id` the unit or
the part of the fleet, `obs_speed_m_s` the metered output [MW]), so its scores, the paired
bootstrap over start dates (90 % intervals) and the PIT apply unchanged. Percentages are of
the metered output, as in `power_forecast.ipynb`. A system is a forecast system and a model:
`aifs-ens forest`, `aifs-ens curve`, ..., and ERA5 (`era5 forest`, `era5 curve`), the weather
that happened.

- **CRPS of the forest.** Each member gives a distribution, its 20 quantiles equally likely,
  and the forecast is their mixture. Its fair CRPS treats the members as a sample of an
  infinite ensemble, as `ensemble.fair_crps` does (`mixture_crps`): E|X - y| over every
  member's quantiles, minus half of E|X - X'| over the pairs of quantiles of different members,
  since two draws of an infinite ensemble almost never come from the same member. With one
  member (ERA5) it is the CRPS of its 20 quantiles, and a curve ensemble is the case of one
  value per member.
- **Spread.** The forest's spread is left out of `spread / RMSE` (NaN): the ensemble formula
  is for members that are values, not distributions. Its PIT counts the observation's rank
  among the members' 200 quantiles.
- **Fleet.** A forecast of a sum over units needs to know how the units' departures from
  their forecast distributions go together, which the forest doesn't say. The weather stays
  coherent within a member, and the departures are coupled three ways (`FLEET_COUPLINGS`):
  - `together` sums each member's quantiles level by level: the departures move as one, the
    widest distribution of the sum.
  - `independent` takes them as independent given the member's weather: a normal with the
    summed means and variances of the units' 20 quantiles, the narrowest unless they go
    against each other.
  - `correlated` is the same normal with the correlations between the units' departures that
    the ERA5 forest showed out of sample (`departure_correlations`): the estimate between the
    two bounds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from ukwind.energy import forecast_quantiles, forecast_summary
from ukwind.energy import quantile_models as models
from ukwind.validation import ensemble


SYSTEMS = forecast_quantiles.SYSTEMS
REFERENCE = forecast_quantiles.REFERENCE
METHOD = forecast_quantiles.METHOD
MODELS = {"forest": "forest", "curve": "fitted curve"}
FLEET_COUPLINGS = {
    "together": "units together",
    "correlated": "units correlated",
    "independent": "units independent",
}
# The ERA5 forest's departures that set the correlations: its set, and months before the
# forecasts' (out of sample in `input_sets`, which predicts from March)
CORRELATION_SET = forecast_quantiles.INPUT_SET
CORRELATION_MONTHS = [3, 4, 5, 6]
KINDS = ("offshore", "onshore")
HOURS_PER_DAY = 24
# Each member's 20 quantiles count as values in the PIT
QUANTILE_COUNT = models.QUANTILE_COUNT
SMALLEST_SD = 1e-9


def _system_label(system: str) -> str:
    return forecast_summary.LABELS[system]


LABELS = {
    f"{system} {model}": f"{_system_label(system)}, {label}"
    for system in [*SYSTEMS, REFERENCE] for model, label in MODELS.items()
}
LABELS.update({
    f"{system} forest {coupling}": f"{_system_label(system)}, forest, {label}"
    for system in [*SYSTEMS, REFERENCE] for coupling, label in FLEET_COUPLINGS.items()
})


def _pair_sums(values: np.ndarray) -> np.ndarray:
    """The sum of |x_i - x_j| over ordered pairs along the last axis: 2 sum_i (2i - n - 1) x_(i)
    of the sorted values.
    """
    count = values.shape[-1]
    ordered = np.sort(values, axis=-1)
    weights = 2 * np.arange(1, count + 1) - count - 1
    return 2 * (ordered * weights).sum(axis=-1)


def mixture_crps(quantiles: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Fair CRPS of each case's mixture of members, `quantiles` (cases, members, levels) with
    equally likely levels, against `observed` (cases,).
    """
    cases, members, levels = quantiles.shape
    skill = np.abs(quantiles - observed[:, None, None]).mean(axis=(1, 2))
    within = _pair_sums(quantiles)
    if members == 1:
        return skill - within[:, 0] / (2 * levels**2)
    pooled = _pair_sums(quantiles.reshape(cases, members * levels))
    between = pooled - within.sum(axis=1)
    return skill - between / (2 * members * (members - 1) * levels**2)


def _expected_abs(mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """E|X| for X normal with `mean` and `sd`."""
    sd = np.maximum(sd, SMALLEST_SD)
    z = mean / sd
    return sd * np.sqrt(2 / np.pi) * np.exp(-z**2 / 2) + mean * (2 * ndtr(z) - 1)


def normal_mixture_crps(
    means: np.ndarray, variances: np.ndarray, observed: np.ndarray,
) -> np.ndarray:
    """Fair CRPS of each case's mixture of normal members, (cases, members) means and
    variances, against `observed` (cases,).
    """
    members = means.shape[1]
    skill = _expected_abs(means - observed[:, None], np.sqrt(variances)).mean(axis=1)
    if members == 1:
        # X - X' is normal with twice the variance, and E|X - X'| = 2 sd / sqrt(pi)
        return skill - np.sqrt(variances[:, 0] / np.pi)
    differences = means[:, :, None] - means[:, None, :]
    scales = np.sqrt(variances[:, :, None] + variances[:, None, :])
    pairs = _expected_abs(differences, scales)
    different = ~np.eye(members, dtype=bool)
    between = pairs[:, different].sum(axis=1)
    return skill - between / (2 * members * (members - 1))


def departure_correlations(table: pd.DataFrame, seed: int = 0) -> pd.Series:
    """The mean correlation between two units' departures from the ERA5 forest's distributions
    at the same half hour, for two offshore units, two onshore units and one of each.

    `table` is `input_sets.load()` (at least its `unit`, `time`, `month`, `offshore`,
    `metered_mw` and `CORRELATION_SET` quantiles), out of sample in `CORRELATION_MONTHS`. A
    departure is the normal score of the randomised PIT among the 20 quantiles, and the mean
    correlation over pairs comes from the sums at each half hour: E[S^2] = sum of the squares
    plus the pairs.
    """
    columns = [f"{CORRELATION_SET}_{name}" for name in models.QUANTILE_COLUMNS]
    rows = table[table.month.isin(CORRELATION_MONTHS)].dropna(subset=columns)
    values = rows[columns].to_numpy(dtype=float)
    observed = rows.metered_mw.to_numpy(dtype=float)[:, None]
    below = (values < observed).sum(axis=1)
    ties = (values == observed).sum(axis=1)
    rng = np.random.default_rng(seed)
    pit = (below + rng.random(len(rows)) * (ties + 1)) / (values.shape[1] + 1)
    score = ndtri(pit)
    score = (score - score.mean()) / score.std()
    kind = np.where(rows.offshore.astype(bool), "offshore", "onshore")
    frame = pd.DataFrame({"time": rows.time.to_numpy(), "kind": kind, "score": score})
    by_time = frame.groupby(["time", "kind"]).score
    sums = by_time.sum().unstack(fill_value=0.0)
    squares = (frame.score**2).groupby([frame.time, frame.kind]).sum().unstack(fill_value=0.0)
    counts = by_time.size().unstack(fill_value=0)
    out = {}
    for kind_ in KINDS:
        pairs = counts[kind_] * (counts[kind_] - 1)
        out[f"{kind_} pairs"] = (sums[kind_]**2 - squares[kind_]).sum() / pairs.sum()
    cross = counts[KINDS[0]] * counts[KINDS[1]]
    out["offshore and onshore pairs"] = (sums[KINDS[0]] * sums[KINDS[1]]).sum() / cross.sum()
    return pd.Series(out, name="mean correlation")


def curve_units(forecasts: pd.DataFrame) -> pd.DataFrame:
    """The scored cases of the AIFS systems at each unit, with their members through the fitted
    curves and ERA5's (`forecast_summary.unit_members`, `METHOD` rows), only the cases every
    system has.
    """
    return forecast_summary.unit_members(forecasts, METHOD, curve="fitted", systems=SYSTEMS)


def forest_arrays(units: pd.DataFrame, quantiles: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per system and ERA5, the forest's quantiles [MW] as (cases, members, levels) in the order
    of ERA5's rows of `units` (`curve_units`); NaN where a case has none.
    """
    keys = units[units.system == REFERENCE][["init_time", "lead_h", "station_id"]]
    init_times = keys.init_time.astype("datetime64[ns]")
    count = len(keys)
    out = {}
    for system in SYSTEMS:
        rows = quantiles[quantiles.system == system]
        members = np.sort(rows.member.unique())
        index = pd.MultiIndex.from_arrays([
            np.repeat(init_times.to_numpy(), len(members)),
            np.repeat(keys.lead_h.to_numpy(dtype=int), len(members)),
            np.repeat(keys.station_id.to_numpy(), len(members)),
            np.tile(members, count),
        ])
        indexed = rows.set_index([
            rows.init_time.astype("datetime64[ns]"), rows.lead_h.astype(int),
            rows.unit.astype(str), rows.member,
        ])[models.QUANTILE_COLUMNS]
        values = indexed.reindex(index).to_numpy(dtype=float)
        out[system] = values.reshape(count, len(members), QUANTILE_COUNT)
    era5 = quantiles[quantiles.system == REFERENCE]
    indexed = era5.set_index([era5.unit.astype(str), era5.time.astype("datetime64[ns]")])[
        models.QUANTILE_COLUMNS]
    valid = init_times + pd.to_timedelta(keys.lead_h, unit="h")
    index = pd.MultiIndex.from_arrays([keys.station_id.to_numpy(), valid.to_numpy()])
    values = indexed.reindex(index).to_numpy(dtype=float)
    out[REFERENCE] = values.reshape(count, 1, QUANTILE_COUNT)
    return out


def _mixture_cases(keys: pd.DataFrame, quantiles: np.ndarray, system: str) -> pd.DataFrame:
    """Case scores of the forest in the layout of `ensemble.add_case_scores`."""
    observed = keys.obs_speed_m_s.to_numpy(dtype=float)
    flat = quantiles.reshape(len(keys), -1)
    out = keys[["init_time", "lead_h", "station_id", "obs_speed_m_s"]].copy()
    out.insert(0, "system", system)
    out["mean"] = flat.mean(axis=1)
    out["error"] = out["mean"] - observed
    out["crps"] = mixture_crps(quantiles, observed)
    out["variance"] = np.nan
    out["below"] = (flat < observed[:, None]).sum(axis=1)
    out["ties"] = (flat == observed[:, None]).sum(axis=1)
    out["n_members"] = flat.shape[1]
    return out


def _with_groups(cases: pd.DataFrame) -> pd.DataFrame:
    """`cases` with the forecast `day` (1 for +6 to +24 h, ...) and, at each unit, its `part`."""
    out = cases.assign(day=np.ceil(cases.lead_h.to_numpy() / HOURS_PER_DAY).astype(int))
    part = cases.station_id.map(forecast_summary.unit_groups().part)
    return out.assign(part=part.fillna(cases.station_id).to_numpy())


def unit_cases(forecasts: pd.DataFrame, quantiles: pd.DataFrame) -> pd.DataFrame:
    """Case scores at each unit of every system through the forest and the fitted curves, on
    the cases all of them have.
    """
    units = curve_units(forecasts)
    curves = ensemble.add_case_scores(units)
    curves["system"] = curves.system + " curve"
    keys = units[units.system == REFERENCE].reset_index(drop=True)
    arrays = forest_arrays(units, quantiles)
    forests = pd.concat(
        [_mixture_cases(keys, values, f"{system} forest") for system, values in arrays.items()],
        ignore_index=True,
    )
    forests = forests[np.isfinite(forests.crps)]
    cases = pd.concat([curves, forests], ignore_index=True)
    return _with_groups(ensemble.common(cases))


def _normal_cases(sums: pd.DataFrame, means: np.ndarray, variances: np.ndarray,
                  system: str) -> pd.DataFrame:
    """Case scores of a mixture of normal members, (cases, members) `means` and `variances`, in
    the layout of `ensemble.add_case_scores`, without a PIT.
    """
    observed = sums.obs_speed_m_s.to_numpy(dtype=float)
    out = sums[["init_time", "lead_h", "station_id", "obs_speed_m_s"]].copy()
    out.insert(0, "system", system)
    out["mean"] = means.mean(axis=1)
    out["error"] = out["mean"] - observed
    out["crps"] = normal_mixture_crps(means, variances, observed)
    out[["variance", "below", "ties"]] = np.nan
    out["n_members"] = means.shape[1]
    return out


def fleet_cases(
    forecasts: pd.DataFrame,
    quantiles: pd.DataFrame,
    correlations: pd.Series,
    part: str = "fleet",
) -> pd.DataFrame:
    """Case scores of the sum over the units of `part` (fleet, offshore or onshore): the
    curves' members summed unit by unit, and the forest with each of `FLEET_COUPLINGS`, the
    `correlated` one with `correlations` (`departure_correlations`).
    """
    units = curve_units(forecasts)
    key = ["init_time", "lead_h", "station_id"]
    keys = units[units.system == REFERENCE].reset_index(drop=True)
    arrays = forest_arrays(units, quantiles)
    complete = np.ones(len(keys), dtype=bool)
    for values in arrays.values():
        complete &= np.isfinite(values).all(axis=(1, 2))
    groups = forecast_summary.unit_groups()
    kind = keys.station_id.map(groups.part).to_numpy()
    if part != "fleet":
        complete &= kind == part
    shared = pd.MultiIndex.from_frame(keys.loc[complete, key])
    in_shared = pd.MultiIndex.from_frame(units[key]).isin(shared)
    curves = ensemble.add_case_scores(forecast_summary.summed(units[in_shared], groups["fleet"]))
    curves["system"] = curves.system + " curve"

    keys, kind = keys[complete].reset_index(drop=True), kind[complete]
    case_of = keys.groupby(["init_time", "lead_h"]).ngroup().to_numpy()
    sums = keys.groupby(["init_time", "lead_h"], as_index=False).obs_speed_m_s.sum()
    sums["station_id"] = "fleet"
    frames = [curves]
    for system, values in arrays.items():
        values = values[complete]
        members = values.shape[1]
        together = _group_sum(values.reshape(len(keys), -1), case_of)
        together = together.reshape(len(sums), members, QUANTILE_COUNT)
        frames.append(_mixture_cases(sums, together, f"{system} forest together"))
        means = _group_sum(values.mean(axis=2), case_of)
        unit_variances = values.var(axis=2)
        independent = _group_sum(unit_variances, case_of)
        frames.append(_normal_cases(sums, means, independent, f"{system} forest independent"))
        # Per kind of unit, the sums of the sd and of the variances; the pairs within a kind
        # add (sum of sd)^2 - sum of variances, a pair across kinds twice the product of sums
        sd_sums, variance_sums = {}, {}
        for kind_ in KINDS:
            of_kind = (kind == kind_)[:, None]
            sd_sums[kind_] = _group_sum(np.sqrt(unit_variances) * of_kind, case_of)
            variance_sums[kind_] = _group_sum(unit_variances * of_kind, case_of)
        correlated = independent.copy()
        for kind_ in KINDS:
            within = sd_sums[kind_]**2 - variance_sums[kind_]
            correlated += correlations[f"{kind_} pairs"] * within
        across = 2 * sd_sums[KINDS[0]] * sd_sums[KINDS[1]]
        correlated += correlations["offshore and onshore pairs"] * across
        frames.append(_normal_cases(sums, means, correlated, f"{system} forest correlated"))
    cases = pd.concat(frames, ignore_index=True)
    return _with_groups(ensemble.common(cases))


def _group_sum(values: np.ndarray, group: np.ndarray) -> np.ndarray:
    """(groups, ...) sums of the (rows, ...) `values` over the rows of each group."""
    out = np.zeros((group.max() + 1, *values.shape[1:]))
    np.add.at(out, group, values)
    return out


def scores(cases: pd.DataFrame, by: list[str] | None = None, n: int = 1000) -> pd.DataFrame:
    """CRPS % with its 90 % interval from resampling start dates, MAE % and bias % of the mean,
    per system (and `by`), labelled.
    """
    boot = ensemble.bootstrap(cases, "CRPS %", by=by, n=n)
    extra = ensemble.scores(cases, by)[["MAE %", "bias %", "cases"]]
    return boot.join(extra).rename(index=LABELS)


def forest_gains(cases: pd.DataFrame, by: list[str] | None = None,
                 n: int = 1000) -> pd.DataFrame:
    """Per forecast system and ERA5 (and one column `by`): the CRPS % through the curves and
    through the forest, and the forest's minus the curves' with its paired 90 % interval
    (negative: the forest is better). At the fleet, a row per coupling of the forest.
    """
    keys = by or ["all"]
    cases = cases.assign(all="all") if by is None else cases
    frames = {}
    for system in [*SYSTEMS, REFERENCE]:
        curve = f"{system} curve"
        forests = sorted(
            name for name in cases.system.unique() if name.startswith(f"{system} forest")
        )
        for forest in forests:
            pair = cases[cases.system.isin([curve, forest])]
            boot = ensemble.bootstrap(pair, "CRPS %", by=keys, n=n, reference=curve)
            gain = boot.xs(forest, level="system")
            frames[LABELS[forest]] = pd.DataFrame({
                "curve": boot.xs(curve, level="system")["CRPS %"],
                "forest": gain["CRPS %"],
                "forest minus curve": gain[f"minus {curve}"],
                "low": gain["diff low"],
                "high": gain["diff high"],
            })
    out = pd.concat(frames, names=["forecast"])
    return out.droplevel("all") if by is None else out


def pit_histograms(cases: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """The share of cases in each PIT bin, a column per system with a PIT (labelled)."""
    columns = {
        LABELS[system]: ensemble.pit_histogram(group, n_bins)
        for system, group in cases.groupby("system", sort=False)
        if group.below.notna().all()
    }
    return pd.DataFrame(columns)


def pit_table(cases: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Per system with a PIT: the share in the outer two of ten bins (0.2 if calibrated), the
    mean PIT (0.5) and the reliability index (0), labelled.
    """
    with_pit = cases[cases.below.notna()]
    out = ensemble.pit_summary(with_pit, by)
    return out.drop(columns="outside members").rename(index=LABELS)
