"""Tables for power_vs_elexon.ipynb and the report of `python -m ukwind.energy.build`.

`baseline` is `ukwind.energy.build.load()`, `turbines` the per-unit table
`ukwind.data.twp.build.load()`. A capacity factor (CF) is output over the unit's capacity;
bias is model − Elexon, as model − MIDAS elsewhere in this repo. Scores pool the scored half
hours (`scored`) of the units they cover.

The units fall into sets by their thewindpower.net (TWP) curve (`unit_status`). Each set is
scored on the models it has (`SET_MODELS`): the TWP curves where there is one, the fitted
curve (`ukwind.energy.fitted`) everywhere. Within a set, every model is scored on the same half
hours: those where all of them have a value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ukwind.data.twp import summary as twp_summary


MW_PER_GW = 1e3
HALF_HOURS_PER_HOUR = 2
MODELS = {
    "model_mw": "ERA5, TWP curve",
    "model_density_mw": "ERA5, TWP curve, air density",
    "fitted_mw": "ERA5, fitted curve",
}
TWP_CURVE = "TWP curve"
WRONG_SIZE = "TWP curve, wrong size"
NO_TWP_CURVE = "no TWP curve"
EVERY_UNIT = "every modelled unit"
# The units modelled (`ukwind.energy.build`): a position, a capacity and a hub height
MODELLED = (TWP_CURVE, WRONG_SIZE, NO_TWP_CURVE)
# The models each set of units is scored on
SET_MODELS = {
    TWP_CURVE: list(MODELS),
    WRONG_SIZE: list(MODELS),
    NO_TWP_CURVE: ["fitted_mw"],
    EVERY_UNIT: ["fitted_mw"],
}
# A unit whose metered output tops its capacity by more than this has the wrong capacity
CAPACITY_EXCEEDED = 1.05
TOP_QUANTILE = 0.99
SPEED_BIN_M_S = 1.0
MAX_SPEED_M_S = 30.0
MIN_BIN_HALF_HOURS = 50


def unit_status(turbines: pd.DataFrame) -> pd.Series:
    """Why each unit is not modelled (`no position or capacity`, `no hub height`, the first
    that applies), else its set by TWP curve: `no TWP curve`, `TWP curve, wrong size` (its
    rating is off the turbine size, `curve_rating_ok`) or `TWP curve`.
    """
    located = turbines.lat.notna() & turbines.lon.notna() & turbines.capacity.gt(0)
    reasons = [
        ~located,
        turbines.hub_height_m.isna(),
        turbines.turbine_id.isna(),
        ~curve_rating_ok(turbines),
    ]
    labels = ["no position or capacity", "no hub height", NO_TWP_CURVE, WRONG_SIZE]
    status = np.select(reasons, labels, default=TWP_CURVE)
    return pd.Series(status, index=turbines.index, name="status")


def coverage(turbines: pd.DataFrame) -> pd.DataFrame:
    """Units and GW of `wind_sites` by `unit_status`, largest first."""
    status = unit_status(turbines)
    table = turbines.groupby(status).agg(
        units=("capacity", "size"),
        gw=("capacity", lambda capacity: capacity.sum() / MW_PER_GW),
    )
    return table.sort_values("gw", ascending=False)


def curve_rating_ok(turbines: pd.DataFrame) -> pd.Series:
    """False where the record's turbine size is off its curve's rating by more than
    `ukwind.data.twp.summary.RATING_TOLERANCE`: the record names the wrong model.
    """
    ratio = turbines.turbine_kw / turbines.curve_rated_kw
    off = (ratio - 1).abs() > twp_summary.RATING_TOLERANCE
    return ~off.fillna(False)


def _with_units(baseline: pd.DataFrame, turbines: pd.DataFrame) -> pd.DataFrame:
    """`baseline` with each unit's capacity, farm, offshore flag and set (`unit_status`)."""
    unit_columns = turbines[["capacity", "farm", "offshore"]].assign(
        unit_set=unit_status(turbines),
        location=np.where(turbines.offshore.fillna(False), "offshore", "onshore"),
    )
    return baseline.join(unit_columns, on="unit")


def drop_reasons(baseline: pd.DataFrame) -> pd.DataFrame:
    """Share of the unit half hours modelled that are scored, or why not (the first reason that
    applies): no metered output, an acceptance or NESO curtailment, or MELS below full
    availability.
    """
    no_metered = baseline.metered_mw.isna() | baseline.hub_speed.isna()
    curtailed = baseline.accepted | baseline.curtailed_mw.fillna(0).gt(0)
    reasons = [baseline.scored, no_metered, curtailed]
    labels = ["scored", "no metered output", "accepted or curtailed"]
    reason = np.select(reasons, labels, default="MELS below full availability")
    counts = pd.Series(reason).value_counts()
    return pd.DataFrame({"half_hours": counts, "share": counts / counts.sum()})


def _scores(model_cf: pd.Series, metered_cf: pd.Series) -> dict[str, float]:
    """Scores over the half hours where the model has a value."""
    has_model = model_cf.notna()
    model_cf = model_cf[has_model]
    metered_cf = metered_cf[has_model]
    error = model_cf - metered_cf
    return {
        "half_hours": len(error),
        "metered_cf": metered_cf.mean(),
        "model_cf": model_cf.mean(),
        "bias": error.mean(),
        "rmse": float(np.sqrt((error**2).mean())),
        "correlation": model_cf.corr(metered_cf),
    }


def scored_rows(baseline: pd.DataFrame, turbines: pd.DataFrame) -> pd.DataFrame:
    """The scored half hours with the unit columns and the CF of Elexon and of each model."""
    scored = _with_units(baseline[baseline.scored], turbines)
    capacity_factors = {
        column.replace("_mw", "_cf"): scored[column] / scored.capacity
        for column in ["metered_mw", *MODELS]
    }
    return scored.assign(**capacity_factors)


def _cf(column: str) -> str:
    return column.replace("_mw", "_cf")


def set_rows(scored: pd.DataFrame, unit_set: str) -> pd.DataFrame:
    """The rows of `scored_rows` in `unit_set` (a `SET_MODELS` key) where every model of the
    set has a value.
    """
    in_set = scored if unit_set == EVERY_UNIT else scored[scored.unit_set == unit_set]
    has_models = in_set[SET_MODELS[unit_set]].notna().all(axis=1)
    return in_set[has_models]


def group_scores(baseline: pd.DataFrame, turbines: pd.DataFrame) -> pd.DataFrame:
    """CF scores per set of units (`SET_MODELS`), location (onshore, offshore, all) and model,
    pooling every scored half hour of the set's units where all its models have a value.
    """
    scored = scored_rows(baseline, turbines)
    rows = {}
    for unit_set, columns in SET_MODELS.items():
        in_set = set_rows(scored, unit_set)
        groups = [("all", in_set), *in_set.groupby("location")]
        for location, rows_of in groups:
            for column in columns:
                model_cf = rows_of[_cf(column)]
                key = (unit_set, location, MODELS[column])
                rows[key] = _scores(model_cf, rows_of.metered_cf) | {
                    "units": rows_of.unit.nunique(),
                }
    table = pd.DataFrame.from_dict(rows, orient="index")
    names = ["unit_set", "location", "model"]
    table.index = pd.MultiIndex.from_tuples(table.index, names=names)
    return table


def fitted_coverage(baseline: pd.DataFrame, turbines: pd.DataFrame) -> pd.DataFrame:
    """Per set of modelled units (`unit_status`): units and GW, the units with a fitted curve
    in every month they are scored, the share of scored half hours with a fitted value, and the
    share of those where the hub wind lies beyond the curve's bins (`fitted_extrapolated`).
    """
    scored = scored_rows(baseline, turbines)
    has_fitted = scored.fitted_mw.notna()
    modelled = pd.Index(baseline.unit.unique().astype(str), name="unit")
    # A unit without scored half hours has no data to fit, so no curve
    always_fitted = has_fitted.groupby(scored.unit, observed=True).all()
    always_fitted = always_fitted.reindex(modelled, fill_value=False)
    by_set = scored.groupby("unit_set")
    capacity = turbines.capacity.reindex(modelled)
    unit_set = unit_status(turbines).reindex(modelled)
    table = pd.DataFrame({
        "units": capacity.groupby(unit_set).size(),
        "gw": capacity.groupby(unit_set).sum() / MW_PER_GW,
        "units_fitted": always_fitted.groupby(unit_set).sum(),
        "fitted_share": by_set.fitted_mw.apply(lambda fitted_mw: fitted_mw.notna().mean()),
        "extrapolated_share": scored[has_fitted].groupby("unit_set").fitted_extrapolated.mean(),
    })
    return table.sort_values("gw", ascending=False)


def fitted_check(units: pd.DataFrame) -> pd.DataFrame:
    """The fitted curve against the TWP curve unit by unit (`unit_scores`), per set of units
    with a TWP curve and location: the median unit RMSE and absolute bias of each, and the
    share of units whose RMSE the fitted curve lowers.
    """
    with_twp = units[units.unit_set.isin([TWP_CURVE, WRONG_SIZE]) & units.rmse.notna()]
    location = np.where(with_twp.offshore.fillna(False), "offshore", "onshore")
    grouped = with_twp.groupby([with_twp.unit_set, pd.Series(location, index=with_twp.index)])
    table = pd.DataFrame({
        "units": grouped.size(),
        "rmse_twp": grouped.rmse.median(),
        "rmse_fitted": grouped.rmse_fitted.median(),
        "abs_bias_twp": grouped.bias.apply(lambda bias: bias.abs().median()),
        "abs_bias_fitted": grouped.bias_fitted.apply(lambda bias: bias.abs().median()),
        "fitted_better": grouped.apply(
            lambda rows_of: (rows_of.rmse_fitted < rows_of.rmse).mean(), include_groups=False,
        ),
    })
    table.index.names = ["unit_set", "location"]
    return table


def unit_scores(baseline: pd.DataFrame, turbines: pd.DataFrame) -> pd.DataFrame:
    """Per modelled unit: its facts, its set (`unit_status`), the share of half hours scored,
    and the CF scores of the TWP curve (NaN without one), with the air-density correction
    (`_density`) and of the fitted curve (`_fitted`); `capacity_exceeded` where metered output
    tops the capacity (a wrong capacity).
    """
    scored = scored_rows(baseline, turbines)
    rows = {}
    for unit, rows_of in scored.groupby("unit", observed=True):
        plain = _scores(rows_of.model_cf, rows_of.metered_cf)
        density = _scores(rows_of.model_density_cf, rows_of.metered_cf)
        on_fitted = _scores(rows_of.fitted_cf, rows_of.metered_cf)
        rows[unit] = plain | {
            # Over every scored half hour, with a TWP curve or not
            "half_hours": len(rows_of),
            "metered_cf": rows_of.metered_cf.mean(),
            "bias_density": density["bias"],
            "rmse_density": density["rmse"],
            "fitted_cf": on_fitted["model_cf"],
            "bias_fitted": on_fitted["bias"],
            "rmse_fitted": on_fitted["rmse"],
            "correlation_fitted": on_fitted["correlation"],
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    share = baseline.groupby("unit", observed=True).scored.mean()
    top = baseline.groupby("unit", observed=True).metered_mw.quantile(TOP_QUANTILE)
    facts = turbines.reindex(share.index)[
        ["farm", "name", "capacity", "offshore", "lat", "lon", "model", "hub_height_m",
         "hub_source"]
    ]
    facts = facts.assign(
        unit_set=unit_status(turbines).reindex(share.index),
        capacity_exceeded=top / facts.capacity > CAPACITY_EXCEEDED,
        scored_share=share,
    )
    return facts.join(table).rename_axis("unit")


def largest_farms(
    units: pd.DataFrame, unit_sets: list[str], count: int, min_scored_share: float = 0.0,
) -> list[str]:
    """The `count` farm codes of most capacity among the units of `unit_scores` in `unit_sets`
    that have a fitted curve and at least `min_scored_share` of their half hours scored.
    """
    chosen = units[
        units.unit_set.isin(unit_sets)
        & units.rmse_fitted.notna()
        & (units.scored_share >= min_scored_share)
    ]
    return chosen.groupby("farm").capacity.sum().nlargest(count).index.tolist()


def fleet_series(
    baseline: pd.DataFrame, turbines: pd.DataFrame, unit_set: str = TWP_CURVE,
) -> pd.DataFrame:
    """CF of Elexon and of each model of `unit_set` (`SET_MODELS`) for the sum over its units
    scored in each half hour (`set_rows`), per location (`onshore`, `offshore`, `all`),
    indexed by (`location`, `time`).
    """
    in_set = set_rows(scored_rows(baseline, turbines), unit_set)
    columns = ["metered_mw", *SET_MODELS[unit_set]]
    groups = [("all", in_set), *in_set.groupby("location")]
    series = {}
    for location, rows_of in groups:
        totals = rows_of.groupby("time")[["capacity", *columns]].sum()
        capacity_factors = {_cf(column): totals[column] / totals.capacity for column in columns}
        series[location] = pd.DataFrame(capacity_factors)
    return pd.concat(series, names=["location", "time"])


def fleet_scores(
    baseline: pd.DataFrame, turbines: pd.DataFrame, unit_set: str = TWP_CURVE,
) -> pd.DataFrame:
    """CF scores of `fleet_series`: what a system operator would see, where the errors of
    single units partly cancel.
    """
    series = fleet_series(baseline, turbines, unit_set)
    rows = {}
    for location, rows_of in series.groupby(level="location"):
        for column in SET_MODELS[unit_set]:
            model_cf = rows_of[_cf(column)]
            rows[(location, MODELS[column])] = _scores(model_cf, rows_of.metered_cf)
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["location", "model"])
    return table


def monthly(
    baseline: pd.DataFrame, turbines: pd.DataFrame, unit_set: str = TWP_CURVE,
) -> pd.DataFrame:
    """Mean CF of Elexon and of each model of `unit_set` per month and location, over the
    scored half hours where all of them have a value (`set_rows`).
    """
    in_set = set_rows(scored_rows(baseline, turbines), unit_set)
    month = in_set.time.dt.month.rename("month")
    columns = ["metered_cf", *(_cf(column) for column in SET_MODELS[unit_set])]
    return in_set.groupby([in_set.location, month])[columns].mean()


def binned_curve(baseline: pd.DataFrame, turbines: pd.DataFrame, farm: str) -> pd.DataFrame:
    """Metered and modelled CF of one farm code by hub wind speed (bins of `SPEED_BIN_M_S`):
    the median and quartiles of Elexon against the mean of the model, over the scored half
    hours; bins with fewer than `MIN_BIN_HALF_HOURS` are left out.
    """
    scored = scored_rows(baseline, turbines)
    rows_of = scored[scored.farm == farm]
    edges = np.arange(0, MAX_SPEED_M_S + SPEED_BIN_M_S, SPEED_BIN_M_S)
    middles = (edges[:-1] + edges[1:]) / 2
    speed_bin = pd.cut(rows_of.hub_speed, edges, labels=middles).astype(float)
    grouped = rows_of.groupby(speed_bin.rename("hub_speed"))
    table = pd.DataFrame({
        "half_hours": grouped.size(),
        "metered_q25": grouped.metered_cf.quantile(0.25),
        "metered_median": grouped.metered_cf.median(),
        "metered_q75": grouped.metered_cf.quantile(0.75),
        "model": grouped.model_cf.mean(),
        "model_density": grouped.model_density_cf.mean(),
        "fitted": grouped.fitted_cf.mean(),
    })
    return table[table.half_hours >= MIN_BIN_HALF_HOURS]


def report(baseline: pd.DataFrame, turbines: pd.DataFrame) -> None:
    """What `python -m ukwind.energy.build` prints."""
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("Units of wind_sites:")
        print(coverage(turbines).round(1).to_string())
        print("\nUnit half hours modelled:")
        print(drop_reasons(baseline).round(3).to_string())
        print("\nFitted curves:")
        print(fitted_coverage(baseline, turbines).round(3).to_string())
        print("\nCapacity factor, every scored unit half hour (bias = model − Elexon):")
        print(group_scores(baseline, turbines).round(3).to_string())
        for unit_set in (TWP_CURVE, EVERY_UNIT):
            print(f"\nCapacity factor of the sum over the scored units ({unit_set}):")
            print(fleet_scores(baseline, turbines, unit_set).round(3).to_string())
        units = unit_scores(baseline, turbines)
        print("\nFitted against TWP curve, unit by unit:")
        print(fitted_check(units).round(3).to_string())
        exceeded = units[units.capacity_exceeded]
        if len(exceeded):
            print(f"\nUnits whose metered output tops their capacity ({len(exceeded)}):")
            print(exceeded[["farm", "name", "capacity"]].to_string())
        worst = units.dropna(subset=["bias"]).reindex(
            units.bias.abs().sort_values(ascending=False).index
        )
        columns = [
            "farm", "capacity", "model", "hub_height_m", "scored_share", "metered_cf",
            "model_cf", "bias", "rmse", "correlation",
        ]
        print("\nLargest unit biases:")
        print(worst[columns].head(15).round(2).to_string())
