"""Tables behind `elexon_eda.ipynb`: what the wind units report, how well, and their curtailment.

`gen` is `read.generation()` and `wide` is `output(gen)`: half hours (rows) by units (columns)
of metered output [MW]. `capacity` is the registered `generationCapacity` of the same units
[MW], and `where` is `ukwind.data.sites.read()`. Functions named `*_facts` return a column of
formatted values to show as a table; the others return frames to plot or analyse further.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ukwind.data.elexon import read
from ukwind.data.neso import read as neso
from ukwind.energy import turbine
from ukwind.hub import profiles


UNIT_TYPES = {
    "T": "T: transmission-connected",
    "E": "E: embedded in a distribution network",
    "S": "S: supplier unit",
}
MATCHES = {
    "name": "site name",
    "spelling": "site name, closest spelling",
    "override": "hand-checked override",
    "none": "not located",
}
# A unit is in operation once its output first exceeds this share of its capacity
IN_OPERATION = 0.5
SPIKE = 1.1          # output above SPIKE x capacity is treated as a metering error
DIP_MW = -20         # and so is output below DIP_MW
HALF_HOURS_PER_DAY = 48
MW_PER_GW = 1e3
GWH_PER_TWH = 1e3
MW_HALF_HOURS_PER_GWH = 2e3   # a half hour at 1 MW is 0.5 MWh


def _facts(rows: dict[str, object]) -> pd.DataFrame:
    return pd.Series(rows, name="value").to_frame()


def _sum_gw(mw: pd.Series) -> float:
    return mw.sum() / MW_PER_GW


def _sum_twh(gwh: pd.Series) -> float:
    return gwh.sum() / GWH_PER_TWH


def _energy_gwh(half_hourly_mw: pd.Series) -> float:
    """Energy of a series of half-hourly mean output [MW], in GWh."""
    return half_hourly_mw.sum() / MW_HALF_HOURS_PER_GWH


def _between(times: pd.DatetimeIndex, first: pd.Series, last: pd.Series) -> np.ndarray:
    """(times, units) array: True where a time is from a unit's `first` to its `last`."""
    column = times.to_numpy()[:, None]
    return (column >= first.to_numpy()[None, :]) & (column <= last.to_numpy()[None, :])


def output(gen: pd.DataFrame) -> pd.DataFrame:
    """Metered output as half hours (rows) by units (columns) [MW]; NaN where a unit does not
    report.
    """
    return gen.pivot(index="time", columns="unit", values="mw")


# The units

def unit_types(units: pd.DataFrame) -> pd.DataFrame:
    """Wind units, farm codes and capacity by connection type, plus the listed units the API has no
    data for.
    """
    connection = units.bmUnitType.map(UNIT_TYPES).rename("type")
    table = units.groupby(connection).agg(
        units=("farm", "size"),
        farm_codes=("farm", "nunique"),
        capacity_gw=("generationCapacity", _sum_gw),
    )
    table.loc["All wind units with an Elexon id"] = [
        len(units), units.farm.nunique(), _sum_gw(units.generationCapacity),
    ]

    listed = pd.read_parquet(read.RAW_DIR / "bm_units.parquet")
    is_wind = listed.fuelType == read.CONFIG["fuel_type"]
    without_id = listed[is_wind & listed.elexonBmUnit.isna()]
    no_data = "Listed without an Elexon id (no data in the API)"
    table.loc[no_data] = [len(without_id), np.nan, np.nan]
    return table.astype({"units": int, "farm_codes": "Int64"})


def farms(units: pd.DataFrame) -> pd.DataFrame:
    """One row per farm code, largest first: name and owner of its first unit, number of units,
    capacity [MW].
    """
    table = units.groupby("farm").agg(
        name=("bmUnitName", "first"),
        owner=("leadPartyName", "first"),
        units=("farm", "size"),
        capacity_mw=("generationCapacity", "sum"),
    )
    return table.sort_values("capacity_mw", ascending=False)


# Where the units are

def site_types(where: pd.DataFrame) -> pd.DataFrame:
    """Located units onshore and offshore: counts, NESO capacity, typical turbine and the source of
    the position.
    """
    located = where[where.match != "none"]
    kind = located.offshore.map({True: "Offshore", False: "Onshore"}).rename("")
    return located.groupby(kind).agg(
        units=("farm", "size"),
        farm_codes=("farm", "nunique"),
        capacity_gw=("capacity", _sum_gw),
        median_turbine_mw=("turbine_mw", "median"),
        position_from=("position", "first"),
    )


def site_matches(where: pd.DataFrame) -> pd.DataFrame:
    """How each farm code was linked to a REPD site: units, farm codes and NESO capacity per kind of
    link.
    """
    link = where.match.map(MATCHES).rename("linked to REPD by")
    table = where.groupby(link).agg(
        units=("farm", "size"),
        farm_codes=("farm", "nunique"),
        capacity_gw=("capacity", _sum_gw),
    )
    order = [label for label in MATCHES.values() if label in table.index]
    return table.loc[order]


def capacity_flags(where: pd.DataFrame, tolerance: float = 4 / 3) -> pd.DataFrame:
    """Farm codes whose REPD capacity is not within `tolerance` of NESO's: the links to check first.
    """
    located = where[where.match != "none"]
    farm = located.groupby("farm").agg(
        name=("name", "first"),
        units=("farm", "size"),
        neso_mw=("capacity", "sum"),
        repd_mw=("repd_mw", "first"),
        capacity_ratio=("capacity_ratio", "first"),
        repd_site=("repd_name", "first"),
        status=("status", "first"),
    )
    too_small = farm.capacity_ratio < 1 / tolerance
    too_large = farm.capacity_ratio > tolerance
    return farm[too_small | too_large].sort_values("capacity_ratio", ascending=False)


# Coverage

def timeline(wide: pd.DataFrame, capacity: pd.Series) -> pd.DataFrame:
    """Per unit: `first` and `last` half hour reported, and `started`, the first in operation.

    A unit reports long before it is complete. It counts as in operation from the first half
    hour its output exceeds `IN_OPERATION` of its registered capacity; NaT if it never does.
    """
    reported = wide.notna()
    above = wide > IN_OPERATION * capacity
    return pd.DataFrame({
        "first": reported.idxmax(),
        "last": reported[::-1].idxmax(),
        "started": above.idxmax().where(above.any()),
    })


def operating(wide: pd.DataFrame, started: pd.Series) -> pd.DataFrame:
    """True where a unit reports and is in operation (at or after its `started`)."""
    half_hours = wide.index.to_numpy()[:, None]
    return wide.notna() & (half_hours >= started.to_numpy()[None, :])


def capacity_gw(mask: pd.DataFrame, capacity: pd.Series) -> pd.Series:
    """Registered capacity of the units that are True in `mask`, per half hour [GW]."""
    capacity_mw = mask.to_numpy() @ capacity.fillna(0).to_numpy()
    return pd.Series(capacity_mw, index=mask.index) / MW_PER_GW


def reporting_by_year(wide: pd.DataFrame, units: pd.DataFrame, capacity: pd.Series) -> pd.DataFrame:
    """At the end of each year: units that have started reporting, units in operation and their
    capacity [GW].
    """
    times = timeline(wide, capacity)
    first_year = times["first"].dt.year
    rows = {}
    for year in range(first_year.min(), first_year.max() + 1):
        running = times.started.dt.year <= year
        rows[year] = {
            "units reporting": int((first_year <= year).sum()),
            "units in operation": int(running.sum()),
            "capacity in operation [GW]": _sum_gw(capacity[running]),
        }
    table = pd.DataFrame(rows).T.astype({"units reporting": int, "units in operation": int})
    return table.rename_axis("end of")


def coverage_facts(wide: pd.DataFrame, capacity: pd.Series) -> pd.DataFrame:
    """Gaps, units that have stopped, and how long units take to reach operation."""
    times = timeline(wide, capacity)
    reported = wide.notna()
    start, end = wide.index.min(), wide.index.max()

    someone_reports = reported.any(axis=1)
    # The last day may be incomplete
    reports_per_day = someone_reports.resample("1D").sum().iloc[:-1]
    empty_days = reports_per_day.index[reports_per_day == 0]

    # A gap of a unit: between its first and last report, it is silent while other units report.
    in_reporting_life = _between(wide.index, times["first"], times["last"])
    gaps = in_reporting_life & ~reported.to_numpy() & someone_reports.to_numpy()[:, None]

    still_reporting = times["last"] >= end - pd.Timedelta(days=7)
    never_started = times.started.isna()
    days_to_operation = (times.started - times["first"]).dt.days
    slow_starters = int((days_to_operation > 365).sum())
    days_without_data = ", ".join(f"{day:%Y-%m-%d}" for day in empty_days) or "none"
    never_started_gw = _sum_gw(capacity[never_started])
    return _facts({
        "half hours": f"{len(wide):,} ({start:%Y-%m-%d} to {end:%Y-%m-%d})",
        "units reporting from the first day": int((times["first"] == start).sum()),
        "units reporting in the last week of data": f"{int(still_reporting.sum())} of {len(times)}",
        "days with no data for any unit": days_without_data,
        "other half hours missing between a unit's first and last report": int(gaps.sum()),
        "days from first report to operation": f"median {days_to_operation.median():.0f}; "
                                               f"more than a year for {slow_starters} units",
        "units never in operation": f"{int(never_started.sum())} ({never_started_gw:.1f} GW)",
    })


# Data quality

def settlement_runs(gen: pd.DataFrame) -> pd.DataFrame:
    """Rows per settlement run and the period each run covers, oldest first."""
    runs = gen.groupby("run", observed=True).time.agg(rows="size", first="min", last="max")
    runs = runs.sort_values("last")
    return runs.assign(share=runs.rows / runs.rows.sum())


def peaks(wide: pd.DataFrame, capacity: pd.Series) -> pd.DataFrame:
    """Per unit: registered `capacity`, `peak` (output exceeded in 0.1 % of half hours) and their
    `ratio`.
    """
    peak = wide.quantile(0.999)      # robust to the few spikes
    ratio = (peak / capacity).replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame({"capacity": capacity, "peak": peak, "ratio": ratio})


def _describe_row(row: pd.Series) -> str:
    return f"{row.mw:,.0f} MW ({row.unit}, {row.time:%Y-%m-%d %H:%M}, run {row.run})"


def quality_facts(gen: pd.DataFrame, wide: pd.DataFrame, capacity: pd.Series) -> pd.DataFrame:
    """Regularity in time, negative and zero values, and the rows that can only be metering errors.
    """
    # The last day may be incomplete
    half_hours_per_day = wide.notna().any(axis=1).resample("1D").sum().iloc[:-1]
    complete_days = int((half_hours_per_day == HALF_HOURS_PER_DAY).sum())

    unit_capacity = gen.unit.map(capacity).astype("float32")
    spikes = gen[gen.mw > SPIKE * unit_capacity]
    dips = gen[gen.mw < DIP_MW]
    negative = gen.mw[gen.mw < 0]
    near_zero = (wide.abs() < 0.01 * capacity).to_numpy().sum()
    reported = wide.notna().to_numpy().sum()
    no_capacity = capacity[~(capacity > 0)].index
    return _facts({
        "rows": f"{len(gen):,}",
        "duplicate unit half hours": int(gen.duplicated(["unit", "time"]).sum()),
        "UTC days with all 48 half hours": f"{complete_days:,} of {len(half_hours_per_day):,}",
        "negative values": f"{(gen.mw < 0).mean():.1%} of rows; median {negative.median():.2f} MW",
        "exactly zero": f"{(gen.mw == 0).mean():.1%} of rows",
        "below 1 % of capacity": f"{near_zero / reported:.1%} of rows",
        f"above {SPIKE} x capacity": f"{len(spikes)} rows in {spikes.unit.nunique()} units",
        "highest value": _describe_row(spikes.loc[spikes.mw.idxmax()]),
        f"below {DIP_MW} MW": f"{len(dips):,} rows in {dips.unit.nunique()} units",
        "lowest value": _describe_row(dips.loc[dips.mw.idxmin()]),
        "units with no registered capacity": ", ".join(no_capacity) or "none",
    })


# Against the national figure

def national(wide: pd.DataFrame) -> pd.DataFrame:
    """Sum of the wind units (`units`) next to the GB wind figure of FUELHH (`national`), per half
    hour [GW].
    """
    figure = read.dataset("FUELHH").set_index("startTime").generation.sort_index()
    units = wide.sum(axis=1, min_count=1)
    return pd.DataFrame({"units": units, "national": figure}).dropna() / MW_PER_GW


def national_facts(both: pd.DataFrame) -> pd.DataFrame:
    """How closely the units follow the national figure, and the faults of the national figure
    itself.
    """
    published = read.dataset("FUELHH", columns=["startTime"]).startTime
    expected = pd.date_range(published.min(), published.max(), freq="30min")
    unpublished = expected.difference(pd.DatetimeIndex(published))

    yearly = both.groupby(both.index.year).sum()
    share = yearly.units / yearly.national
    difference = both.units - both.national
    national_zero = (both.national == 0) & (both.units > 1)
    highest = f"{both.units.max():.1f} GW ({both.units.idxmax():%Y-%m-%d %H:%M})"
    return _facts({
        "half-hourly correlation": f"{both.units.corr(both.national):.4f}",
        "mean difference (units - national)": f"{difference.mean():+.2f} GW",
        "share of the national energy, by year": f"{share.min():.0%} to {share.max():.0%}",
        "highest sum of the units": highest,
        "half hours without a national figure": f"{len(unpublished)} of {len(expected):,}",
        "national figure zero while the units exceed 1 GW": int(national_zero.sum()),
    })


# Output through time

def fleet(wide: pd.DataFrame, capacity: pd.Series) -> pd.DataFrame:
    """All wind units together, per half hour: output `gw`, and capacity factor `cf` of the units in
    operation.
    """
    in_operation = operating(wide, timeline(wide, capacity).started)
    output_mw = wide.where(in_operation).sum(axis=1)
    capacity_mw = capacity_gw(in_operation, capacity) * MW_PER_GW
    return pd.DataFrame({
        "gw": wide.sum(axis=1, min_count=1) / MW_PER_GW,
        "cf": output_mw / capacity_mw,
    })


def whole_years(frame: pd.DataFrame, first: int = 2020) -> pd.DataFrame:
    """The rows from `first` to the last complete calendar year."""
    last_year_starts = f"{frame.index.max().year}-01-01"
    return frame[(frame.index >= f"{first}-01-01") & (frame.index < last_year_starts)]


def fleet_by_year(fleet: pd.DataFrame) -> pd.DataFrame:
    """Per complete year: mean output [GW], capacity factor, and the capacity factor exceeded 90 %,
    50 % and 10 % of the time.
    """
    full = whole_years(fleet)
    by_year = full.groupby(full.index.year)
    quantiles = {"exceeded 90 % of the time": 0.1, "median": 0.5, "exceeded 10 % of the time": 0.9}
    table = pd.DataFrame(
        {"mean output [GW]": by_year.gw.mean(), "capacity factor": by_year.cf.mean()}
    )
    for label, quantile in quantiles.items():
        table[label] = by_year.cf.quantile(quantile)

    whole_period = f"{full.index.year.min()}-{full.index.year.max()}"
    table.loc[whole_period] = [
        full.gw.mean(), full.cf.mean(), *(full.cf.quantile(q) for q in quantiles.values()),
    ]
    return table.rename_axis("year")


# Capacity factor per unit

def unit_load(wide: pd.DataFrame, capacity: pd.Series, year: int) -> pd.DataFrame:
    """Output over registered capacity in `year`, for the units in operation before it that report
    all year.
    """
    in_year = wide.loc[str(year)]
    started = timeline(wide, capacity).started
    reports_all_year = in_year.notna().mean() > 0.95
    started_before = started < f"{year}-01-01"
    complete = in_year.columns[reports_all_year & started_before]
    return (in_year[complete] / capacity[complete]).astype("float32")


def unit_capacity_factors(load: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Capacity factor of each unit of `unit_load`, highest first, with its name, owner and
    capacity.
    """
    factor = load.mean().sort_values(ascending=False).rename("capacity_factor")
    described = units.loc[factor.index, ["bmUnitName", "leadPartyName", "generationCapacity"]]
    return described.assign(capacity_factor=factor)


# Curtailment

def curtailment(
    gen: pd.DataFrame,
    where: pd.DataFrame,
    year: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metered, planned and curtailed output in `year`: per unit and half hour, and per unit.

    `balance`, indexed by (`unit`, `time`): `metered` (B1610) and `planned` (PN) [MW],
    `instructed` (a Bid-Offer Acceptance covers the half hour), `system` (one flagged as a
    system action, `soFlag`, covers it) and `shortfall`, planned minus metered output where
    instructed [MW]. That is the estimate from Elexon alone.

    `per_unit`, most curtailed first: `metered_gwh`, `curtailed_gwh` (NESO's record of the
    output the unit was instructed not to generate), `curtailed_share` of what it would have
    generated, the Elexon `estimate_gwh`, and the unit's name, farm code, region and position.
    """
    months = (f"{year}-01", f"{year}-12")
    planned = read.half_hourly(read.dataset("PN", *months))
    planned.index = planned.index.set_levels(planned.index.levels[0].astype(str), level=0)
    acceptances = read.dataset("BOALF", *months)
    accepted = read.accepted_half_hours(acceptances)
    for_the_system = read.accepted_half_hours(acceptances[acceptances.soFlag])

    in_year = gen[gen.time.dt.year == year]
    unit_and_time = pd.MultiIndex.from_arrays(
        [in_year.unit.astype(str), in_year.time], names=["unit", "time"],
    )
    metered = pd.Series(in_year.mw.to_numpy(), index=unit_and_time)

    balance = pd.DataFrame({"metered": metered, "planned": planned}).dropna()
    balance["instructed"] = balance.index.isin(accepted)
    balance["system"] = balance.index.isin(for_the_system)
    below_plan = (balance.planned - balance.metered).clip(lower=0)
    balance["shortfall"] = below_plan.where(balance.instructed, 0)

    # NESO's record, by NESO unit id; its index becomes the Elexon id
    instructed_mw = neso.curtailment(year, year).groupby("unit", observed=True).mw.sum()
    official = instructed_mw / MW_HALF_HOURS_PER_GWH
    elexon_id = pd.Series(where.index, index=where.neso_unit)
    official.index = official.index.astype(str).map(elexon_id)
    official = official[official.index.notna()]

    per_unit = balance.groupby(level="unit").agg(
        metered_gwh=("metered", _energy_gwh),
        estimate_gwh=("shortfall", _energy_gwh),
        instructed_share=("instructed", "mean"),
    ).astype(float)
    per_unit["curtailed_gwh"] = official.reindex(per_unit.index).fillna(0).astype(float)
    available_gwh = per_unit.metered_gwh + per_unit.curtailed_gwh
    per_unit["curtailed_share"] = per_unit.curtailed_gwh / available_gwh
    per_unit = per_unit.join(where[["name", "farm", "region", "capacity", "lat", "lon"]])
    return balance, per_unit.sort_values("curtailed_gwh", ascending=False)


def _shares(groups) -> pd.DataFrame:
    """Units, capacity, metered and curtailed energy, and the curtailed share, per group of
    `per_unit`.
    """
    table = groups.agg(
        units=("capacity", "size"),
        capacity_gw=("capacity", _sum_gw),
        metered_twh=("metered_gwh", _sum_twh),
        curtailed_twh=("curtailed_gwh", _sum_twh),
    )
    share = table.curtailed_twh / (table.metered_twh + table.curtailed_twh)
    return table.assign(curtailed_share=share.astype(float).clip(lower=0))


def curtailment_by_region(per_unit: pd.DataFrame) -> pd.DataFrame:
    """Capacity, metered and curtailed energy and the curtailed share by NESO region, most curtailed
    first.
    """
    return _shares(per_unit.groupby("region")).sort_values("curtailed_share", ascending=False)


def curtailment_by_farm(per_unit: pd.DataFrame) -> pd.DataFrame:
    """The same per located farm code, with its name and position, most curtailed energy first."""
    located = per_unit.dropna(subset=["lat"]).groupby("farm")
    table = located.agg(name=("name", "first"), lat=("lat", "first"), lon=("lon", "first"))
    table = table.join(_shares(located))
    return table.sort_values("curtailed_twh", ascending=False)


def curtailment_facts(
    balance: pd.DataFrame,
    per_unit: pd.DataFrame,
    year: int,
    large_mw: float = 30,
) -> pd.DataFrame:
    """Totals for `year`, the check of NESO's record against the Elexon estimate, and how uneven the
    loss is.
    """
    curtailed = _sum_twh(per_unit.curtailed_gwh)
    metered = _sum_twh(per_unit.metered_gwh)
    estimate = _sum_twh(per_unit.estimate_gwh)
    estimate_correlation = per_unit.estimate_gwh.corr(per_unit.curtailed_gwh)
    every_unit = neso.curtailment(year, year).mw.sum() / MW_HALF_HOURS_PER_GWH / GWH_PER_TWH

    acceptances = read.dataset("BOALF", f"{year}-01", f"{year}-12", ["soFlag"])
    uninstructed = balance[~balance.instructed]
    plan_correlation = uninstructed.metered.corr(uninstructed.planned)
    plan_difference = (uninstructed.metered - uninstructed.planned).mean()

    large = per_unit[per_unit.capacity >= large_mw]
    lose_little = int((large.curtailed_share < 0.02).sum())
    lose_a_tenth = int((large.curtailed_share > 0.1).sum())
    lose_half = int((large.curtailed_share > 0.5).sum())
    top = curtailment_by_farm(per_unit).head(4)

    curtailed_share = curtailed / (metered + curtailed)
    record = f"{curtailed:.1f} TWh, {curtailed_share:.1%} of what would have been generated"
    estimated = (
        f"{estimate:.1f} TWh; correlation with NESO across units {estimate_correlation:.3f}"
    )
    system_actions = f"{acceptances.soFlag.mean():.0%} of {len(acceptances):,}"
    against_plan = (
        f"correlation {plan_correlation:.3f}; mean difference {plan_difference:+.1f} MW per unit"
    )
    large_units = (
        f"{len(large)}: {lose_little} lose under 2 %, "
        f"{lose_a_tenth} over 10 %, {lose_half} over half"
    )
    top_share_of_curtailed = top.curtailed_twh.sum() / curtailed
    most_curtailed = (
        f"{', '.join(top.name)}: "
        f"{top.curtailed_share.min():.0%} to {top.curtailed_share.max():.0%} of their output, "
        f"{top_share_of_curtailed:.0%} of all curtailed energy"
    )
    return _facts({
        "units with planned and metered output": (
            f"{len(per_unit)} ({_sum_gw(per_unit.capacity):.1f} GW)"
        ),
        "units instructed down at least once": int((per_unit.curtailed_gwh > 0).sum()),
        "metered": f"{metered:.1f} TWh",
        "curtailed (NESO's record)": record,
        "curtailed (estimate: planned minus metered)": estimated,
        "curtailed, every wind unit in NESO's record": f"{every_unit:.1f} TWh",
        "acceptances flagged as system actions": system_actions,
        "unit half hours under an instruction": f"{balance.instructed.mean():.1%}",
        "metered against planned, outside instructions": against_plan,
        f"units of {large_mw:.0f} MW or more": large_units,
        "the four most curtailed farm codes": most_curtailed,
    })


def curtailed_week(balance: pd.DataFrame, unit: str) -> pd.DataFrame:
    """One week of `balance` for `unit`, plus its export `limit` (MELS): the week that best shows
    both states.
    """
    one_unit = balance.xs(unit, level="unit")
    instructed_share = one_unit.instructed.resample("7D").mean()
    # The week closest to half instructed
    start = (instructed_share * (1 - instructed_share)).idxmax()
    end = start + pd.Timedelta(days=7)
    week = one_unit[start:end]
    export_limits = read.dataset("MELS", f"{start:%Y-%m}", f"{end:%Y-%m}").query("bmUnit == @unit")
    limit = read.half_hourly(export_limits).droplevel("unit")
    return week.assign(limit=limit.reindex(week.index))



# Curtailment and the wind

# Nominal hub heights [m] by `offshore` until each farm has its own (turbine models and hub
# heights are still to be researched): typical of the onshore fleet and of recent offshore farms
HUB_HEIGHT = {False: 80.0, True: 110.0}
# Power-law exponent from 10 m to the hub, by `offshore`: the median from 10 to 100 m in ERA5
# at sea (0.09), and onshore between its day (0.15) and night (0.26) medians, from
# hub_height_methods.ipynb (July 2025)
SHEAR = {False: 0.2, True: 0.09}
# Its cut-in, rated and cut-out speeds stand in for every farm's
TURBINE = turbine.IEA_15MW
# A unit half hour is short of plan when metered output is this share of capacity below PN
SHORT = 0.05
# MELS under this share of capacity means the unit declared itself (partly) unavailable
LIMITED = 0.9
WIND_BANDS = {
    "below cut-in": (0, TURBINE.cut_in),
    "cut-in to rated": (TURBINE.cut_in, TURBINE.rated),
    "rated to cut-out": (TURBINE.rated, TURBINE.cut_out),
    "above cut-out": (TURBINE.cut_out, np.inf),
}
CAUSES = [
    "instructed: system action",
    "instructed: energy action",
    "not instructed: wind above cut-out",
    "not instructed: wind below cut-in",
    "not instructed: export limit lowered",
    "not instructed: other",
]


def with_wind(
    balance: pd.DataFrame,
    farm_wind: pd.DataFrame,
    where: pd.DataFrame,
) -> pd.DataFrame:
    """`balance` plus the wind at each unit's farm: `ws10` and `hub_ws` [m/s].

    `farm_wind` is `ukwind.validation.farm_match.load()`. `ws10` is UKV's 10 m wind, ERA5's
    where UKV has none; `hub_ws` scales it to the nominal `HUB_HEIGHT` with a power law of
    exponent `SHEAR`, both by whether the farm is offshore. A half hour takes the hour nearest
    its middle: hh:00 takes hh:00 and hh:30 takes hh+1:00. Units without a position get NaN.
    """
    units = balance.index.get_level_values("unit")
    farms = where["farm"].reindex(units).to_numpy()
    half_hours = balance.index.get_level_values("time").as_unit("ns")
    nearest_hour = (half_hours + pd.Timedelta(minutes=15)).round("h")
    hourly = farm_wind.assign(time=farm_wind.time.dt.as_unit("ns")).set_index(["farm", "time"])
    ukv_else_era5 = hourly["ukv_ws10"].fillna(hourly["era5_ws10"])
    ws10 = ukv_else_era5.reindex(pd.MultiIndex.from_arrays([farms, nearest_hour])).to_numpy()
    offshore = where["offshore"].reindex(units).fillna(False).to_numpy(dtype=bool)
    hub_height = np.where(offshore, HUB_HEIGHT[True], HUB_HEIGHT[False])
    shear = np.where(offshore, SHEAR[True], SHEAR[False])
    hub_ws = profiles.power_law(ws10, 10.0, hub_height, shear)
    return balance.assign(ws10=ws10.astype("float32"), hub_ws=hub_ws.astype("float32"))


def export_limits(year: int) -> pd.Series:
    """Each unit's export limit (MELS, last notification) per half hour of `year` [MW]."""
    return read.half_hourly(read.dataset("MELS", f"{year}-01", f"{year}-12"))


def shortfall_causes(
    balance: pd.DataFrame,
    where: pd.DataFrame,
    limits: pd.Series,
) -> pd.DataFrame:
    """Every unit half hour short of plan, with how far short (`gap`, MW) and its likely `cause`.

    `balance` is `with_wind(...)` and `limits` is `export_limits(year)`. Short of plan means
    metered at least `SHORT` x capacity below PN. The cause is the first of `CAUSES` that fits:
    an instruction (curtailment, split by `soFlag`), else the hub wind outside the turbine's
    working range, else a lowered export limit (an outage the unit declared), else none of
    these (the plan was too high: a forecast error, or an outage it did not declare).
    """
    capacity = where["capacity"].reindex(balance.index.get_level_values("unit")).to_numpy()
    below_plan = (balance.planned - balance.metered).to_numpy()
    short = below_plan >= SHORT * capacity
    rows = balance[short]
    limit = limits.reindex(rows.index).to_numpy()
    limited = limit < LIMITED * capacity[short]
    conditions = [
        rows.instructed & rows.system,
        rows.instructed & ~rows.system,
        rows.hub_ws >= TURBINE.cut_out,
        rows.hub_ws < TURBINE.cut_in,
        limited,
    ]
    cause = np.select(conditions, CAUSES[:-1], default=CAUSES[-1])
    return pd.DataFrame(
        {"gap": below_plan[short], "cause": pd.Categorical(cause, CAUSES), "hub_ws": rows.hub_ws},
        index=rows.index,
    )


def cause_shares(causes: pd.DataFrame, where: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Energy short of plan [GWh] and the share of each cause, for all units and the `top_n`
    farm codes with the most.
    """
    farm = where["farm"].reindex(causes.index.get_level_values("unit")).to_numpy()
    energy = causes.assign(farm=farm).pivot_table(
        index="farm", columns="cause", values="gap", aggfunc="sum", observed=False,
    ) / MW_HALF_HOURS_PER_GWH
    by_cause = causes.groupby("cause", observed=False).gap.sum() / MW_HALF_HOURS_PER_GWH
    energy.loc["all units"] = by_cause
    total = energy.sum(axis=1)
    top = total.drop("all units").nlargest(top_n).index
    order = ["all units", *top]
    shares = energy.loc[order].div(total[order], axis=0)
    names = where.groupby("farm")["name"].first().reindex(order).fillna("")
    return shares.assign(gwh=total[order], name=names)[["name", "gwh", *CAUSES]]


def instructed_wind(balance: pd.DataFrame, where: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """How hard the wind blew while output was cut: the share of curtailed energy (`shortfall`)
    in each band of nominal hub-height wind (`WIND_BANDS`), for all units and the `top_n` farms.

    Curtailed energy with the wind between rated and cut-out is output the wind would have
    given at full power: the clearest sign of a grid constraint rather than weather.
    """
    curtailed = balance[balance.shortfall > 0]
    farm = where["farm"].reindex(curtailed.index.get_level_values("unit")).to_numpy()
    edges = [low for low, _ in WIND_BANDS.values()] + [np.inf]
    band = pd.cut(curtailed.hub_ws, edges, labels=list(WIND_BANDS), right=False)
    frame = pd.DataFrame({"farm": farm, "band": band, "gwh": curtailed.shortfall.to_numpy()})
    frame["gwh"] /= MW_HALF_HOURS_PER_GWH
    energy = frame.pivot_table(index="farm", columns="band", values="gwh", aggfunc="sum",
                               observed=False)
    energy.loc["all units"] = frame.groupby("band", observed=False).gwh.sum()
    total = energy.sum(axis=1)
    top = total.drop("all units").nlargest(top_n).index
    order = ["all units", *top]
    shares = energy.loc[order].div(total[order], axis=0)
    names = where.groupby("farm")["name"].first().reindex(order).fillna("")
    return shares.assign(name=names, gwh=total[order])[["name", "gwh", *WIND_BANDS]]


def curtailment_events(balance: pd.DataFrame, where: pd.DataFrame) -> pd.DataFrame:
    """One row per run of consecutive instructed half hours of a unit, most energy first.

    `start`, `hours`, curtailed energy (`shortfall_gwh`), the share of its half hours under a
    system action, and the mean and highest nominal hub-height wind (`with_wind`).
    """
    instructed = balance[balance.instructed].sort_index()
    units = instructed.index.get_level_values("unit")
    times = instructed.index.get_level_values("time")
    follows = (units[1:] == units[:-1]) & ((times[1:] - times[:-1]) == read.HALF_HOUR)
    event = np.cumsum(np.r_[True, ~follows])
    frame = instructed.reset_index().assign(event=event)
    events = frame.groupby("event").agg(
        unit=("unit", "first"),
        start=("time", "first"),
        half_hours=("time", "size"),
        shortfall_gwh=("shortfall", _energy_gwh),
        system_share=("system", "mean"),
        mean_hub_ws=("hub_ws", "mean"),
        max_hub_ws=("hub_ws", "max"),
    )
    events["hours"] = events.pop("half_hours") / 2
    events["farm"] = where["farm"].reindex(events.unit).to_numpy()
    return events.sort_values("shortfall_gwh", ascending=False).reset_index(drop=True)


def event_facts(events: pd.DataFrame) -> pd.DataFrame:
    """How long the instructions last and what the wind was doing during them."""
    energy = events.shortfall_gwh.sum()
    long_share = events.shortfall_gwh[events.hours >= 24].sum() / energy
    windy_events = events.mean_hub_ws >= TURBINE.rated
    windy_share = events.shortfall_gwh[windy_events].sum() / energy
    calm_events = events.max_hub_ws < TURBINE.cut_in
    calm_share = events.shortfall_gwh[calm_events].sum() / energy
    storm_events = events.max_hub_ws >= TURBINE.cut_out
    storm_share = events.shortfall_gwh[storm_events].sum() / energy
    windy = f"curtailed energy in events with mean hub wind ≥ rated ({TURBINE.rated:.1f} m/s)"
    calm = f"... where the hub wind never reached cut-in ({TURBINE.cut_in:.0f} m/s)"
    storm = f"... where the hub wind reached cut-out ({TURBINE.cut_out:.0f} m/s)"
    return _facts({
        "instruction events (runs of instructed half hours of a unit)": f"{len(events):,}",
        "median length": f"{events.hours.median():.1f} h",
        "curtailed energy in events of a day or more": f"{long_share:.0%}",
        windy: f"{windy_share:.0%}",
        calm: f"{calm_share:.1%}",
        storm: f"{storm_share:.1%}",
    })


def farm_half_hours(balance: pd.DataFrame, where: pd.DataFrame, farm: str) -> pd.DataFrame:
    """The units of one farm code summed per half hour: `metered`, `planned`, `capacity` of the
    units reporting, `instructed` (any unit), and the farm's `hub_ws`.
    """
    units = where.index[where.farm == farm]
    rows = balance[balance.index.get_level_values("unit").isin(units)]
    capacity = where["capacity"].reindex(rows.index.get_level_values("unit")).to_numpy()
    by_time = rows.assign(capacity=capacity).groupby(level="time")
    return by_time.agg(
        metered=("metered", "sum"),
        planned=("planned", "sum"),
        capacity=("capacity", "sum"),
        instructed=("instructed", "any"),
        hub_ws=("hub_ws", "first"),
    )


def most_curtailed_farms(
    balance: pd.DataFrame,
    where: pd.DataFrame,
    per_unit: pd.DataFrame,
    top_n: int = 4,
) -> dict[str, pd.DataFrame]:
    """`farm_half_hours` of the `top_n` farm codes that lost the most energy, by farm name."""
    top = curtailment_by_farm(per_unit).head(top_n)
    # A farm takes the name of its first unit, without the unit number
    labels = top.name.str.replace(r"[\s\d]+$", "", regex=True) + " (" + top.index + ")"
    return {label: farm_half_hours(balance, where, farm) for farm, label in labels.items()}
