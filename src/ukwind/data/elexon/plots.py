"""Figures for `elexon_eda.ipynb`, in the house style of `ukwind.style`.

Pure functions from the frames of `ukwind.data.elexon.summary` to a Figure. Teal is the data,
orange the summary or the comparison. Capacity factor is output over registered capacity.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ukwind.data.elexon import summary
from ukwind.energy import turbine
from ukwind.style import (
    GRID, INK_MUTED, INK_SECONDARY, ORANGE, SEQUENTIAL_CMAP, TEAL, TEAL_RAMP, VIOLET,
    credited, titles, uk_axis, uk_map,
)


SITE_SOURCES = ("elexon", "neso", "repd", "emodnet")
# The farm wind of `summary.with_wind`: UKV, ERA5 where UKV has none, at the farm positions
WIND_SOURCES = ("elexon", "ukv", "era5", "repd", "emodnet")
MW_PER_GW = 1e3
MW_HALF_HOURS_PER_GWH = 2e3   # a half hour at 1 MW is 0.5 MWh


def _marker_area(mw: pd.Series) -> pd.Series:
    return mw / 3 + 8


@credited("elexon")
def plot_unit_sizes(units: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    """Histogram of unit capacity, and the capacity of the `top_n` largest farm codes."""
    figure, axes = plt.subplots(
        1, 2, figsize=(14, 5.5), constrained_layout=True, width_ratios=[1, 1.2],
    )
    sizes, largest = axes

    capacity = units.generationCapacity
    sizes.hist(capacity, bins=np.arange(0, 475, 25), color=TEAL, edgecolor="white")
    sizes.set(xlabel="Generation capacity of the unit [MW]", ylabel="Units")
    titles(sizes, "Unit size", f"{len(units)} wind BM units; median {capacity.median():.0f} MW")

    farms = summary.farms(units).head(top_n).iloc[::-1]   # the largest at the top of the chart
    farm_labels = farms.index + "  (" + farms.units.astype(str) + ")"
    largest.barh(farm_labels, farms.capacity_mw / MW_PER_GW, color=TEAL, height=0.7)
    largest.set(xlabel="Generation capacity [GW]")
    largest.grid(axis="y", visible=False)
    titles(
        largest,
        f"The {top_n} largest farm codes",
        "Units sharing a code, with the number of units in brackets",
    )
    return figure


@credited(*SITE_SOURCES)
def plot_sites_map(where: pd.DataFrame) -> plt.Figure:
    """Map of the located units, one marker per farm code: onshore and offshore, marker area by
    capacity.
    """
    import cartopy.crs as ccrs

    located = where[where.match != "none"]
    farms = located.groupby("farm").agg(
        lat=("lat", "first"),
        lon=("lon", "first"),
        mw=("capacity", "sum"),
        offshore=("offshore", "first"),
    )
    subtitle = (
        f"{len(located)} of {len(where)} units, drawn as {len(farms)} farm codes; "
        "marker area is capacity"
    )
    figure, axis = uk_map("Where the wind BM units are", subtitle)

    groups = [
        ("Onshore", TEAL, farms[~farms.offshore]), ("Offshore", ORANGE, farms[farms.offshore]),
    ]
    handles = []
    for label, colour, group in groups:
        axis.scatter(
            group.lon,
            group.lat,
            s=_marker_area(group.mw),
            color=colour,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.6,
            transform=ccrs.PlateCarree(),
            zorder=3,
        )
        legend_label = f"{label}: {len(group)} farm codes, {group.mw.sum() / MW_PER_GW:.1f} GW"
        handles.append(
            Line2D([], [], marker="o", ls="", color=colour, markersize=8, label=legend_label)
        )
    axis.legend(handles=handles, loc="upper left")
    return figure


@credited("elexon")
def plot_coverage(wide: pd.DataFrame, capacity: pd.Series) -> plt.Figure:
    """Share of each month a unit reports (units ordered by first report), and the capacity
    reporting and in operation.
    """
    times = summary.timeline(wide, capacity)
    reported = wide.notna()
    figure, (heatmap, capacities) = plt.subplots(2, 1, figsize=(13, 10), constrained_layout=True,
                                                 height_ratios=[3.2, 1], sharex=True)

    by_first_report = times["first"].sort_values(kind="stable").index
    monthly = reported.resample("MS").mean()[by_first_report].T   # units (rows) by months (columns)
    mesh = heatmap.pcolormesh(monthly.columns, np.arange(len(monthly)), monthly.where(monthly > 0),
                              cmap=SEQUENTIAL_CMAP, vmin=0, vmax=1, shading="nearest")
    heatmap.set(ylabel="Units, ordered by first report")
    heatmap.grid(False)
    titles(heatmap, "Share of half hours reported, per unit and month", "White: no data")
    figure.colorbar(mesh, ax=heatmap, label="Share of the month", shrink=0.6, pad=0.01)

    in_operation = summary.operating(wide, times.started)
    states = (("Reporting", ORANGE, reported), ("In operation", TEAL, in_operation))
    for label, colour, mask in states:
        monthly_capacity = summary.capacity_gw(mask, capacity).resample("MS").mean()
        capacities.plot(monthly_capacity, color=colour, lw=2, label=label)
    capacities.set(ylabel="Capacity [GW]", ylim=(0, None))
    capacities.legend(loc="lower right", ncols=2)
    titles(capacities, "Registered capacity of the units",
           f"Today's capacity of each unit. In operation: after its output first exceeds "
           f"{summary.IN_OPERATION:.0%} of that capacity")
    return figure


@credited("elexon")
def plot_peak_output(peaks: pd.DataFrame) -> plt.Figure:
    """Peak output of each unit against its registered capacity, and the histogram of their ratio
    (`summary.peaks`).
    """
    figure, (scatter, histogram) = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)

    limit = float(max(peaks.peak.max(), peaks.capacity.max())) * 1.05
    scatter.plot([0, limit], [0, limit], color=INK_MUTED, lw=1)
    scatter.scatter(peaks.capacity, peaks.peak, s=18, color=TEAL, alpha=0.7, linewidths=0)
    scatter.set(
        xlabel="Generation capacity in the reference list [MW]",
        ylabel="Output exceeded in 0.1 % of half hours [MW]",
        xlim=(0, limit),
        ylim=(0, limit),
    )
    titles(scatter, "Peak output against registered capacity",
           "One dot per unit; on the line, the unit reaches exactly its registered capacity")

    above = int((peaks.ratio > 1.1).sum())
    below = int((peaks.ratio < 0.8).sum())
    histogram.hist(
        peaks.ratio.dropna(), bins=np.arange(0, 1.55, 0.05), color=TEAL, edgecolor="white",
    )
    histogram.set(xlabel="Peak output / generation capacity", ylabel="Units")
    titles(histogram, "The same ratio, per unit",
           f"Median {peaks.ratio.median():.2f}; {above} units above 1.1, {below} below 0.8")
    return figure


@credited("elexon")
def plot_national(both: pd.DataFrame, days: int = 60) -> plt.Figure:
    """The sum of the wind units against the national wind figure: the last `days`, and their energy
    ratio by year.
    """
    figure, axes = plt.subplots(
        1, 2, figsize=(14, 5), constrained_layout=True, width_ratios=[1.5, 1],
    )
    series, shares = axes

    recent = both[both.index >= both.index.max() - pd.Timedelta(days=days)]
    series.plot(recent.index, recent.national, color=ORANGE, lw=1.6, label="National wind (FUELHH)")
    series.plot(
        recent.index, recent.units, color=TEAL, lw=1.6, label="Sum of the wind units (B1610)",
    )
    series.set(ylabel="Output [GW]")
    series.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=2)
    series.xaxis.set_major_formatter(mdates.ConciseDateFormatter(series.xaxis.get_major_locator()))
    titles(series, f"Last {days} days", "Half-hourly means")

    yearly = both.groupby(both.index.year).sum()
    share = yearly.units / yearly.national
    shares.bar(share.index.astype(str), share, color=TEAL, width=0.6)
    shares.grid(axis="x", visible=False)
    shares.set(ylabel="Sum of units / national", ylim=(0, 1.1))
    for year, value in share.items():
        shares.text(
            str(year), value + 0.01, f"{value:.2f}", ha="center", fontsize=9, color=INK_SECONDARY,
        )
    titles(
        shares,
        "Share of the national figure, by year",
        "Energy of the wind units / energy in FUELHH",
    )
    return figure


@credited("elexon")
def plot_fleet(fleet: pd.DataFrame) -> plt.Figure:
    """Output of all wind units through time, and their capacity factor by year, month and hour of
    day (`summary.fleet`).
    """
    full = summary.whole_years(fleet)
    years = f"{full.index.year.min()}-{full.index.year.max()}"
    figure, axes = plt.subplots(2, 2, figsize=(14, 8.5), constrained_layout=True)
    (output, by_year), (by_month, by_hour) = axes

    monthly = fleet.gw.resample("MS").mean()
    output.plot(monthly.index, monthly, color=TEAL, lw=1.2, label="Monthly mean")
    output.plot(
        monthly.index,
        monthly.rolling(12, center=True).mean(),
        color=ORANGE,
        lw=2,
        label="12-month mean",
    )
    output.set(ylabel="Output [GW]", ylim=(0, None))
    output.legend(loc="upper left", ncols=2)
    titles(output, "Output of all wind units")

    yearly = full.cf.groupby(full.index.year).mean()
    by_year.bar(yearly.index.astype(str), yearly, color=TEAL, width=0.6)
    by_year.grid(axis="x", visible=False)
    by_year.set(ylabel="Capacity factor", ylim=(0, 0.5))
    titles(by_year, "Capacity factor by year", "Output / registered capacity, units in operation")

    # Months (rows) by years
    months = full.cf.groupby([full.index.year, full.index.month]).mean().unstack(0)
    by_month.fill_between(months.index, months.min(axis=1), months.max(axis=1), color=TEAL_RAMP[1],
                          label="Range over the years")
    by_month.plot(months.index, months.mean(axis=1), color=TEAL, lw=2, marker="o", label="Mean")
    by_month.set(xlabel="Month", ylabel="Capacity factor", xticks=range(1, 13), ylim=(0, None))
    by_month.legend(loc="upper center", ncols=2)
    titles(by_month, "By month", years)

    seasons = [("Winter (Dec-Feb)", (12, 1, 2), TEAL), ("Summer (Jun-Aug)", (6, 7, 8), ORANGE)]
    for label, season_months, colour in seasons:
        season = full.cf[full.index.month.isin(season_months)]
        by_hour.plot(
            season.groupby(season.index.hour).mean(), color=colour, lw=2, marker="o", label=label,
        )
    by_hour.set(
        xlabel="Hour [UTC]", ylabel="Capacity factor", xticks=range(0, 24, 3), ylim=(0, None),
    )
    by_hour.legend(loc="lower center", ncols=2)
    titles(by_hour, "By hour of day", years)
    return figure


@credited("elexon")
def plot_unit_capacity_factors(load: pd.DataFrame, capacity: pd.Series, year: int) -> plt.Figure:
    """Histogram of the units' capacity factors in `year`, and their duration curves (`load`:
    `summary.unit_load`).
    """
    figure, (histogram, curves) = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)

    factor = load.mean()
    histogram.hist(factor, bins=np.arange(0, 0.75, 0.025), color=TEAL, edgecolor="white")
    histogram.set(xlabel=f"Capacity factor in {year}", ylabel="Units")
    titles(
        histogram,
        "Capacity factor of each unit",
        f"{len(factor)} units in operation before {year} and reporting all year; "
        f"median {factor.median():.2f}",
    )

    # A duration curve: the output that is exceeded for each share of the year
    share_of_time = np.linspace(0, 1, 201)
    unit_capacity = capacity[load.columns]
    together = ((load * unit_capacity).sum(axis=1) / unit_capacity.sum()).to_numpy()
    per_unit_curves = np.nanquantile(load.to_numpy(), 1 - share_of_time, axis=0)
    curves.plot(share_of_time, per_unit_curves, color=TEAL, lw=0.5, alpha=0.25)
    curves.plot(share_of_time, np.nanquantile(together, 1 - share_of_time), color=ORANGE, lw=2.5,
                label="All of these units together")
    curves.plot([], [], color=TEAL, lw=1, label="One unit")
    curves.set(
        xlabel="Share of the year",
        ylabel="Output / generation capacity",
        xlim=(0, 1),
        ylim=(-0.05, 1.3),
    )
    curves.legend(loc="upper right")
    titles(curves, "Duration curves", "Output that is exceeded for a given share of the year")
    return figure


@credited(*SITE_SOURCES)
def plot_curtailment(per_unit: pd.DataFrame, year: int, top_n: int = 20) -> plt.Figure:
    """The `top_n` most curtailed units, and a map of the curtailed share of each farm code
    (`summary.curtailment`).
    """
    import cartopy.crs as ccrs

    figure = plt.figure(figsize=(14, 7.5), constrained_layout=True)
    grid = figure.add_gridspec(1, 2, width_ratios=[1, 1.15])

    bars = figure.add_subplot(grid[0, 0])
    top = per_unit.head(top_n).iloc[::-1]   # the most curtailed at the top of the chart
    bars.barh(top.name, top.curtailed_gwh, color=TEAL, height=0.7)
    bars.grid(axis="y", visible=False)
    bars.set(xlabel=f"Curtailed energy in {year} [GWh]")
    titles(bars, f"The {top_n} units curtailed most",
           "NESO's record of the output each unit was instructed not to generate")

    # The most curtailed drawn last, on top
    farms = summary.curtailment_by_farm(per_unit).sort_values("curtailed_share")
    map_axis = uk_axis(figure, grid[0, 1])
    dots = map_axis.scatter(
        farms.lon,
        farms.lat,
        s=_marker_area(farms.capacity_gw * MW_PER_GW),
        c=farms.curtailed_share,
        cmap=SEQUENTIAL_CMAP,
        vmin=0,
        vmax=0.7,
        edgecolors=INK_MUTED,
        linewidths=0.4,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    figure.colorbar(dots, ax=map_axis, shrink=0.6, label="Curtailed share of potential output")
    titles(map_axis, "Where output is lost",
           f"Share of each farm code's potential output in {year}; marker area is capacity")
    return figure


def _instructed_periods(instructed: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Start and end of each run of consecutive instructed half hours."""
    flag = instructed.astype(int)
    change = flag.diff().fillna(flag.iloc[0])   # +1 where an instruction starts, -1 where it ends
    starts = instructed.index[change == 1]
    ends = instructed.index[change == -1]
    if len(ends) < len(starts):   # still instructed at the end of the week
        ends = ends.append(pd.DatetimeIndex([instructed.index[-1] + pd.Timedelta(minutes=30)]))
    return list(zip(starts, ends))


def _curtailed_week(
    week: pd.DataFrame,
    title: str,
    capacity_mw: float,
) -> tuple[plt.Figure, plt.Axes]:
    """The figure of `plot_curtailed_week` and its axis, for `plot_curtailed_week_with_wind`."""
    figure, axis = plt.subplots(figsize=(14, 5), constrained_layout=True)
    for index, (start, end) in enumerate(_instructed_periods(week.instructed)):
        axis.axvspan(
            start,
            end,
            color=GRID,
            lw=0,
            label="Under an instruction (BOALF)" if index == 0 else None,
        )
    axis.step(
        week.index,
        week.limit,
        where="post",
        color=INK_MUTED,
        lw=1.2,
        ls="--",
        label="Export limit (MELS)",
    )
    axis.step(week.index, week.planned, where="post", color=ORANGE, lw=1.8, label="Planned (PN)")
    axis.step(week.index, week.metered, where="post", color=TEAL, lw=1.8, label="Metered (B1610)")
    axis.set(ylabel="Output [MW]")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=4)

    curtailed_gwh = week.shortfall.sum() / MW_HALF_HOURS_PER_GWH
    metered_gwh = week.metered.sum() / MW_HALF_HOURS_PER_GWH
    titles(
        axis,
        f"{title}, week from {week.index[0]:%Y-%m-%d}",
        f"Capacity {capacity_mw:.0f} MW; {curtailed_gwh:.1f} GWh curtailed "
        f"against {metered_gwh:.1f} GWh metered",
    )
    return figure, axis


@credited("elexon")
def plot_curtailed_week(week: pd.DataFrame, title: str, capacity_mw: float) -> plt.Figure:
    """Metered and planned output and the export limit of one unit over a week, with its instructed
    half hours shaded.
    """
    figure, _ = _curtailed_week(week, title, capacity_mw)
    return figure


@credited(*WIND_SOURCES)
def plot_curtailed_week_with_wind(week: pd.DataFrame, title: str, capacity_mw: float) -> plt.Figure:
    """`plot_curtailed_week` with the nominal hub-height wind at the farm on a second axis
    (`summary.with_wind`), and the turbine's rated and cut-out speeds.
    """
    figure, axis = _curtailed_week(week, title, capacity_mw)
    wind_axis = axis.twinx()
    wind_axis.plot(week.index, week.hub_ws, color=VIOLET, lw=1.4, label="Hub-height wind (nominal)")
    for speed, name in ((summary.TURBINE.rated, "rated"), (summary.TURBINE.cut_out, "cut-out")):
        wind_axis.axhline(speed, color=VIOLET, lw=0.8, ls=":")
        wind_axis.annotate(
            name, (1, speed), xycoords=("axes fraction", "data"), xytext=(-4, 3),
            textcoords="offset points", ha="right", fontsize=8, color=VIOLET,
        )
    top = max(float(week.hub_ws.max()), summary.TURBINE.cut_out) * 1.1
    wind_axis.set(ylabel="Wind at hub height [m/s]", ylim=(0, top))
    wind_axis.grid(False)
    output_handles, output_labels = axis.get_legend_handles_labels()
    wind_handles, wind_labels = wind_axis.get_legend_handles_labels()
    axis.legend(
        output_handles + wind_handles, output_labels + wind_labels,
        loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=5,
    )
    return figure


@credited(*WIND_SOURCES)
def plot_power_vs_wind(farms: dict[str, pd.DataFrame]) -> plt.Figure:
    """Metered output over capacity against the nominal hub-height wind, one panel per farm.

    `farms` is name -> `summary.farm_half_hours(...)`, as `summary.most_curtailed_farms` gives
    it. Half hours under an instruction are
    orange, the others teal; the dashed line is the idealised power curve of `summary.TURBINE`.
    """
    ncols = 2
    nrows = -(-len(farms) // ncols)
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(13, 4.3 * nrows), sharex=True, sharey=True,
        constrained_layout=True, squeeze=False,
    )
    speeds = pd.Series(np.linspace(0, 32, 321))
    curve = turbine.capacity_factor(speeds, summary.TURBINE)
    dots = {"s": 3, "linewidths": 0, "rasterized": True}
    for axis, (name, frame) in zip(axes.flat, farms.items()):
        load = frame.metered / frame.capacity
        free = ~frame.instructed
        axis.scatter(frame.hub_ws[free], load[free], color=TEAL, alpha=0.2, **dots)
        axis.scatter(frame.hub_ws[~free], load[~free], color=ORANGE, alpha=0.3, **dots)
        axis.plot(speeds, curve, color=INK_SECONDARY, lw=1.2, ls="--")
        instructed_share = frame.instructed.mean()
        titles(axis, name, f"{instructed_share:.0%} of half hours with a unit instructed down")
    for axis in axes.flat[len(farms):]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Wind at hub height, nominal [m/s]")
    for axis in axes[:, 0]:
        axis.set_ylabel("Metered output / capacity")
    axes[0, 0].set(xlim=(0, 32), ylim=(-0.05, 1.1))
    handles = [
        Line2D([], [], marker="o", ls="", color=TEAL, label="Not instructed"),
        Line2D([], [], marker="o", ls="", color=ORANGE, label="Under an instruction (BOALF)"),
        Line2D([], [], color=INK_SECONDARY, ls="--", label=summary.TURBINE.name),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=3)
    return figure
