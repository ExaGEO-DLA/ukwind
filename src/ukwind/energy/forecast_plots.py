"""Matplotlib figures for the ensemble power forecasts against Elexon (`power_forecast.ipynb`).

Pure functions from the frames of `ukwind.energy.forecast_summary` to a Figure, in the house style
of `ukwind.style`, with the system colours and markers of the 10 m verification
(`ukwind.validation.ensemble_plots`). Values are the capacity factor of the sum over the scored
units; bias and errors are forecast - metered.

`members` is `forecast_summary.fleet_members(...)` and `cases` is `forecast_summary.cases(...)`.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ukwind.energy import forecast_summary
from ukwind.style import GRID, INK, INK_SECONDARY, credited, titles, zero_line
from ukwind.validation import ensemble
from ukwind.validation.ensemble_plots import LEAD_TICKS_H, SYSTEM_STYLES


CREDITS = ("ecmwf", "aifs", "era5", "elexon", "neso", "twp")
METERED_LABEL = "Elexon (metered)"
REFERENCE = forecast_summary.REFERENCE
# The tables of `forecast_summary` label their systems; the styles are keyed by system id
SYSTEM_OF_LABEL = {label: system for system, label in forecast_summary.LABELS.items()}


def _label(system: str) -> str:
    return forecast_summary.LABELS[system]


def _style(system: str) -> dict:
    return SYSTEM_STYLES[system]


def _member_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column for column in frame.columns
        if column.startswith("m") and column[1:].isdigit() and frame[column].notna().any()
    ]


def _figure_title(figure: plt.Figure, title: str) -> None:
    figure.suptitle(title, fontsize=13, fontweight="bold", color=INK, x=0.01, ha="left")


def _lead_axis(axis: plt.Axes) -> None:
    axis.set_xlabel("Lead time [h]")
    axis.set_xticks(LEAD_TICKS_H)


def _ensembles(systems) -> list[str]:
    """The forecast systems among `systems`, in the order of `forecast_summary.LABELS`."""
    present = set(systems)
    return [system for system in forecast_summary.LABELS if system in present - {REFERENCE}]


@credited(*CREDITS)
def plot_fleet_case(members: pd.DataFrame, init_time: pd.Timestamp) -> plt.Figure:
    """One start date: every member's fleet capacity factor, per system, against metered and
    ERA5.
    """
    run = members[members.init_time == init_time]
    systems = _ensembles(run.system.unique())
    figure, axes = plt.subplots(
        1, len(systems), figsize=(4.6 * len(systems), 4), sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    metered = run[run.system == REFERENCE].sort_values("lead_h")
    for axis, system in zip(axes, systems):
        forecast = run[run.system == system].sort_values("lead_h")
        colour = _style(system)["color"]
        columns = _member_columns(forecast)
        axis.plot(forecast.lead_h, forecast[columns], color=colour, lw=0.7, alpha=0.35)
        axis.plot(
            forecast.lead_h, forecast[columns].mean(axis=1), color=colour, lw=2,
            label="ensemble mean",
        )
        axis.plot(
            metered.lead_h, metered.m01, color=_style(REFERENCE)["color"], lw=1.4, ls="--",
            label=_label(REFERENCE),
        )
        axis.plot(metered.lead_h, metered.obs_speed_m_s, color=INK, lw=1.8, label=METERED_LABEL)
        axis.set_title(_label(system), fontsize=11, pad=8)
        _lead_axis(axis)
    axes[0].set_ylabel("Fleet capacity factor")
    axes[0].legend(fontsize=8)
    _figure_title(figure, f"Fleet power forecast from {init_time:%Y-%m-%d %H} UTC (thin: members)")
    return figure


@credited(*CREDITS)
def plot_fleet_period(members: pd.DataFrame, max_lead_h: int = 48) -> plt.Figure:
    """The whole period at short range: each start's first `max_lead_h` hours of ensemble mean,
    which tile the period because starts are 2 days apart, against metered and ERA5.
    """
    systems = _ensembles(members.system.unique())
    short = members[members.lead_h <= max_lead_h]
    figure, axes = plt.subplots(
        len(systems), 1, figsize=(13, 2.6 * len(systems)), sharex=True, sharey=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    truth = short[short.system == REFERENCE].sort_values("time")
    for axis, system in zip(axes, systems):
        forecast = short[short.system == system]
        columns = _member_columns(forecast)
        mean = forecast[columns].mean(axis=1)
        axis.plot(truth.time, truth.obs_speed_m_s, ".", color=INK, ms=2.5, label=METERED_LABEL)
        for _, run in forecast.assign(mean=mean).groupby("init_time"):
            axis.plot(run.time, run["mean"], color=_style(system)["color"], lw=1.3)
        axis.plot([], [], color=_style(system)["color"], lw=1.3, label=_label(system))
        axis.set_ylabel("Fleet CF")
        axis.legend(loc="upper left", fontsize=8, ncol=2)
    _figure_title(
        figure, f"Fleet capacity factor, ensemble mean of the first {max_lead_h} h of each start",
    )
    return figure


@credited(*CREDITS)
def plot_headline_scores(boot: dict[str, pd.DataFrame], systems: list[str]) -> plt.Figure:
    """Point value and 90 % interval per system, one panel per score (`ensemble.bootstrap`)."""
    figure, axes = plt.subplots(
        1, len(boot), figsize=(4.4 * len(boot), 0.6 * len(systems) + 1.6),
        sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    positions = np.arange(len(systems))[::-1]
    for axis, (score, table) in zip(axes, boot.items()):
        for position, system in zip(positions, systems):
            if system not in table.index or not np.isfinite(table.loc[system, score]):
                continue
            row = table.loc[system]
            style = _style(system)
            is_reference = system == REFERENCE
            axis.plot(
                [row["low"], row["high"]], [position, position], color=style["color"], lw=2.5,
                alpha=0.5, solid_capstyle="round",
            )
            axis.plot(
                row[score], position, marker=style["marker"], ms=8, color=style["color"],
                mfc="white" if is_reference else style["color"], mew=1.6,
            )
            axis.annotate(
                f"{row[score]:.2f}", (row["high"], position), xytext=(5, 0),
                textcoords="offset points", va="center", fontsize=8, color=INK_SECONDARY,
            )
        if score.startswith("bias"):
            zero_line(axis, vertical=True)
        if score == "spread / RMSE":
            axis.axvline(1, color=INK_SECONDARY, lw=0.9, ls=":")
        if REFERENCE in systems:
            reference_position = positions[systems.index(REFERENCE)]
            axis.axhspan(
                reference_position - 0.5, reference_position + 0.5, color=GRID, alpha=0.35,
                lw=0, zorder=0,
            )
        axis.set_title(score, fontsize=11, pad=8)
        axis.grid(axis="y", visible=False)
        axis.margins(x=0.2)
    axes[0].set_yticks(positions, [_label(system) for system in systems])
    _figure_title(figure, "Fleet power against Elexon (90 % intervals over start dates)")
    return figure


@credited(*CREDITS)
def plot_scores_by_lead(by_lead: dict[str, pd.DataFrame], systems: list[str]) -> plt.Figure:
    """One panel per score against lead time, with 90 % bands for the ensembles."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, constrained_layout=True)
    for axis, (score, table) in zip(axes.flat, by_lead.items()):
        for system in systems:
            leads = table.xs(system, level="system")
            if not np.isfinite(leads[score]).any():
                continue
            style = _style(system)
            axis.plot(
                leads.index, leads[score], color=style["color"], marker=style["marker"], ms=3,
                ls=style.get("linestyle", "-"), lw=1.6, label=_label(system),
            )
            if system != REFERENCE:
                axis.fill_between(
                    leads.index, leads["low"], leads["high"], color=style["color"], alpha=0.12,
                    lw=0,
                )
        axis.set_title(score, fontsize=11, pad=8)
        if score.startswith("bias"):
            zero_line(axis)
        if score == "spread / RMSE":
            axis.axhline(1, color=INK_SECONDARY, lw=0.9, ls=":")
    for axis in axes[1]:
        _lead_axis(axis)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=len(labels))
    _figure_title(figure, "Fleet power scores by lead time (ERA5: the same valid times)")
    return figure


@credited(*CREDITS)
def plot_difference_by_lead(
    by_lead: pd.DataFrame,
    systems: list[str],
    reference: str = "ifs-ens",
    score: str = "CRPS %",
    scale: str = "Fleet",
) -> plt.Figure:
    """Paired difference from `reference` by lead time, with its 90 % interval; `scale` names
    what was scored in the title.
    """
    figure, axis = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    for system in _ensembles(systems):
        if system == reference:
            continue
        leads = by_lead.xs(system, level="system")
        style = _style(system)
        axis.plot(
            leads.index, leads[f"minus {reference}"], color=style["color"],
            marker=style["marker"], ms=3, lw=1.6, label=_label(system),
        )
        axis.fill_between(
            leads.index, leads["diff low"], leads["diff high"], color=style["color"], alpha=0.15,
            lw=0,
        )
    zero_line(axis)
    _lead_axis(axis)
    axis.set_ylabel(f"{score} difference [points]")
    axis.legend(fontsize=8)
    titles(
        axis,
        f"{scale} {score} minus {_label(reference)}",
        f"Above zero: worse than {_label(reference)}. Bands: paired 90 % intervals.",
    )
    return figure


@credited(*CREDITS)
def plot_pit_and_spread(cases: pd.DataFrame, systems: list[str], n_bins: int = 10) -> plt.Figure:
    """Randomised PIT histogram of the fleet per ensemble, and error against spread."""
    ensembles = _ensembles(systems)
    figure, axes = plt.subplots(
        1, len(ensembles) + 1, figsize=(4 * (len(ensembles) + 1), 3.8), constrained_layout=True,
    )
    for axis, system in zip(axes, ensembles):
        histogram = ensemble.pit_histogram(cases[cases.system == system], n_bins)
        axis.bar(
            histogram.index, histogram.to_numpy(), width=1 / n_bins * 0.9,
            color=_style(system)["color"], alpha=0.8,
        )
        axis.axhline(1 / n_bins, color=INK_SECONDARY, lw=0.9, ls=":")
        axis.set_xlabel("PIT")
        axis.set_title(_label(system), fontsize=10, pad=8)
    axes[0].set_ylabel("Share of cases")
    top = max(axis.get_ylim()[1] for axis in axes[:-1])
    for axis in axes[:-1]:
        axis.set_ylim(0, top)
    spread_axis = axes[-1]
    for system in ensembles:
        rows = cases[cases.system == system]
        spread = np.sqrt(rows.variance.to_numpy())
        bins = pd.qcut(spread, n_bins, duplicates="drop")
        error = rows.error.to_numpy()
        grouped = pd.DataFrame({"spread": spread, "squared": error ** 2, "bin": bins})
        means = grouped.groupby("bin", observed=True).agg(
            spread=("spread", "mean"), squared=("squared", "mean"),
        )
        style = _style(system)
        spread_axis.plot(
            means.spread, np.sqrt(means.squared), color=style["color"], marker=style["marker"],
            ms=4, lw=1.4, label=_label(system),
        )
    limit = spread_axis.get_xlim()[1]
    spread_axis.plot([0, limit], [0, limit], color=INK_SECONDARY, lw=0.9, ls=":")
    spread_axis.set_xlabel("Ensemble spread (CF)")
    spread_axis.set_ylabel("RMSE of the ensemble mean (CF)")
    spread_axis.set_title("Spread against error", fontsize=10, pad=8)
    spread_axis.legend(fontsize=8)
    _figure_title(figure, "Is the fleet spread right? (flat PIT and points on the diagonal)")
    return figure


@credited(*CREDITS)
def plot_aggregation(random_groups: pd.DataFrame, reference: str = "ifs-ens") -> plt.Figure:
    """Paired CRPS % difference from `reference` (90 % interval) against the number of units
    summed (`forecast_summary.random_aggregation`), with the score itself alongside.
    """
    label = _label(reference)
    figure, (gap_axis, score_axis) = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    systems = list(dict.fromkeys(random_groups.index.get_level_values("system")))
    for system_label in systems:
        system = SYSTEM_OF_LABEL[system_label]
        rows = random_groups.xs(system_label, level="system")
        sizes = rows.index.to_numpy()
        style = _style(system)
        score_axis.plot(
            sizes, rows["CRPS %"], color=style["color"], marker=style["marker"], ms=4, lw=1.6,
            ls=style.get("linestyle", "-"), label=system_label,
        )
        if system in (reference, REFERENCE):
            continue
        gap_axis.plot(
            sizes, rows[f"minus {label}"], color=style["color"], marker=style["marker"], ms=4,
            lw=1.6, label=system_label,
        )
        gap_axis.fill_between(
            sizes, rows["difference low"], rows["difference high"], color=style["color"],
            alpha=0.15, lw=0,
        )
    zero_line(gap_axis)
    for axis in (gap_axis, score_axis):
        axis.set_xscale("log", base=2)
        axis.set_xticks(sizes, [str(size) for size in sizes])
        axis.set_xlabel("Units summed (random groups from across GB)")
        axis.legend(fontsize=8)
    gap_axis.set_ylabel(f"CRPS % minus {label} [points]")
    score_axis.set_ylabel("CRPS % of the metered output")
    titles(
        gap_axis, f"Difference from {label}", "Below zero: better. Bands: paired 90 % intervals.",
    )
    titles(score_axis, "CRPS %", "Summing averages the local error away")
    _figure_title(figure, "From one unit to the fleet")
    return figure


# Panels of `plot_hub_speed`: hub-wind method, column of `forecast_wind.speed_vs_era5`, title
# and axis label
HUB_SPEED_PANELS = [
    ("levels", "p50 %", "Hub wind: levels", "Median speed, % against ERA5's"),
    ("10 m", "p50 %", "Hub wind: 10 m alone", "Median speed, % against ERA5's"),
    ("levels", "power bias %", "Power: levels, ERA5 curves", "Bias, % of metered output"),
]


@credited(*CREDITS)
def plot_hub_speed(wind: pd.DataFrame) -> plt.Figure:
    """Per group of units (`forecast_wind.speed_vs_era5`): the members' median hub speed
    against ERA5's at the same cases, with the levels and with the 10 m wind alone, and the
    power bias on the curves fitted to ERA5 (levels), with ERA5's own. One row per group, one
    marker per system.
    """
    groups = list(dict.fromkeys(wind.index.get_level_values("group")))
    units = wind.groupby(level="group")["units"].first()
    systems = list(dict.fromkeys(wind.index.get_level_values("system")))
    positions = np.arange(len(groups))[::-1]
    offsets = np.linspace(-0.24, 0.24, len(systems) + 1)
    figure, axes = plt.subplots(
        1, len(HUB_SPEED_PANELS), figsize=(13, 1.2 + 0.7 * len(groups)), sharey=True,
        constrained_layout=True,
    )
    for axis, (method, column, title, xlabel) in zip(axes, HUB_SPEED_PANELS):
        rows = wind.xs(method, level="method")
        for offset, label in zip(offsets, systems):
            values = rows.xs(label, level="system")[column].reindex(groups)
            style = _style(SYSTEM_OF_LABEL[label])
            axis.plot(
                values, positions + offset, ls="none", marker=style["marker"], ms=6,
                color=style["color"], label=label,
            )
        if column == "power bias %":
            era5 = rows.groupby(level="group")["ERA5 power bias %"].first().reindex(groups)
            style = _style(REFERENCE)
            axis.plot(
                era5, positions + offsets[-1], ls="none", marker=style["marker"], ms=6,
                color=style["color"], label=_label(REFERENCE),
            )
        zero_line(axis, vertical=True)
        axis.set_xlabel(xlabel)
        axis.grid(axis="y", visible=False)
        titles(axis, title)
    axes[0].set_yticks(positions, [f"{group} ({units[group]})" for group in groups])
    handles, labels = axes[-1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside right upper", fontsize=9)
    _figure_title(figure, "Forecast hub wind against ERA5's, by group of units")
    return figure
