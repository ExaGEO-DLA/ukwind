"""Matplotlib figures for the ensemble forecasts vs MIDAS (`aifs_vs_ifs.ipynb`).

Pure functions from the `ensemble` frames to a Figure, in the house style of `ukwind.style`. Every
system keeps one colour and marker in every figure: the three ensembles in colour, the
ERA5 and UKV references in grey (solid and dashed), MIDAS in black. Bias and errors are
forecast - MIDAS.

`raw` is `ens_midas.parquet` (member speeds per case) and `cases` is
`ensemble.add_case_scores(ensemble.common(raw))`.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ukwind.validation import ensemble
from ukwind import wind
from ukwind.style import (
    BIAS_CMAP, GRID, INK, INK_MUTED, INK_SECONDARY, ORANGE, REFERENCE_GREY, SPEED_UNIT, TEAL,
    VIOLET, bias_norm, credited, titles, uk_axis, zero_line,
)


SYSTEM_STYLES = {
    "ifs-ens": {"color": TEAL, "marker": "o"},
    "aifs-ens": {"color": ORANGE, "marker": "s"},
    "aifs-ens-v2": {"color": VIOLET, "marker": "D"},
    "era5": {"color": REFERENCE_GREY, "marker": "^", "linestyle": "-"},
    "ukv": {"color": REFERENCE_GREY, "marker": "v", "linestyle": "--"},
}
OBS_LABEL = "MIDAS (observed)"
LEAD_TICKS_H = range(0, 121, 24)
BOX_DIMS = ("lat", "lon")


def _label(system: str) -> str:
    return ensemble.SYSTEMS[system]


def _colour(system: str) -> str:
    return SYSTEM_STYLES[system]["color"]


def _line(axis: plt.Axes, x, y, system: str, markersize: float = 3.5, **kwargs) -> None:
    style = SYSTEM_STYLES[system]
    axis.plot(
        x, y, color=style["color"], marker=style["marker"], ms=markersize,
        linestyle=style.get("linestyle", "-"), lw=1.6, label=_label(system), **kwargs,
    )


def _ensembles(systems) -> list[str]:
    return [system for system in systems if system not in ensemble.REFERENCES]


def _references(systems) -> list[str]:
    return [system for system in systems if system in ensemble.REFERENCES]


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


@credited("ecmwf", "era5", "midas", "ukv")
def plot_case_timeseries(
    raw: pd.DataFrame,
    station_id: str,
    init_time,
    systems: list[str],
) -> plt.Figure:
    """One forecast at one station: every member, the ensemble mean, the references and MIDAS."""
    init_time = pd.Timestamp(init_time)
    case = raw[(raw.station_id == station_id) & (raw.init_time == init_time)]
    observed = case.drop_duplicates("timestamp").set_index("timestamp")["obs_speed_m_s"]
    observed = observed.sort_index()
    ensembles = _ensembles(systems)
    references = _references(systems)
    figure, axes = plt.subplots(
        len(ensembles), 1, figsize=(11, 2.7 * len(ensembles)),
        sharex=True, sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for axis, system in zip(axes, ensembles):
        forecast = case[case.system == system].set_index("timestamp").sort_index()
        members = forecast[_member_columns(forecast)]
        colour = _colour(system)
        for column in members:
            axis.plot(members.index, members[column], color=colour, lw=0.6, alpha=0.35)
        lowest = members.min(axis=1)
        highest = members.max(axis=1)
        axis.fill_between(members.index, lowest, highest, color=colour, alpha=0.12, lw=0)
        _line(axis, members.index, members.mean(axis=1), system, markersize=0)
        for reference in references:
            analysis = case[case.system == reference].set_index("timestamp")["m01"].sort_index()
            _line(axis, analysis.index, analysis, reference, markersize=0, alpha=0.9)
        axis.plot(
            observed.index, observed, color=INK, marker="o", ms=4, lw=1.2, label=OBS_LABEL,
            zorder=5,
        )
        axis.set_ylabel(f"Speed [{SPEED_UNIT}]")
        axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    site = case.iloc[0]
    station = f"{str(site.station_name).title()} ({site.height:.0f} m)"
    titles(
        axes[0],
        f"{station}, forecast from {init_time:%d %b %Y %H} UTC",
        "Thin lines: the 10 members; band: their range; thick line: ensemble mean. "
        "Every 6 h, the verified times.",
    )
    axes[-1].set_xlabel("Valid time (UTC)")
    return figure


def _station_mean(raw: pd.DataFrame, system: str) -> pd.DataFrame:
    """Per run and valid time: the ensemble mean and the observation, averaged over stations."""
    rows = raw[raw.system == system]
    rows = rows.assign(forecast=rows[_member_columns(rows)].mean(axis=1))
    by_time = rows.groupby(["init_time", "timestamp"])
    return by_time[["forecast", "obs_speed_m_s"]].mean().reset_index()


def _spaced(times, gap_days: int) -> list:
    """The earliest time, then each next time at least `gap_days` after the last one kept."""
    gap = pd.Timedelta(days=gap_days)
    kept = []
    for time in sorted(pd.to_datetime(times)):
        if not kept or time - kept[-1] >= gap:
            kept.append(time)
    return kept


@credited("ecmwf", "era5", "midas", "ukv")
def plot_period_timeseries(raw: pd.DataFrame, systems: list[str], gap_days: int = 5) -> plt.Figure:
    """The whole period: station-mean observed wind against the forecasts, run by run.

    Forecasts run 5 days, so only runs at least `gap_days` apart are drawn: they then tile
    the period instead of overlapping. Each segment is one run, from +6 h (left end) to +120 h
    (right end).
    """
    ensembles = _ensembles(systems)
    references = _references(systems)
    figure, axes = plt.subplots(
        len(ensembles), 1, figsize=(14, 2.8 * len(ensembles)),
        sharex=True, sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    observed = _station_mean(raw, ensembles[0]).groupby("timestamp")["obs_speed_m_s"].mean()
    for axis, system in zip(axes, ensembles):
        axis.plot(observed.index, observed, color=INK, lw=1.0, label=OBS_LABEL, zorder=5)
        for reference in references:
            analysis = _station_mean(raw, reference).groupby("timestamp")["forecast"].mean()
            axis.plot(
                analysis.index, analysis, color=_colour(reference),
                ls=SYSTEM_STYLES[reference]["linestyle"], lw=0.9,
                label=_label(reference), alpha=0.8,
            )
        runs = _station_mean(raw, system)
        runs = runs[runs.init_time.isin(_spaced(runs.init_time.unique(), gap_days))]
        colour = _colour(system)
        for index, (_, run) in enumerate(runs.groupby("init_time")):
            label = f"{_label(system)}, ensemble mean" if index == 0 else None
            axis.plot(run.timestamp, run.forecast, color=colour, lw=1.6, label=label)
            first_time = run.timestamp.iloc[0]
            first_value = run.forecast.iloc[0]
            axis.plot(first_time, first_value, color=colour, marker="|", ms=8)
        axis.set_ylabel(f"Mean speed [{SPEED_UNIT}]")
        axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    titles(
        axes[0],
        "UK station-mean 10 m wind, Jul–Dec 2025",
        f"Each coloured segment is one 5-day forecast (tick = +6 h), one run every {gap_days} "
        "days. Mean over the stations verified at each time.",
    )
    return figure


@credited("ecmwf", "era5", "midas", "ukv")
def plot_headline_scores(boot: dict[str, pd.DataFrame], systems: list[str]) -> plt.Figure:
    """Point value and 90 % interval per system, one panel per score.

    `boot` maps a score to its `ensemble.bootstrap` table.
    """
    figure, axes = plt.subplots(
        1, len(boot), figsize=(4.4 * len(boot), 0.55 * len(systems) + 1.6),
        sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    positions = np.arange(len(systems))[::-1]
    n_references = len(_references(systems))
    for axis, (score, table) in zip(axes, boot.items()):
        for position, system in zip(positions, systems):
            if system not in table.index or not np.isfinite(table.loc[system, score]):
                continue
            row = table.loc[system]
            style = SYSTEM_STYLES[system]
            colour = style["color"]
            is_reference = system in ensemble.REFERENCES
            axis.plot(
                [row["low"], row["high"]], [position, position],
                color=colour, lw=2.5, alpha=0.5, solid_capstyle="round",
            )
            axis.plot(
                row[score], position, marker=style["marker"], ms=8, color=colour,
                mfc="white" if is_reference else colour, mew=1.6,
            )
            axis.annotate(
                f"{row[score]:.1f}", (row["high"], position), xytext=(5, 0),
                textcoords="offset points", va="center", fontsize=8, color=INK_SECONDARY,
            )
        if score.startswith("bias"):
            zero_line(axis, vertical=True)
        if n_references:
            axis.axhspan(-0.5, n_references - 0.5, color=GRID, alpha=0.35, lw=0, zorder=0)
        axis.set_title(score, fontsize=11, pad=8)
        axis.grid(axis="y", visible=False)
        axis.margins(x=0.18)
    axes[0].set_yticks(positions, [_label(system) for system in systems])
    _figure_title(figure, "10 m wind against MIDAS, same cases (90 % intervals over start dates)")
    return figure


@credited("ecmwf", "era5", "midas", "ukv")
def plot_scores_by_lead(by_lead: dict[str, pd.DataFrame], systems: list[str]) -> plt.Figure:
    """One panel per score against lead time, with 90 % bands for the ensembles."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, constrained_layout=True)
    for axis, (score, table) in zip(axes.flat, by_lead.items()):
        for system in systems:
            leads = table.xs(system, level="system")
            if not np.isfinite(leads[score]).any():
                continue
            _line(axis, leads.index, leads[score], system, markersize=3)
            if system not in ensemble.REFERENCES:
                axis.fill_between(
                    leads.index, leads["low"], leads["high"],
                    color=_colour(system), alpha=0.12, lw=0,
                )
        axis.set_title(score, fontsize=11, pad=8)
        if score.startswith("bias"):
            zero_line(axis)
        if score == "spread / RMSE":
            axis.axhline(1, color=INK_SECONDARY, lw=0.9, ls=":")
            axis.annotate(
                "reliable", (axis.get_xlim()[0], 1), xytext=(4, -12),
                textcoords="offset points", fontsize=8, color=INK_SECONDARY,
            )
    for axis in axes[1]:
        _lead_axis(axis)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=len(labels))
    _figure_title(figure, "Scores by lead time (references: the same valid times)")
    return figure


@credited("ecmwf", "era5", "midas", "ukv")
def plot_difference_by_lead(
    by_lead: pd.DataFrame,
    systems: list[str],
    reference: str = "ifs-ens",
    score: str = "CRPS %",
) -> plt.Figure:
    """Paired difference from `reference` by lead time, with its 90 % interval."""
    figure, axis = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    for system in _ensembles(systems):
        if system == reference:
            continue
        leads = by_lead.xs(system, level="system")
        _line(axis, leads.index, leads[f"minus {reference}"], system, markersize=3)
        axis.fill_between(
            leads.index, leads["diff low"], leads["diff high"],
            color=_colour(system), alpha=0.15, lw=0,
        )
    zero_line(axis)
    _lead_axis(axis)
    axis.set_ylabel(f"{score} difference [points]")
    axis.legend(fontsize=8)
    titles(
        axis,
        f"{score} minus {_label(reference)}",
        f"Above zero: worse than {_label(reference)}. Bands: paired 90 % intervals.",
    )
    return figure


@credited("ecmwf", "era5", "midas", "ukv")
def plot_pit_histograms(cases: pd.DataFrame, systems: list[str], n_bins: int = 10) -> plt.Figure:
    """Randomised PIT histogram per ensemble; flat (1 / n_bins per bin) is calibrated.

    It replaces the rank histogram: the same information, in bins that do not depend on the
    member count. The annotation keeps the rank histogram's end bars as "outside all members".
    """
    ensembles = _ensembles(systems)
    figure, axes = plt.subplots(
        1, len(ensembles), figsize=(4.4 * len(ensembles), 3.6),
        sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for axis, system in zip(axes, ensembles):
        histogram = ensemble.pit_histogram(cases[cases.system == system], n_bins)
        axis.bar(histogram.index, histogram.values, color=_colour(system), width=0.9 / n_bins)
        axis.axhline(1 / n_bins, color=INK_SECONDARY, ls=":", lw=1)
        axis.set_title(_label(system), fontsize=11, pad=8)
        outer_bins = histogram.iloc[0] + histogram.iloc[-1]
        note = (
            f"outer two bins: {outer_bins:.0%} (calibrated {2 / n_bins:.0%})\n"
            f"reliability index {ensemble.reliability_index(histogram):.2f}"
        )
        axis.text(
            0.5, 0.97, note, transform=axis.transAxes, ha="center", va="top",
            fontsize=8, color=INK_SECONDARY,
        )
        axis.set_xlim(0, 1)
        axis.set_xlabel("PIT")
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("Fraction of cases")
    return figure


@credited("ecmwf", "era5", "midas", "ukv")
def plot_spread_skill(cases: pd.DataFrame, systems: list[str], n_bins: int = 10) -> plt.Figure:
    """RMSE of the ensemble mean against ensemble spread, in bins of spread.

    A reliable ensemble lies on the diagonal.
    """
    figure, axis = plt.subplots(figsize=(6.2, 5.6), constrained_layout=True)
    top = 0.0
    for system in _ensembles(systems):
        rows = cases[cases.system == system]
        n_members = rows["n_members"].iloc[0]
        spread = np.sqrt(rows["variance"] * (n_members + 1) / n_members)
        bins = pd.qcut(spread, n_bins, duplicates="drop")
        squares = pd.DataFrame({"spread2": spread ** 2, "error2": rows["error"] ** 2})
        binned = squares.groupby(bins, observed=True).mean()
        binned_spread = np.sqrt(binned["spread2"])
        binned_rmse = np.sqrt(binned["error2"])
        _line(axis, binned_spread, binned_rmse, system, markersize=5)
        top = max(top, binned_spread.max(), binned_rmse.max())
    limit = top * 1.05
    axis.plot([0, limit], [0, limit], color=INK_SECONDARY, lw=0.9, ls=":")
    axis.set_xlim(0, limit)
    axis.set_ylim(0, limit)
    axis.set_xlabel(f"Ensemble spread [{SPEED_UNIT}]")
    axis.set_ylabel(f"RMSE of the ensemble mean [{SPEED_UNIT}]")
    axis.legend(fontsize=8, loc="upper left")
    titles(
        axis,
        "Spread vs error",
        f"{n_bins} equal-count bins of spread. Above the diagonal: over-confident.",
    )
    return figure


@credited("ecmwf", "era5", "midas", "ukv")
def plot_bias_by_speed(
    cases: pd.DataFrame,
    systems: list[str],
    bins: np.ndarray | None = None,
) -> plt.Figure:
    """Mean error binned by the observed speed (left) and by the forecast's own speed (right)."""
    bins = np.arange(0, 17, 1.0) if bins is None else bins
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, constrained_layout=True)
    panels = [
        (axes[0], "obs_speed_m_s", "Observed speed"),
        (axes[1], "mean", "Forecast speed (ensemble mean)"),
    ]
    for axis, speed_column, xlabel in panels:
        for system in systems:
            rows = cases[cases.system == system]
            speed_bin = pd.cut(rows[speed_column], bins)
            binned = rows.groupby(speed_bin, observed=True)["error"].agg(["mean", "size"])
            binned = binned[binned["size"] >= 100]
            centres = [interval.mid for interval in binned.index]
            _line(axis, centres, binned["mean"], system, markersize=3)
        zero_line(axis)
        axis.set_xlabel(f"{xlabel} [{SPEED_UNIT}]")
    axes[0].set_ylabel(f"Mean error, forecast − MIDAS [{SPEED_UNIT}]")
    axes[0].legend(fontsize=8)
    titles(
        axes[0],
        "By observed speed",
        "Any imperfect model looks too slow in gales here (regression to the mean).",
    )
    titles(axes[1], "By forecast speed", "What a user of the forecast sees. Bins with ≥ 100 cases.")
    return figure


def _station_frame(
    cases: pd.DataFrame,
    sites: pd.DataFrame,
    system: str,
    column: str,
) -> pd.DataFrame:
    """One score per station for `system`, joined to the station positions."""
    by_station = ensemble.scores(cases[cases.system == system], by=["station_id"])
    return by_station.xs(system, level="system")[[column]].join(sites)


@credited("ecmwf", "era5", "midas", "ukv")
def plot_station_maps(
    cases: pd.DataFrame,
    sites: pd.DataFrame,
    systems: list[str],
    score: str = "bias %",
    reference: str | None = None,
    limit: float | None = None,
) -> plt.Figure:
    """UK maps of a per-station score, one per system on one colour scale (or minus `reference`)."""
    frames = {}
    for system in systems:
        stations = _station_frame(cases, sites, system, score)
        if reference:
            reference_stations = _station_frame(cases, sites, reference, score)
            stations[score] = stations[score] - reference_stations[score]
        frames[system] = stations
    values = pd.concat([stations[score] for stations in frames.values()])
    norm = bias_norm(values) if limit is None else plt.Normalize(-limit, limit)
    columns = min(len(systems), 4)
    rows = int(np.ceil(len(systems) / columns))
    figure = plt.figure(figsize=(4.6 * columns + 1, 5.4 * rows), constrained_layout=True)
    axes = []
    for index, (system, stations) in enumerate(frames.items(), start=1):
        axis = uk_axis(figure, rows, columns, index)
        points = axis.scatter(
            stations.longitude, stations.latitude, c=stations[score],
            cmap=BIAS_CMAP, norm=norm, s=22,
            edgecolor=INK_MUTED, linewidth=0.3, transform=axis.projection, zorder=3,
        )
        subtitle = None
        if reference:
            subtitle = f"better at {(stations[score] < 0).mean():.0%} of stations"
        titles(axis, _label(system), subtitle)
        axes.append(axis)
    label = f"{score} (forecast − MIDAS)"
    if reference:
        label = f"{score}, minus {_label(reference)}"
    figure.colorbar(points, ax=axes, shrink=0.6, label=label, extend="both")
    return figure


@credited("ecmwf", "era5", "midas", "ukv")
def plot_bias_by_hour_and_month(cases: pd.DataFrame, systems: list[str]) -> plt.Figure:
    """Bias % by valid hour (UTC) and by month of the start date."""
    valid_time = cases.init_time + pd.to_timedelta(cases.lead_h, unit="h")
    frame = cases.assign(
        valid_hour=valid_time.dt.hour,
        month=cases.init_time.dt.strftime("%Y-%m"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True, constrained_layout=True)
    panels = [
        (axes[0], "valid_hour", "Valid hour [UTC]"),
        (axes[1], "month", "Month of the start date"),
    ]
    for axis, period, xlabel in panels:
        bias = ensemble.scores(frame, by=[period])["bias %"].unstack("system")
        for system in systems:
            _line(axis, bias.index.astype(str), bias[system], system, markersize=4)
        zero_line(axis)
        axis.set_xlabel(xlabel)
    axes[0].set_ylabel("Bias [% of observed wind]")
    axes[0].legend(fontsize=8)
    titles(axes[0], "Through the day")
    titles(axes[1], "Through the season")
    return figure


def _speed_10m(run):
    return wind.speed(run["10u"], run["10v"])


def _box_mean(field, weights):
    """Area-weighted mean over the UK box."""
    return field.weighted(weights).mean(BOX_DIMS)


def _box_rms(field, weights):
    return np.sqrt(_box_mean(field ** 2, weights))


@credited("ecmwf", "era5")
def plot_fill_sensitivity(true_run, filled_run) -> plt.Figure:
    """RMS change in 10 m speed from filling the inputs, against the ensemble spread (UK box)."""
    weights = np.cos(np.deg2rad(true_run.lat))
    true_speed = _speed_10m(true_run)
    filled_speed = _speed_10m(filled_run)
    member_difference = _box_rms(filled_speed - true_speed, weights).mean("member")
    mean_difference = _box_rms(filled_speed.mean("member") - true_speed.mean("member"), weights)
    spread = np.sqrt(_box_mean(true_speed.var("member", ddof=1), weights))
    lead = true_run.lead_h.values
    figure, axis = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    axis.plot(lead, spread, color=INK, marker="o", ms=4, label="ensemble spread (true inputs)")
    axis.plot(
        lead, member_difference, color=VIOLET, marker="D", ms=4,
        label="same member, filled − true inputs",
    )
    axis.plot(
        lead, mean_difference, color=VIOLET, ls="--", label="ensemble mean, filled − true inputs",
    )
    _lead_axis(axis)
    axis.set_ylabel(f"RMS over the UK box [{SPEED_UNIT}]")
    axis.legend(fontsize=8)
    init = pd.Timestamp(true_run.time.values[0]) - pd.Timedelta(hours=int(lead[0]))
    titles(
        axis,
        f"AIFS ENS v2 with filled inputs, init {init:%Y-%m-%d %H} UTC",
        "Filling matters if the purple lines approach the black one.",
    )
    return figure


@credited("ecmwf", "era5", "midas", "repd", "neso")
def plot_gaps(
    gaps: pd.DataFrame,
    systems: list[str],
    title: str,
    reference: str = "ifs-ens",
) -> plt.Figure:
    """Paired CRPS % difference from `reference`, with its 90 % interval, per row of each panel
    (`ensemble_summary.gap_by_group` or `aggregation_gaps`), one marker per system.
    """
    panels = list(dict.fromkeys(gaps.index.get_level_values("panel")))
    shown = [system for system in _ensembles(systems) if system != reference]
    rows_per_panel = [gaps.loc[panel].index.get_level_values("row").nunique() for panel in panels]
    figure, axes = plt.subplots(
        len(panels), 1, figsize=(9, 1.4 + 0.42 * sum(rows_per_panel) + 0.3 * len(panels)),
        sharex=True, constrained_layout=True, height_ratios=rows_per_panel,
    )
    axes = np.atleast_1d(axes)
    offsets = np.linspace(-0.15, 0.15, len(shown))
    for axis, panel in zip(axes, panels):
        rows = list(dict.fromkeys(gaps.loc[panel].index.get_level_values("row")))
        positions = np.arange(len(rows))[::-1]
        for offset, system in zip(offsets, shown):
            values = gaps.loc[panel].xs(system, level="system").reindex(rows)
            style = SYSTEM_STYLES[system]
            axis.hlines(
                positions + offset, values["diff low"], values["diff high"],
                color=style["color"], lw=2.5, alpha=0.5,
            )
            axis.plot(
                values["minus reference"], positions + offset, marker=style["marker"], ms=6,
                ls="none", color=style["color"], label=_label(system),
            )
        zero_line(axis, vertical=True)
        axis.set_yticks(positions, rows)
        axis.grid(axis="y", visible=False)
        axis.set_title(panel, fontsize=10, loc="left", pad=6)
    axes[-1].set_xlabel(f"CRPS % minus {_label(reference)} [points]   (left of zero: AIFS better)")
    axes[0].legend(fontsize=8, loc="upper right")
    _figure_title(figure, title)
    return figure
