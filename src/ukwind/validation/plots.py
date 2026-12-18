"""Matplotlib figures for ERA5 and MIDAS wind validation results.

Keep titles short and add a subtitle only for what the axes and legend don't show.
Bias is always ERA5 - MIDAS: red/positive means ERA5 is faster, teal/negative slower.
The `plot_model_*` figures compare several models (ERA5, UKV) on the same station-hours,
from a frame with `<prefix>_wind_speed_m_s` / `<prefix>_wind_direction` per model, such
as `ukv_matched.parquet`; bias is again model - MIDAS.
"""

from __future__ import annotations

from typing import Any

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LogNorm, Normalize

from ukwind.style import (
    AXIS, BIAS_CMAP, INK, INK_MUTED, INK_SECONDARY, MONTH_LABELS, ORANGE, SEA_CMAP,
    SEQUENTIAL_CMAP, SPEED_UNIT, TEAL, TEAL_RAMP,
    bias_norm, hour_axis, month_axis, styled, titles, uk_axis, uk_map, zero_line,
)
from ukwind.validation.summary import (
    MODELS, hourly_stations, model_scores, speed_error, station_summary,
)


BIAS_LABEL = f"Mean speed bias, ERA5 − MIDAS [{SPEED_UNIT}]"
ELEVATION_BIN_EDGES_M = [0, 50, 100, 200, 300, 500]
HIGHEST_ELEVATION_BIN_M = 600
DENSITY_BINS = 60
DENSITY_BLOCK_ROWS = 5_000_000
ALL_STATIONS_LINE = {
    "alpha": 0.45, "linestyle": "--", "marker": "o", "markersize": 4, "linewidth": 1.4,
}


def _era5_summary(results: pd.DataFrame) -> pd.DataFrame:
    """One row per station with ERA5's mean bias and RMSE as `bias_m_s` and `rmse_m_s`."""
    summary = station_summary(results, ("ERA5",))
    return summary.rename(columns={"ERA5_bias": "bias_m_s", "ERA5_rmse": "rmse_m_s"})


def _elevation_bins(heights: pd.Series) -> list[float]:
    """Elevation bin edges whose last bin reaches the highest station."""
    top = HIGHEST_ELEVATION_BIN_M
    if len(heights):
        top = max(float(heights.max()), HIGHEST_ELEVATION_BIN_M)
    return [*ELEVATION_BIN_EDGES_M, top]


def _figure_title(figure: plt.Figure, title: str) -> None:
    figure.suptitle(title, fontsize=13, fontweight="bold", color=INK)


def _worst(summary: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """The `top_n` largest-RMSE stations, ranked 1 = largest (for the map and the bar chart)."""
    worst = summary.dropna(subset=["rmse_m_s"]).nlargest(top_n, "rmse_m_s").reset_index(drop=True)
    return worst.assign(rank=np.arange(1, len(worst) + 1))


@styled
def plot_speed_density_scatter(
    results: pd.DataFrame,
    highlight_height_m: float | None = 500,
) -> plt.Figure:
    """Return a density plot of ERA5 versus MIDAS hourly speed.

    With `highlight_height_m`, hours from stations above that elevation are outlined.
    """
    frame = results[["obs_wind_speed_m_s", "era5_wind_speed_m_s"]].dropna()
    figure, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    if not frame.empty:
        limit = float(max(frame["obs_wind_speed_m_s"].max(), frame["era5_wind_speed_m_s"].max()))
        edges = np.linspace(0, limit, DENSITY_BINS + 1)
        counts = _binned_counts(
            frame["obs_wind_speed_m_s"].to_numpy(), frame["era5_wind_speed_m_s"].to_numpy(), edges,
        )
        del frame
        occupied = np.ma.masked_equal(counts, 0)
        squares = axis.pcolormesh(
            edges, edges, occupied.T, norm=LogNorm(), cmap=SEQUENTIAL_CMAP, rasterized=True,
        )
        figure.colorbar(squares, ax=axis, label="Station-hours (log scale)", shrink=0.8)
        _one_to_one(axis, limit)
        if highlight_height_m is not None and "height" in results:
            _outline_high_stations(axis, results, highlight_height_m, limit)
        axis.set_xlim(0, limit)
        axis.set_ylim(0, limit)
        axis.set_aspect("equal")
        axis.legend(loc="upper left")
    axis.set_xlabel(f"MIDAS observed wind speed [{SPEED_UNIT}]")
    axis.set_ylabel(f"ERA5 wind speed [{SPEED_UNIT}]")
    titles(axis, "ERA5 vs MIDAS hourly wind speed")
    return figure


def _binned_counts(observed: np.ndarray, model: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Pairs per square bin, `counts[observed bin, model bin]`.

    Counted a block of rows at a time, so the memory used does not grow with the number of rows.
    """
    counts = np.zeros((len(edges) - 1, len(edges) - 1))
    for start in range(0, len(observed), DENSITY_BLOCK_ROWS):
        block = slice(start, start + DENSITY_BLOCK_ROWS)
        block_counts, _, _ = np.histogram2d(observed[block], model[block], bins=[edges, edges])
        counts += block_counts
    return counts


def _one_to_one(axis: plt.Axes, limit: float) -> None:
    axis.plot([0, limit], [0, limit], color=INK_SECONDARY, linestyle="--", linewidth=1, label="1:1")


def _outline_high_stations(
    axis: plt.Axes,
    results: pd.DataFrame,
    min_height_m: float,
    limit: float,
) -> None:
    # Outline where hours from high stations fall, instead of filtering them out: ERA5's smoothed
    # orography puts summits far too low, so MIDAS reads far stronger winds there than ERA5.
    high = results["height"] > min_height_m
    frame = results.loc[high, ["obs_wind_speed_m_s", "era5_wind_speed_m_s", "src_id"]].dropna()
    if frame.empty:
        return
    edges = np.linspace(0, limit, 56)
    counts, _, _ = np.histogram2d(
        frame["obs_wind_speed_m_s"], frame["era5_wind_speed_m_s"], bins=[edges, edges],
    )
    step = edges[1] - edges[0]
    centres = np.concatenate([[-0.5 * step], 0.5 * (edges[:-1] + edges[1:]), [limit + 0.5 * step]])
    # Zero padding closes the outline along the axes.
    axis.contour(centres, centres, np.pad(counts.T, 1), levels=[10], colors=ORANGE, linewidths=2)
    stations = frame["src_id"].nunique()
    label = f"Stations above {min_height_m:g} m ({stations})"
    axis.plot([], [], color=ORANGE, linewidth=2, label=label)


@styled
def plot_speed_qq(results: pd.DataFrame, n_quantiles: int = 1000) -> plt.Figure:
    """Return a Q-Q plot of the ERA5 and MIDAS speed distributions, with key percentiles marked."""
    observed = results["obs_wind_speed_m_s"].dropna().to_numpy()
    model = results["era5_wind_speed_m_s"].dropna().to_numpy()
    figure, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    if len(observed) and len(model):
        levels = np.linspace(0, 1, n_quantiles)
        observed_q = np.quantile(observed, levels)
        model_q = np.quantile(model, levels)
        limit = float(max(observed_q.max(), model_q.max()))
        _one_to_one(axis, limit)
        axis.plot(observed_q, model_q, color=TEAL, linewidth=2, label="Percentiles")
        marks = np.array([50, 90, 99, 99.9])
        mark_obs = np.percentile(observed, marks)
        mark_model = np.percentile(model, marks)
        axis.scatter(
            mark_obs, mark_model, s=40, color=TEAL, edgecolor="white", linewidth=1.5, zorder=3,
        )
        for mark, x, y in zip(marks, mark_obs, mark_model):
            axis.annotate(
                f"{mark:g}th: MIDAS {x:.1f}, ERA5 {y:.1f}", (x, y), xytext=(8, -12),
                textcoords="offset points", fontsize=8, color=INK_SECONDARY,
            )
        axis.set_xlim(0, limit)
        axis.set_ylim(0, limit)
        axis.set_aspect("equal")
        axis.legend(loc="upper left")
    axis.set_xlabel(f"MIDAS wind speed percentile [{SPEED_UNIT}]")
    axis.set_ylabel(f"ERA5 wind speed percentile [{SPEED_UNIT}]")
    titles(axis, "Do ERA5 and MIDAS have the same speed distribution?")
    return figure


@styled
def plot_station_bias_map(results: pd.DataFrame) -> plt.Figure:
    """Return a UK map of mean ERA5-minus-MIDAS speed bias per station."""
    summary = _era5_summary(results).dropna(subset=["latitude", "longitude", "bias_m_s"])
    faster = float((summary["bias_m_s"] > 0).mean()) if len(summary) else 0.0
    figure, axis = uk_map(
        f"ERA5 is faster than MIDAS at {faster:.0%} of stations",
        f"Median station bias {summary['bias_m_s'].median():+.1f} {SPEED_UNIT}",
    )
    scatter = axis.scatter(
        summary["longitude"], summary["latitude"], c=summary["bias_m_s"],
        cmap=BIAS_CMAP, norm=bias_norm(summary["bias_m_s"]), s=24,
        edgecolor="white", linewidth=0.4, transform=axis.projection, zorder=3,
    )
    figure.colorbar(scatter, ax=axis, label=BIAS_LABEL, shrink=0.7, extend="both")
    return figure


@styled
def plot_station_rmse_map(results: pd.DataFrame) -> plt.Figure:
    """Return a UK map of station speed RMSE."""
    summary = _era5_summary(results).dropna(subset=["latitude", "longitude", "rmse_m_s"])
    figure, axis = uk_map(
        f"Median station RMSE: {summary['rmse_m_s'].median():.1f} {SPEED_UNIT}",
    )
    vmax = max(float(np.percentile(summary["rmse_m_s"], 98)), 1e-9) if len(summary) else 1.0
    scatter = axis.scatter(
        summary["longitude"], summary["latitude"], c=summary["rmse_m_s"],
        cmap=SEQUENTIAL_CMAP, norm=Normalize(vmin=0, vmax=vmax), s=24,
        edgecolor="white", linewidth=0.4, transform=axis.projection, zorder=3,
    )
    figure.colorbar(scatter, ax=axis, label=f"Speed RMSE [{SPEED_UNIT}]", shrink=0.7, extend="max")
    return figure


@styled
def plot_station_error_map(results: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    """Return a UK map of all stations with the largest-RMSE stations numbered by rank."""
    summary = _era5_summary(results).dropna(subset=["latitude", "longitude", "rmse_m_s"])
    worst = _worst(summary, top_n)
    figure, axis = uk_map(
        f"Where the {len(worst)} largest errors are",
        "Numbered by RMSE rank, as in the bar chart",
    )
    axis.scatter(
        summary["longitude"], summary["latitude"], s=8, color=AXIS,
        label="Other stations", transform=axis.projection, zorder=2,
    )
    axis.scatter(
        worst["longitude"], worst["latitude"], s=60, color=ORANGE, edgecolor="white", linewidth=1.5,
        label=f"Top {len(worst)} RMSE", transform=axis.projection, zorder=3,
    )
    halo = [patheffects.withStroke(linewidth=3, foreground="white")]
    for row in worst.itertuples():
        axis.annotate(
            str(row.rank), (row.longitude, row.latitude), xytext=(5, 4), textcoords="offset points",
            fontsize=8, fontweight="bold", color=INK, path_effects=halo, zorder=4,
        )
    axis.legend(loc="upper left")
    return figure


@styled
def plot_worst_stations(results: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    """Return a ranked bar chart of the largest-RMSE stations, with name, elevation and bias."""
    worst = _worst(_era5_summary(results), top_n).iloc[::-1]
    labels = [_ranked_station_label(row) for row in worst.itertuples()]
    figure, axis = plt.subplots(figsize=(9, max(5, len(worst) * 0.35)), constrained_layout=True)
    axis.barh(labels, worst["rmse_m_s"], color=TEAL, height=0.7)
    for y, row in enumerate(worst.itertuples()):
        axis.text(
            row.rmse_m_s, y, f"  {row.rmse_m_s:.1f}  (bias {row.bias_m_s:+.1f})",
            va="center", fontsize=8, color=INK_SECONDARY,
        )
    axis.set_xlim(0, float(worst["rmse_m_s"].max()) * 1.3 if len(worst) else 1)
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)
    axis.set_xlabel(f"Wind-speed RMSE [{SPEED_UNIT}]")
    titles(axis, f"The {len(worst)} stations where ERA5 and MIDAS differ most")
    return figure


def _ranked_station_label(row: Any) -> str:
    label = f"{row.rank}. {row.station_name}"
    if pd.notna(row.height):
        label += f" ({row.height:.0f} m)"
    return label


def _binned_scatter(
    axis: plt.Axes,
    x: pd.Series,
    y: pd.Series,
    bins: list[float],
    show_counts: bool = False,
) -> None:
    """Station dots plus the median and middle 50% of `y` in each `x` bin."""
    axis.scatter(x, y, s=12, color=TEAL, alpha=0.35, linewidth=0, label="Station")
    grouped = y.groupby(pd.cut(x, bins=bins, include_lowest=True), observed=True)
    stats = grouped.quantile([0.25, 0.5, 0.75]).unstack()
    counts = grouped.count()
    centres = [interval.mid for interval in stats.index]
    axis.fill_between(
        centres, stats[0.25], stats[0.75],
        color=ORANGE, alpha=0.18, linewidth=0, label="Middle 50% of stations",
    )
    axis.plot(
        centres, stats[0.5],
        color=ORANGE, marker="o", markersize=6, linewidth=2, label="Median per bin",
    )
    if show_counts:
        for centre, median, count in zip(centres, stats[0.5], counts):
            axis.annotate(f"n={count}", (centre, median), xytext=(0, 8), textcoords="offset points",
                          ha="center", fontsize=8, color=INK_SECONDARY)
    zero_line(axis)
    axis.legend(loc="best")


@styled
def plot_bias_vs_elevation(results: pd.DataFrame) -> plt.Figure:
    """Return station mean bias versus station elevation."""
    summary = _era5_summary(results).dropna(subset=["height", "bias_m_s"])
    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    bins = _elevation_bins(summary["height"])
    _binned_scatter(axis, summary["height"], summary["bias_m_s"], bins)
    axis.set_xlabel("Station elevation [m]")
    axis.set_ylabel(BIAS_LABEL)
    titles(axis, "Bias vs station elevation")
    return figure


@styled
def plot_bias_vs_distance_to_coast(results: pd.DataFrame) -> plt.Figure:
    """Return station mean bias versus distance to coast."""
    if "distance_to_coast" not in results:
        raise ValueError("Results do not contain distance_to_coast")
    stations = results.groupby("src_id", observed=True)
    summary = pd.DataFrame({
        "distance_to_coast": stations["distance_to_coast"].first(),
        "bias_m_s": speed_error(results, "ERA5").groupby(results["src_id"], observed=True).mean(),
    }).dropna()
    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    if summary.empty:
        axis.text(0.5, 0.5, "No station distance-to-coast data available",
                  ha="center", va="center", transform=axis.transAxes, color=INK_SECONDARY)
    else:
        top = max(float(summary["distance_to_coast"].max()), 150)
        bins = [0, 5, 10, 25, 50, 100, top]
        _binned_scatter(axis, summary["distance_to_coast"], summary["bias_m_s"], bins)
    axis.set_xlabel("Distance to coast [km]")
    axis.set_ylabel(BIAS_LABEL)
    titles(axis, "Bias vs distance to coast")
    return figure


def _sea_fraction_summary(
    results: pd.DataFrame,
    station_sea_fraction: pd.DataFrame,
) -> pd.DataFrame:
    summary = _era5_summary(results)
    if "distance_to_coast" in results:
        stations = results.groupby("src_id", as_index=False, observed=True)
        coast = stations["distance_to_coast"].first()
        summary = summary.merge(coast, on="src_id", how="left")
    return summary.merge(station_sea_fraction, on="src_id", how="inner")


@styled
def plot_sea_fraction_map(
    sea_fraction: Any,
    results: pd.DataFrame,
    station_sea_fraction: pd.DataFrame,
) -> plt.Figure:
    """Return the ERA5 sea fraction per grid cell with station mean bias overlaid.

    `sea_fraction` is a 2-D latitude/longitude array such as `land_sea.load_sea_fraction()`.
    """
    summary = _sea_fraction_summary(results, station_sea_fraction)
    summary = summary.dropna(subset=["latitude", "longitude"])
    figure, axis = uk_map(
        "ERA5 sea fraction and station mean bias",
        land=False,
    )
    mesh = axis.pcolormesh(
        sea_fraction["longitude"], sea_fraction["latitude"], sea_fraction.values,
        cmap=SEA_CMAP, norm=BoundaryNorm(np.linspace(0, 1, 6), SEA_CMAP.N),
        shading="nearest", transform=axis.projection, zorder=0,
    )
    scatter = axis.scatter(
        summary["longitude"], summary["latitude"], c=summary["bias_m_s"],
        cmap=BIAS_CMAP, norm=bias_norm(summary["bias_m_s"]), s=20,
        edgecolor="white", linewidth=0.4, transform=axis.projection, zorder=3,
    )
    figure.colorbar(scatter, ax=axis, label=BIAS_LABEL, shrink=0.7, extend="both")
    figure.colorbar(
        mesh, ax=axis, label="Sea fraction of ERA5 cell",
        orientation="horizontal", shrink=0.5, pad=0.02,
    )
    return figure


@styled
def plot_bias_vs_sea_fraction(
    results: pd.DataFrame,
    station_sea_fraction: pd.DataFrame,
    bins: tuple[float, ...] = (0.0, 0.05, 0.25, 0.5, 0.75, 1.0),
) -> plt.Figure:
    """Return station mean bias versus the sea fraction of its ERA5 cell, with binned medians."""
    summary = _sea_fraction_summary(results, station_sea_fraction)
    summary = summary.dropna(subset=["era5_sea_fraction", "bias_m_s"])
    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    _binned_scatter(
        axis, summary["era5_sea_fraction"], summary["bias_m_s"], list(bins), show_counts=True,
    )
    axis.set_xlim(-0.02, 1.02)
    axis.set_xlabel("Sea fraction of the station's ERA5 cell")
    axis.set_ylabel(BIAS_LABEL)
    titles(axis, "Bias vs sea fraction of the ERA5 cell")
    return figure


def _bias_cycle(axis: plt.Axes, cycle: pd.Series) -> None:
    axis.plot(cycle.index, cycle.values, color=TEAL, marker="o", markersize=6, linewidth=2)
    zero_line(axis)
    low, high = axis.get_ylim()
    axis.set_ylim(min(low, 0), max(high, 0))
    axis.set_ylabel(BIAS_LABEL)


@styled
def plot_diurnal_bias(results: pd.DataFrame, min_hours: int | None = 20) -> plt.Figure:
    """Return the mean speed bias per hour of the day, for hourly stations and for all stations."""
    hour = results["timestamp"].dt.hour.rename("hour")
    bias = speed_error(results, "ERA5")
    mask, note = hourly_stations(results, min_hours)
    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    if mask is None:
        _bias_cycle(axis, bias.groupby(hour).mean())
    else:
        everyone = bias.groupby(hour).mean()
        axis.plot(
            everyone.index, everyone.values, color=TEAL, label="all stations", **ALL_STATIONS_LINE,
        )
        _bias_cycle(axis, bias[mask].groupby(hour[mask]).mean())
        axis.legend(axis.get_lines()[:2], ["all stations", "hourly stations"], loc="best")
    hour_axis(axis)
    titles(axis, "Bias through the day", f"{note} All years.")
    return figure


@styled
def plot_monthly_bias(results: pd.DataFrame) -> plt.Figure:
    """Return the mean speed bias for each calendar month."""
    month = results["timestamp"].dt.month.rename("month")
    monthly = speed_error(results, "ERA5").groupby(month).mean()
    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    _bias_cycle(axis, monthly)
    month_axis(axis)
    titles(axis, "Bias through the year", "All stations and years")
    return figure


@styled
def plot_wind_roses(results: pd.DataFrame, station_id: str | int) -> plt.Figure:
    """Return side-by-side MIDAS and ERA5 wind roses for one station, on the same scale.

    Bars show the share of hours from each 22.5° sector, stacked by speed band.
    """
    # Compare the categorical directly; astype(str) would build one Python string per row.
    station = results[results["src_id"] == str(station_id)]
    required = {
        "obs_wind_direction", "era5_wind_direction", "obs_wind_speed_m_s", "era5_wind_speed_m_s",
    }
    missing = required - set(station.columns)
    if missing:
        raise ValueError(f"Results are missing wind-rose columns: {sorted(missing)}")
    speed_edges = [0, 3, 6, 9, 12, np.inf]
    speed_labels = ["0–3", "3–6", "6–9", "9–12", "> 12"]
    colours = TEAL_RAMP[2:]  # ordinal: skip the two lightest steps so every band shows on white
    sector = 22.5
    centres = np.deg2rad(np.arange(0, 360, sector))

    shares = {}
    for name, direction, speed in (
        ("MIDAS", "obs_wind_direction", "obs_wind_speed_m_s"),
        ("ERA5", "era5_wind_direction", "era5_wind_speed_m_s"),
    ):
        valid = station[[direction, speed]].dropna()
        # Shift by half a sector so the north bar is centred on 0°.
        sectors = ((valid[direction].to_numpy() + sector / 2) % 360 // sector).astype(int)
        bands = np.digitize(valid[speed].to_numpy(), speed_edges[1:-1])
        counts = np.zeros((len(speed_labels), len(centres)))
        np.add.at(counts, (bands, sectors), 1)
        shares[name] = 100 * counts / max(len(valid), 1)
    rmax = max(float(share.sum(axis=0).max()) for share in shares.values()) * 1.1 or 1.0

    figure, axes = plt.subplots(
        1, 2, figsize=(12, 7.5), subplot_kw={"projection": "polar"}, layout="constrained",
    )
    for axis, (name, share) in zip(axes, shares.items()):
        bottom = np.zeros(len(centres))
        for band, label, colour in zip(share, speed_labels, colours):
            axis.bar(centres, band, width=np.deg2rad(sector) * 0.9, bottom=bottom, color=colour,
                     edgecolor="white", linewidth=0.8, label=f"{label} {SPEED_UNIT}")
            bottom += band
        axis.set_theta_zero_location("N")
        axis.set_theta_direction(-1)
        compass_points = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        axis.set_xticks(np.deg2rad(np.arange(0, 360, 45)), compass_points)
        axis.set_ylim(0, rmax)
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
        axis.tick_params(axis="y", labelsize=8, labelcolor=INK_MUTED)
        axis.set_rlabel_position(112.5)  # ESE: usually the emptiest sector over the UK
        axis.set_title(name, loc="center", pad=18)
    name = station_id
    if "station_name" in station and len(station):
        name = station["station_name"].iloc[0]
    _figure_title(figure, f"Where the wind comes from: {str(name).title()} ({station_id})")
    handles, labels = axes[0].get_legend_handles_labels()
    legend = figure.legend(
        handles, labels, loc="outside lower center", ncol=len(labels),
        title="Wind speed",
    )
    legend.get_title().set_color(INK_SECONDARY)
    return figure


@styled
def plot_hourly_difference_histogram(results: pd.DataFrame) -> plt.Figure:
    """Return the distribution of hourly ERA5-minus-MIDAS speed differences, as % of hours."""
    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    values = speed_error(results, "ERA5").dropna().to_numpy()
    if values.size:
        low, high = np.percentile(values, [0.1, 99.9])
        edges = np.arange(np.floor(low * 2) / 2, np.ceil(high * 2) / 2 + 0.5, 0.5)
        weights = np.full(values.size, 100.0 / values.size, dtype=np.float32)
        axis.hist(values, bins=edges, weights=weights, color=TEAL, edgecolor="white", linewidth=0.5)
        within = float(np.mean(np.abs(values) <= 2)) * 100
        facts = (
            f"Mean {values.mean():+.2f} {SPEED_UNIT}\n"
            f"Median {np.median(values):+.2f} {SPEED_UNIT}\n"
            f"Std dev {values.std():.2f} {SPEED_UNIT}\n"
            f"Within ±2 {SPEED_UNIT}: {within:.0f}% of hours"
        )
        axis.text(
            0.98, 0.95, facts, transform=axis.transAxes, ha="right", va="top",
            fontsize=9, color=INK_SECONDARY, linespacing=1.5,
        )
    zero_line(axis, vertical=True)
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    axis.set_xlabel(f"Hourly speed difference, ERA5 − MIDAS [{SPEED_UNIT}]")
    axis.set_ylabel("Share of station-hours")
    titles(
        axis, "Hourly speed differences",
        "Most extreme 0.1% at each end not shown",
    )
    return figure


# --- Model comparison (ERA5 vs UKV) -----------------------------------------------------

MODEL_COLOURS = {"ERA5": TEAL, "UKV": ORANGE}
MODEL_BIAS_LABEL = f"Mean speed bias, model − MIDAS [{SPEED_UNIT}]"


def _model_colour(label: str) -> str:
    return MODEL_COLOURS.get(label, INK_MUTED)


def _model_line(label: str) -> dict[str, Any]:
    """Line style of one model, the same in every comparison figure."""
    return {
        "color": _model_colour(label), "marker": "o", "markersize": 5, "linewidth": 2,
        "label": label,
    }


@styled
def plot_model_scores(results: pd.DataFrame, models: tuple[str, ...] = tuple(MODELS)) -> plt.Figure:
    """Return bar panels of pooled bias, RMSE, correlation and direction error per model."""
    scores = model_scores(results, models)
    panels = [
        ("bias_m_s", f"Bias [{SPEED_UNIT}]", "{:+.2f}"),
        ("rmse_m_s", f"RMSE [{SPEED_UNIT}]", "{:.2f}"),
        ("correlation", "Correlation", "{:.3f}"),
        ("direction_mae_deg", "Direction error [°]", "{:.0f}"),
    ]
    figure, axes = plt.subplots(1, len(panels), figsize=(12, 4), constrained_layout=True)
    colours = [_model_colour(label) for label in scores.index]
    for axis, (column, label, fmt) in zip(axes, panels):
        values = scores[column]
        axis.bar(scores.index, values, color=colours, width=0.6)
        for x, value in enumerate(values):
            offset = 3 if value >= 0 else -12
            axis.annotate(
                fmt.format(value), (x, value), xytext=(0, offset), textcoords="offset points",
                ha="center", fontsize=9, color=INK_SECONDARY,
            )
        if column == "bias_m_s":
            zero_line(axis)
        axis.set_title(label, fontsize=11, pad=8)
        axis.grid(axis="x", visible=False)
        axis.margins(y=0.15)
    _figure_title(figure, "Hourly 10 m wind against MIDAS, same station-hours")
    return figure


@styled
def plot_model_bias_maps(
    results: pd.DataFrame,
    models: tuple[str, ...] = tuple(MODELS),
) -> plt.Figure:
    """Return side-by-side UK maps of station mean bias per model, on one colour scale."""
    summary = station_summary(results, models).dropna(subset=["latitude", "longitude"])
    norm = bias_norm(pd.concat([summary[f"{label}_bias"] for label in models]))
    figure = plt.figure(figsize=(6.5 * len(models), 8), constrained_layout=True)
    scatter = None
    for index, label in enumerate(models, start=1):
        axis = uk_axis(figure, 1, len(models), index)
        bias = summary[f"{label}_bias"]
        scatter = axis.scatter(
            summary["longitude"], summary["latitude"], c=bias, cmap=BIAS_CMAP, norm=norm, s=18,
            edgecolor="white", linewidth=0.3, transform=axis.projection, zorder=3,
        )
        titles(axis, label, f"Median station bias {bias.median():+.2f} {SPEED_UNIT}")
    figure.colorbar(scatter, ax=figure.axes, label=MODEL_BIAS_LABEL, shrink=0.6, extend="both")
    return figure


@styled
def plot_rmse_difference_map(
    results: pd.DataFrame,
    model: str = "UKV",
    reference: str = "ERA5",
) -> plt.Figure:
    """Return a UK map of station RMSE(model) - RMSE(reference): negative = `model` better."""
    summary = station_summary(results, (model, reference)).dropna(subset=["latitude", "longitude"])
    difference = summary[f"{model}_rmse"] - summary[f"{reference}_rmse"]
    better = float((difference < 0).mean()) if len(summary) else 0.0
    figure, axis = uk_map(
        f"{model} has lower RMSE than {reference} at {better:.0%} of stations",
        f"Median change {difference.median():+.2f} {SPEED_UNIT}; teal = {model} better",
    )
    scatter = axis.scatter(
        summary["longitude"], summary["latitude"], c=difference,
        cmap=BIAS_CMAP, norm=bias_norm(difference), s=24,
        edgecolor="white", linewidth=0.4, transform=axis.projection, zorder=3,
    )
    label = f"RMSE {model} − RMSE {reference} [{SPEED_UNIT}]"
    figure.colorbar(scatter, ax=axis, label=label, shrink=0.7, extend="both")
    return figure


@styled
def plot_model_bias_vs_elevation(
    results: pd.DataFrame,
    models: tuple[str, ...] = tuple(MODELS),
) -> plt.Figure:
    """Return the median (and middle 50%) of station bias per elevation bin, one line per model."""
    summary = station_summary(results, models).dropna(subset=["height"])
    bins = pd.cut(summary["height"], _elevation_bins(summary["height"]), include_lowest=True)
    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    for label in models:
        by_bin = summary[f"{label}_bias"].groupby(bins, observed=True)
        stats = by_bin.quantile([0.25, 0.5, 0.75]).unstack()
        centres = [interval.mid for interval in stats.index]
        colour = _model_colour(label)
        axis.fill_between(centres, stats[0.25], stats[0.75], color=colour, alpha=0.15, linewidth=0)
        axis.plot(
            centres, stats[0.5], color=colour, marker="o", markersize=6, linewidth=2, label=label,
        )
    zero_line(axis)
    axis.legend(loc="best")
    axis.set_xlabel("Station elevation [m]")
    axis.set_ylabel(MODEL_BIAS_LABEL)
    subtitle = "Median station per bin; shading spans the middle 50%"
    titles(axis, "Bias vs station elevation", subtitle)
    return figure


@styled
def plot_model_diurnal_bias(
    results: pd.DataFrame,
    models: tuple[str, ...] = tuple(MODELS),
    min_hours: int | None = 20,
) -> plt.Figure:
    """Return the mean speed bias for each hour of the day, one colour per model.

    Solid lines are the stations that report at least `min_hours` hours a day; dashed lines,
    all stations. `min_hours=None` draws all stations only.
    """
    hour = results["timestamp"].dt.hour.rename("hour")
    mask, note = hourly_stations(results, min_hours)
    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for label in models:
        error = speed_error(results, label)
        if mask is None:
            cycle = error.groupby(hour).mean()
        else:
            everyone = error.groupby(hour).mean()
            colour = _model_colour(label)
            axis.plot(everyone.index, everyone.values, color=colour, **ALL_STATIONS_LINE)
            cycle = error[mask].groupby(hour[mask]).mean()
        axis.plot(cycle.index, cycle.values, **_model_line(label))
    zero_line(axis)
    axis.legend(loc="best")
    hour_axis(axis)
    axis.set_ylabel(MODEL_BIAS_LABEL)
    titles(axis, "Bias through the day", note)
    return figure


@styled
def plot_model_error_by_period(
    results: pd.DataFrame,
    models: tuple[str, ...] = tuple(MODELS),
) -> plt.Figure:
    """Return RMSE per year and mean bias per calendar month, one line per model."""
    year = results["timestamp"].dt.year.rename("year")
    month = results["timestamp"].dt.month.rename("month")
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for label in models:
        error = speed_error(results, label)
        style = _model_line(label)
        rmse = np.sqrt((error ** 2).groupby(year).mean())
        left.plot(rmse.index, rmse.values, **style)
        bias = error.groupby(month).mean()
        right.plot(bias.index, bias.values, **style)
    left.set_ylim(bottom=0)
    left.set_xticks(sorted(year.dropna().unique()))
    left.set_ylabel(f"RMSE [{SPEED_UNIT}]")
    titles(left, "RMSE per year")
    zero_line(right)
    right.set_xticks(range(1, 13), MONTH_LABELS)
    right.set_ylabel(MODEL_BIAS_LABEL)
    titles(right, "Bias through the year")
    right.legend(loc="best")
    return figure


@styled
def plot_model_bias_by_speed(
    results: pd.DataFrame,
    models: tuple[str, ...] = tuple(MODELS),
    bins: tuple[float, ...] = (0, 2, 4, 6, 8, 10, 12, 15, 20, 25),
) -> plt.Figure:
    """Return mean bias per speed bin: by observed speed (left), by the model's own speed (right).

    Binning by the observation alone makes any imperfect model look too fast in calm
    and too slow in strong wind (regression to the mean), so the right panel shows the
    bias a user of the forecast would see at a given forecast speed.
    """
    centres = [(low + high) / 2 for low, high in zip(bins[:-1], bins[1:])]
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(13, 4.8), sharey=True, constrained_layout=True,
    )
    for label in models:
        error = speed_error(results, label)
        observed_speed = results["obs_wind_speed_m_s"]
        model_speed = results[f"{MODELS[label]}_wind_speed_m_s"]
        for axis, speed in ((left, observed_speed), (right, model_speed)):
            speed_bin = pd.cut(speed, list(bins), include_lowest=True)
            binned = error.groupby(speed_bin, observed=False).mean()
            axis.plot(centres, binned.values, **_model_line(label))
    for axis, xlabel, title in (
        (left, f"Observed speed [{SPEED_UNIT}]", "By observed speed"),
        (right, f"Model speed [{SPEED_UNIT}]", "By the model's own speed"),
    ):
        zero_line(axis)
        axis.set_xticks(list(bins))
        axis.set_xlabel(xlabel)
        titles(axis, title)
    left.set_ylabel(MODEL_BIAS_LABEL)
    right.legend(loc="best")
    return figure


@styled
def plot_rmse_difference_vs_station(
    results: pd.DataFrame,
    model: str = "UKV",
    reference: str = "ERA5",
) -> plt.Figure:
    """Return station RMSE(model) - RMSE(reference) versus distance to coast and elevation."""
    summary = station_summary(results, (model, reference))
    station_distance = results.groupby("src_id", observed=True)["distance_to_coast"].first()
    summary["distance_to_coast"] = summary["src_id"].map(station_distance)
    difference = (summary[f"{model}_rmse"] - summary[f"{reference}_rmse"]).rename("difference")
    summary = summary.assign(difference=difference).dropna(subset=["difference"])
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5), sharey=True, constrained_layout=True,
    )
    coast = summary.dropna(subset=["distance_to_coast"])
    top = max(float(coast["distance_to_coast"].max()), 150) if len(coast) else 150
    coast_bins = [0, 2, 5, 10, 25, 50, top]
    _binned_scatter(left, coast["distance_to_coast"], coast["difference"], coast_bins)
    left.set_xlabel("Distance to coast [km]")
    left.set_ylabel(f"RMSE {model} − RMSE {reference} [{SPEED_UNIT}]")
    titles(left, "By distance to coast", f"Below zero: {model} is better at that station")
    elevation_bins = _elevation_bins(summary["height"])
    _binned_scatter(right, summary["height"], summary["difference"], elevation_bins)
    right.set_xlabel("Station elevation [m]")
    titles(right, "By elevation")
    right.get_legend().remove()
    return figure


@styled
def plot_wind_field_pair(fields: dict[str, Any], title: str) -> plt.Figure:
    """Return side-by-side maps of 2-D wind-speed fields on one colour scale.

    `fields` maps a label to a DataArray with 2-D or 1-D `latitude` / `longitude`
    coordinates, such as a UKV step from `ukv.grid.open_field` and an ERA5 time.
    """
    vmax = max(float(np.nanpercentile(field.values, 99.5)) for field in fields.values())
    figure = plt.figure(figsize=(6.5 * len(fields), 8), constrained_layout=True)
    mesh = None
    for index, (label, field) in enumerate(fields.items(), start=1):
        axis = uk_axis(figure, 1, len(fields), index, land=False)
        mesh = axis.pcolormesh(
            field["longitude"], field["latitude"], field.values,
            cmap=SEQUENTIAL_CMAP, norm=Normalize(vmin=0, vmax=vmax),
            shading="nearest", transform=axis.projection, zorder=0,
        )
        titles(axis, label)
    colour_label = f"10 m wind speed [{SPEED_UNIT}]"
    figure.colorbar(mesh, ax=figure.axes, label=colour_label, shrink=0.6, extend="max")
    _figure_title(figure, title)
    return figure
