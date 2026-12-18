"""Figures for power_vs_elexon.ipynb, in the house style of `ukwind.style`.

Pure functions from `ukwind.energy.build.load()`, the per-unit table and the frames of
`ukwind.energy.summary` to a Figure. Teal is onshore (or Elexon), orange offshore (or the TWP
curve), violet the fitted curve.
"""

from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ukwind.energy import summary
from ukwind.style import (
    BIAS_CMAP, INK_MUTED, INK_SECONDARY, ORANGE, SEQUENTIAL_CMAP, TEAL, VIOLET, bias_norm,
    credited, month_axis, titles, uk_map, zero_line,
)


MW_PER_GW = 1e3
LOCATIONS = (("onshore", TEAL), ("offshore", ORANGE))
CF_LIMITS = (0, 1.05)
CURVE_COLUMNS = 3
HEXBIN_GRID = 40
DAYS_SHOWN = 14


def _marker_area(capacity_mw: pd.Series) -> pd.Series:
    return capacity_mw / 3 + 8


def _short_name(units_of: pd.DataFrame) -> str:
    """The farm's REPD name up to its first bracket, dash or plus (`Hornsea 2 - Optimus and
    Breesea` -> `Hornsea 2`), else the first unit's name.
    """
    names = units_of.repd_name.dropna()
    if not len(names):
        return str(units_of.name.iloc[0])
    return re.split(r" \(| - | \+ ", str(names.iloc[0]))[0]


@credited("era5", "elexon", "twp")
def plot_power_curves(
    baseline: pd.DataFrame, turbines: pd.DataFrame, farms: list[str],
) -> plt.Figure:
    """Metered CF against ERA5 hub wind, median and quartiles per 1 m/s, with the TWP curve
    (where the farm has one) and the fitted curve, for each farm code in `farms` (scored half
    hours only).
    """
    rows = int(np.ceil(len(farms) / CURVE_COLUMNS))
    figure, axes = plt.subplots(
        rows, CURVE_COLUMNS, figsize=(12, 3.6 * rows), sharex=True, sharey=True,
        constrained_layout=True,
    )
    for axis, farm in zip(np.ravel(axes), farms):
        curve = summary.binned_curve(baseline, turbines, farm)
        speeds = curve.index.to_numpy()
        axis.fill_between(
            speeds, curve.metered_q25, curve.metered_q75, color=TEAL, alpha=0.2, linewidth=0,
        )
        axis.plot(speeds, curve.metered_median, color=TEAL, label="Elexon, median and quartiles")
        axis.plot(speeds, curve.model, color=ORANGE, label="TWP curve")
        axis.plot(
            speeds, curve.model_density, color=ORANGE, linestyle="--", linewidth=1,
            label="TWP curve, air density",
        )
        axis.plot(speeds, curve.fitted, color=VIOLET, label="fitted curve, month held out")
        units_of = turbines[turbines.farm == farm]
        model = units_of.model.dropna()
        label = model.iloc[0] if len(model) else ""
        subtitle = f"{farm}, {label}; {int(curve.half_hours.sum())} half hours"
        titles(axis, _short_name(units_of), subtitle)
        axis.set_ylim(*CF_LIMITS)
    for axis in np.ravel(axes)[len(farms):]:
        axis.set_visible(False)
    for axis in np.ravel(axes)[-CURVE_COLUMNS:]:
        axis.set_xlabel("ERA5 hub-height wind [m/s]")
    for axis in np.ravel(axes)[::CURVE_COLUMNS]:
        axis.set_ylabel("Capacity factor")
    np.ravel(axes)[0].legend(loc="lower right", fontsize=8)
    return figure


@credited("era5", "elexon", "twp")
def plot_unit_bias_map(units: pd.DataFrame) -> plt.Figure:
    """Map of the CF bias (model − Elexon) of each scored unit, area by capacity."""
    import cartopy.crs as ccrs

    scored = units.dropna(subset=["bias", "lat", "lon"]).sort_values("capacity", ascending=False)
    subtitle = f"{len(scored)} units; area is capacity; ERA5 hub wind through the TWP curve"
    figure, axis = uk_map("Capacity-factor bias, model − Elexon", subtitle)
    points = axis.scatter(
        scored.lon,
        scored.lat,
        s=_marker_area(scored.capacity),
        c=scored.bias,
        cmap=BIAS_CMAP,
        norm=bias_norm(scored.bias),
        edgecolors="white",
        linewidths=0.5,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )
    figure.colorbar(points, ax=axis, shrink=0.6, label="CF bias, model − Elexon")
    return figure


# How each model's line is drawn: colour, line width and style
MODEL_LINES = {
    "model_cf": (INK_SECONDARY, 1.5, "-"),
    "model_density_cf": (INK_MUTED, 1.0, "--"),
    "fitted_cf": (VIOLET, 1.5, "-"),
}


def _model_label(column: str) -> str:
    """The `summary.MODELS` label of a CF column (`fitted_cf` -> `ERA5, fitted curve`)."""
    return summary.MODELS[column.replace("_cf", "_mw")]


@credited("era5", "elexon", "twp")
def plot_monthly(monthly: pd.DataFrame) -> plt.Figure:
    """Mean CF per month of Elexon and of each model in `monthly` (`summary.monthly`), onshore
    and offshore.
    """
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, constrained_layout=True)
    models = [column for column in MODEL_LINES if column in monthly.columns]
    for axis, (location, colour) in zip(axes, LOCATIONS):
        table = monthly.loc[location]
        axis.plot(table.index, table.metered_cf, color=colour, marker="o", label="Elexon")
        for column in models:
            line_colour, width, style = MODEL_LINES[column]
            axis.plot(
                table.index, table[column], color=line_colour, linewidth=width,
                linestyle=style, marker="o", markersize=4, label=_model_label(column),
            )
        titles(axis, location.capitalize(), "mean over the scored half hours")
        month_axis(axis)
    # After both panels are drawn, so the shared axis fits the higher offshore values too
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Capacity factor")
    axes[0].legend(loc="upper right", fontsize=8)
    return figure


@credited("era5", "elexon", "twp")
def plot_fleet_density(fleet: pd.DataFrame, models: list[str]) -> plt.Figure:
    """Half-hourly CF of the sum over the scored units, each model of `models` (CF columns of
    `fleet`, one row of panels each) against Elexon, onshore and offshore
    (`summary.fleet_series`).
    """
    figure, axes = plt.subplots(
        len(models), 2, figsize=(11, 5 * len(models)), constrained_layout=True, squeeze=False,
    )
    for row, column in enumerate(models):
        for axis, (location, _colour) in zip(axes[row], LOCATIONS):
            series = fleet.loc[location]
            axis.hexbin(
                series.metered_cf, series[column], gridsize=HEXBIN_GRID, extent=(0, 1, 0, 1),
                mincnt=1, cmap=SEQUENTIAL_CMAP, bins="log",
            )
            axis.plot([0, 1], [0, 1], color=INK_MUTED, linewidth=0.9)
            correlation = series[column].corr(series.metered_cf)
            subtitle = f"{_model_label(column)}; {len(series)} half hours, r = {correlation:.2f}"
            titles(axis, location.capitalize(), subtitle)
            axis.set_xlabel("Elexon CF")
            axis.set_ylabel("Model CF")
            axis.set_aspect("equal")
    return figure


@credited("era5", "elexon", "neso", "twp")
def plot_fleet_week(baseline: pd.DataFrame, start: str) -> plt.Figure:
    """Output of every unit with a fitted curve together over `DAYS_SHOWN` days from `start`:
    metered, metered plus NESO's curtailed volume, and the fitted curve, scored or not.
    """
    first = pd.Timestamp(start)
    last = first + pd.Timedelta(days=DAYS_SHOWN)
    in_days = (baseline.time >= first) & (baseline.time < last)
    window = baseline[in_days & baseline.fitted_mw.notna()]
    totals = window.groupby("time")[["metered_mw", "curtailed_mw", "fitted_mw"]].sum()
    metered_gw = totals.metered_mw / MW_PER_GW
    uncurtailed_gw = (totals.metered_mw + totals.curtailed_mw) / MW_PER_GW
    model_gw = totals.fitted_mw / MW_PER_GW
    figure, axis = plt.subplots(figsize=(12, 4.2), constrained_layout=True)
    axis.fill_between(
        totals.index, metered_gw, uncurtailed_gw, color=TEAL, alpha=0.2, linewidth=0,
        label="curtailed (NESO)",
    )
    axis.plot(totals.index, metered_gw, color=TEAL, label="Elexon metered")
    axis.plot(totals.index, model_gw, color=VIOLET, label=summary.MODELS["fitted_mw"])
    subtitle = f"the {window.unit.nunique()} units with a fitted curve, every half hour"
    titles(axis, f"Wind output from {first:%d %B %Y}", subtitle)
    axis.set_ylabel("GW")
    zero_line(axis)
    axis.legend(loc="upper right", fontsize=8)
    return figure
