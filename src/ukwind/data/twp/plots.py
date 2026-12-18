"""Figures for `twp_eda.ipynb`, in the house style of `ukwind.style`.

Pure functions from the frames of `ukwind.data.twp.read` and `ukwind.data.twp.summary` to a
Figure. Teal is onshore (or the data), orange offshore (or the summary).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ukwind.data.twp import summary
from ukwind.style import (
    INK_MUTED, INK_SECONDARY, ORANGE, SEQUENTIAL_CMAP, TEAL, credited, titles, uk_map,
)


KW_PER_MW = 1e3
KW_PER_GW = 1e6
MW_PER_GW = 1e3
HUB_HEIGHT_BINS = np.arange(20, 210, 5)
LOCATIONS = (("Onshore", TEAL, False), ("Offshore", ORANGE, True))


def _marker_area(kw: pd.Series) -> pd.Series:
    return kw / KW_PER_MW / 4 + 6


def _target_line(axis: plt.Axes, vertical: bool) -> None:
    """The 150 m hub height the hub-height work extrapolates to."""
    line = axis.axvline if vertical else axis.axhline
    line(summary.TARGET_HUB_HEIGHT_M, color=INK_SECONDARY, linewidth=0.9, linestyle="--")


@credited("twp")
def plot_farm_map(farms: pd.DataFrame) -> plt.Figure:
    """Map of the farms in production, marker area by capacity and colour by hub height; hollow
    where the hub height is missing.
    """
    import cartopy.crs as ccrs

    producing = summary.in_production(farms).dropna(subset=["lat", "lon"])
    known = producing[producing.hub_height_m.notna()]
    unknown = producing[producing.hub_height_m.isna()]
    unknown_gw = unknown.total_kw.sum() / KW_PER_GW
    subtitle = (
        f"{len(producing)} records in production; area is capacity; "
        f"hollow: no hub height ({unknown_gw:.1f} GW)"
    )
    figure, axis = uk_map("UK wind farms and their hub heights", subtitle)

    axis.scatter(
        unknown.lon,
        unknown.lat,
        s=_marker_area(unknown.total_kw),
        facecolors="none",
        edgecolors=INK_MUTED,
        linewidths=0.6,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    # Largest last, so small farms are not hidden under them
    known = known.sort_values("total_kw", ascending=False)
    points = axis.scatter(
        known.lon,
        known.lat,
        s=_marker_area(known.total_kw),
        c=known.hub_height_m,
        cmap=SEQUENTIAL_CMAP,
        vmin=40,
        vmax=150,
        alpha=0.85,
        edgecolors="white",
        linewidths=0.5,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )
    figure.colorbar(
        points, ax=axis, label="Hub height [m]", shrink=0.45, fraction=0.04, extend="both",
    )
    return figure


@credited("twp")
def plot_hub_heights(farms: pd.DataFrame) -> plt.Figure:
    """Hub height of the farms in production, onshore and offshore: by farm, and by capacity."""
    producing = summary.in_production(farms).dropna(subset=["hub_height_m"])
    figure, (by_farm, by_capacity) = plt.subplots(
        1, 2, figsize=(14, 5), constrained_layout=True, sharex=True,
    )
    for label, colour, offshore in LOCATIONS:
        group = producing[producing.offshore == offshore]
        median_m = group.hub_height_m.median()
        legend_label = f"{label}: {len(group)} records, median {median_m:.0f} m"
        by_farm.hist(
            group.hub_height_m, bins=HUB_HEIGHT_BINS, color=colour, alpha=0.75, label=legend_label,
        )
        capacity_gw = group.total_kw / KW_PER_GW
        by_capacity.hist(
            group.hub_height_m,
            bins=HUB_HEIGHT_BINS,
            weights=capacity_gw,
            color=colour,
            alpha=0.75,
            label=label,
        )
    for axis in (by_farm, by_capacity):
        _target_line(axis, vertical=True)
        axis.set_xlabel("Hub height [m]")
    by_farm.set_ylabel("Farm records")
    by_capacity.set_ylabel("Capacity [GW]")
    by_farm.legend()
    titles(by_farm, "Hub height, by farm", "Farms in production with a hub height; dashed: 150 m")
    titles(by_capacity, "Hub height, by capacity", "Capacity in production at each hub height")
    return figure


@credited("twp")
def plot_through_time(time_table: pd.DataFrame) -> plt.Figure:
    """Hub height and turbine size by commissioning year, with the yearly median."""
    figure, (heights, sizes) = plt.subplots(
        1, 2, figsize=(14, 5), constrained_layout=True, sharex=True,
    )
    panels = (
        (heights, "hub_height_m", "Hub height [m]", "Hub height"),
        (sizes, "turbine_mw", "Turbine rating [MW]", "Turbine size"),
    )
    for axis, column, label, title in panels:
        for name, colour, offshore in LOCATIONS:
            group = time_table[time_table.offshore == offshore]
            axis.scatter(
                group.commissioned,
                group[column],
                s=12,
                color=colour,
                alpha=0.45,
                edgecolors="none",
                label=name,
            )
        medians = summary.yearly_median(time_table, column)
        axis.plot(
            medians.index,
            medians.to_numpy(),
            color=INK_SECONDARY,
            linewidth=1.6,
            label="Yearly median, all farms",
        )
        axis.set(xlabel="Commissioning year", ylabel=label)
        titles(axis, title, "One point per farm record built; median over years with 3 or more")
    _target_line(heights, vertical=False)
    heights.legend(loc="upper left")
    return figure


@credited("twp")
def plot_installed_models(installed: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    """Capacity in production of the `top_n` largest turbine models; grey where the model has no
    power curve in the extract.
    """
    # Reversed, so the largest is at the top of the chart
    largest = installed.head(top_n).iloc[::-1]
    labels = [f"{manufacturer} {model}" for manufacturer, model in largest.index]
    colours = np.where(largest.has_curve, TEAL, INK_MUTED)
    figure, axis = plt.subplots(figsize=(10, 7), constrained_layout=True)
    axis.barh(labels, largest.capacity_mw / MW_PER_GW, color=colours, height=0.7)
    axis.set(xlabel="Capacity in production [GW]")
    axis.grid(axis="y", visible=False)
    handles = [
        Line2D([], [], marker="s", ls="", color=TEAL, markersize=9, label="Has a power curve"),
        Line2D([], [], marker="s", ls="", color=INK_MUTED, markersize=9, label="No power curve"),
    ]
    axis.legend(handles=handles, loc="lower right")
    shown_gw = largest.capacity_mw.sum() / MW_PER_GW
    total_gw = installed.capacity_mw.sum() / MW_PER_GW
    titles(
        axis,
        f"The {top_n} largest turbine models",
        f"{shown_gw:.1f} of the {total_gw:.1f} GW in production with a known model",
    )
    return figure


@credited("twp")
def plot_power_curves(shares: pd.DataFrame, speeds: pd.DataFrame) -> plt.Figure:
    """The normalised curves of the most installed models, and the cut-in, rated and cut-out
    speeds of every curve.
    """
    figure, (curves, spread) = plt.subplots(
        1, 2, figsize=(14, 5), constrained_layout=True, width_ratios=[1.3, 1],
    )
    # Darkest for the most installed model
    ramp = SEQUENTIAL_CMAP(np.linspace(1, 0.3, len(shares)))
    for (label, curve), colour in zip(shares.iterrows(), ramp):
        curves.plot(curve.index, curve.to_numpy(), color=colour, linewidth=1.4, label=label)
    curves.set(
        xlabel="Wind speed at hub height [m/s]", ylabel="Share of rated power", xlim=(0, 30),
    )
    curves.legend(fontsize=8, loc="upper left")
    titles(
        curves,
        "Power curves of the most installed models",
        "Largest installed capacity first; output over rated power",
    )

    columns = (
        ("cut_in_m_s", "Cut-in", TEAL),
        ("rated_m_s", "Rated", INK_SECONDARY),
        ("cut_out_m_s", "Cut-out", ORANGE),
    )
    bins = np.arange(0, 32, 0.5)
    for column, label, colour in columns:
        values = speeds[column].dropna()
        legend_label = f"{label}: median {values.median():.1f} m/s"
        spread.hist(values, bins=bins, color=colour, alpha=0.75, label=legend_label)
    spread.set(xlabel="Wind speed [m/s]", ylabel="Turbine models")
    spread.legend()
    titles(spread, "Cut-in, rated and cut-out speed", f"All {len(speeds)} curves in the extract")
    return figure


@credited("twp", "elexon")
def plot_unit_hub_heights(table: pd.DataFrame) -> plt.Figure:
    """Hub height against capacity of the Elexon units linked to a farm record."""
    located = table.dropna(subset=["capacity_mw", "hub_height_m"])
    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    for label, colour, offshore in LOCATIONS:
        group = located[located.offshore.fillna(False) == offshore]
        axis.scatter(
            group.capacity_mw,
            group.hub_height_m,
            s=22,
            color=colour,
            alpha=0.7,
            edgecolors="white",
            linewidths=0.4,
            label=f"{label}: {len(group)} units",
        )
    _target_line(axis, vertical=False)
    axis.set(xlabel="Unit capacity [MW]", ylabel="Hub height of its farm record [m]")
    axis.legend(loc="lower right")
    titles(
        axis,
        "Hub height of the Elexon wind units",
        "Units in wind_sites linked to a thewindpower.net record; dashed: 150 m",
    )
    return figure
