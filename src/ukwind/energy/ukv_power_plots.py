"""Figures for `power_ukv.ipynb`, in the house style of `ukwind.style`.

Pure functions from the frames of `ukwind.energy.ukv_power_summary` to a Figure. ERA5's sets
are teal, UKV's orange, from light to dark as they add heights; the set on both is violet.
Where a figure splits by location, onshore is violet and offshore grey.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from ukwind.energy import ukv_power_summary as summary
from ukwind.style import (
    INK, ORANGE, REFERENCE_GREY, TEAL_RAMP, VIOLET, bias_norm, credited, hour_axis, titles,
    uk_map, zero_line,
)


CREDITS = ("era5", "ukv_heights", "elexon", "neso", "twp")
LOCATIONS = ["all", "onshore", "offshore"]
ORANGE_RAMP = ["#f7c6ae", "#f19a6f", ORANGE, "#b8461a"]
COLOURS = {
    "ERA5 hub wind": TEAL_RAMP[2],
    "ERA5 10 m wind": TEAL_RAMP[3],
    "ERA5 10 and 100 m wind": TEAL_RAMP[5],
    "UKV hub wind": ORANGE_RAMP[0],
    "UKV 10 m wind": ORANGE_RAMP[1],
    "UKV 10 and 100 m wind": ORANGE_RAMP[2],
    "UKV 10-300 m profile": ORANGE_RAMP[3],
    "ERA5 and UKV 10 and 100 m wind": VIOLET,
}
COARSE_COLOUR = COLOURS[summary.LABELS[summary.COARSE]]
FINE_COLOUR = COLOURS[summary.LABELS[summary.FINE]]
# Locations in colours of their own, since teal and orange here mean ERA5 and UKV
LOCATION_MARKERS = {
    "all": ("o", INK), "onshore": ("s", VIOLET), "offshore": ("D", REFERENCE_GREY),
}
# A gap from UKV better (negative, orange) through level (grey) to ERA5 better (teal)
GAP_CMAP = LinearSegmentedColormap.from_list(
    "ukv_minus_era5", [ORANGE_RAMP[3], ORANGE_RAMP[1], "#f0efec", TEAL_RAMP[2], TEAL_RAMP[5]],
)
# Days averaged in the running mean of the daily gap
ROLLING_DAYS = 14


@credited(*CREDITS)
def plot_scores(scores: pd.DataFrame) -> plt.Figure:
    """CRPS of each set, a panel per location, the axis starting near the lowest score."""
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for axis, location in zip(axes, LOCATIONS):
        values = scores.loc[location, "CRPS %"]
        positions = np.arange(len(values))[::-1]
        colours = [COLOURS[label] for label in values.index]
        axis.barh(positions, values.to_numpy(), color=colours, height=0.6)
        for position, value in zip(positions, values.to_numpy()):
            axis.text(value, position, f" {value:.2f}", va="center", fontsize=9)
        low, high = values.min(), values.max()
        axis.set_xlim(low - 0.6 * (high - low) - 0.05, high + 0.35 * (high - low) + 0.05)
        axis.set_yticks(positions, values.index if location == "all" else [])
        axis.grid(axis="y", visible=False)
        units = int(scores.loc[location, "units"].iloc[0])
        titles(axis, location.capitalize(), f"{units} units; the axis does not start at 0")
        axis.set_xlabel("CRPS, % of capacity")
    figure.suptitle(
        "CRPS of the forest on ERA5 and on UKV wind", x=0, ha="left", fontweight="bold",
    )
    return figure


@credited(*CREDITS)
def plot_gaps(gaps: pd.DataFrame) -> plt.Figure:
    """Each pair's gap in CRPS with its 95 % interval, a marker per location."""
    names = list(dict.fromkeys(gaps.index.get_level_values("pair")))
    figure, axis = plt.subplots(figsize=(10, 0.55 * len(names) + 1.6), constrained_layout=True)
    positions = np.arange(len(names))[::-1]
    for offset, location in zip((0.2, 0.0, -0.2), LOCATIONS):
        rows = gaps.xs(location, level="location").reindex(names)
        marker, colour = LOCATION_MARKERS[location]
        axis.errorbar(
            rows.gap, positions + offset, xerr=[rows.gap - rows.low, rows.high - rows.gap],
            fmt=marker, color=colour, capsize=3, markersize=5, label=location,
        )
    zero_line(axis, vertical=True)
    axis.set_yticks(positions, names)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("CRPS of the first set minus the second's, % of capacity")
    axis.legend(loc="lower right", fontsize=8)
    titles(axis, "UKV against ERA5, set by set",
           "negative: the first set is better; 95 % interval, days resampled")
    return figure


@credited(*CREDITS)
def plot_bands(bands: pd.DataFrame, title: str, xlabel: str,
               locations: tuple[str, ...] = ("onshore", "offshore")) -> plt.Figure:
    """A table of `ukv_power_summary._compare` as two panels: the CRPS of each source per
    band (left) and the gap with its 95 % interval (right), a line per location.
    """
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 3.8), constrained_layout=True)
    coarse, fine = summary.LABELS[summary.COARSE], summary.LABELS[summary.FINE]
    for location in locations:
        rows = bands.xs(location, level="location")
        labels = [str(value) for value in rows.index]
        positions = np.arange(len(rows))
        marker, colour = LOCATION_MARKERS[location]
        left.plot(positions, rows[coarse], color=COARSE_COLOUR, marker=marker, markersize=4,
                  label=f"ERA5, {location}")
        left.plot(positions, rows[fine], color=FINE_COLOUR, marker=marker, markersize=4,
                  label=f"UKV, {location}")
        right.errorbar(
            positions, rows.gap, yerr=[rows.gap - rows.low, rows.high - rows.gap],
            fmt=f"{marker}-", color=colour, capsize=3, markersize=4, label=location,
        )
    for axis in (left, right):
        axis.set_xticks(positions, labels)
        axis.set_xlabel(xlabel)
    left.set_ylabel("CRPS, % of capacity")
    left.legend(fontsize=8, ncols=2)
    titles(left, title, "each source's 10 and 100 m set")
    zero_line(right)
    right.set_ylabel("UKV minus ERA5, % of capacity")
    right.legend(fontsize=8)
    titles(right, "Gap", "negative: UKV is better; 95 % interval, days resampled")
    return figure


@credited(*CREDITS)
def plot_by_hour(hours: pd.DataFrame) -> plt.Figure:
    """The gap by hour of the day (UTC), a line per location."""
    figure, axis = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
    for location in ("onshore", "offshore"):
        marker, colour = LOCATION_MARKERS[location]
        axis.plot(hours.index, hours[location], color=colour, marker=marker, markersize=3,
                  label=location)
    zero_line(axis)
    hour_axis(axis)
    axis.set_ylabel("UKV minus ERA5, % of capacity")
    axis.legend(fontsize=8)
    titles(axis, "By hour of the day", "negative: UKV is better; hour of the day, UTC")
    return figure


@credited(*CREDITS)
def plot_daily(days: pd.DataFrame) -> plt.Figure:
    """Day by day: the gap (bars, with its running mean) over the mean 100 m speed and how
    far apart the two 100 m speeds are.
    """
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(12, 6), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": [3, 2]},
    )
    colours = np.where(days.gap < 0, FINE_COLOUR, COARSE_COLOUR)
    top.bar(days.index, days.gap, width=1.0, color=colours)
    rolling = days.gap.rolling(ROLLING_DAYS, center=True, min_periods=ROLLING_DAYS // 2).mean()
    top.plot(days.index, rolling, color=INK, linewidth=1.2,
             label=f"{ROLLING_DAYS}-day running mean")
    zero_line(top)
    top.set_ylabel("UKV minus ERA5,\n% of capacity")
    top.legend(fontsize=8, loc="lower left")
    titles(top, "Day by day", "orange: UKV better that day; teal: ERA5 better")
    bottom.plot(days.index, days["ERA5 100 m"], color=COARSE_COLOUR, linewidth=1,
                label="ERA5 100 m speed")
    bottom.plot(days.index, days["UKV 100 m"], color=FINE_COLOUR, linewidth=1,
                label="UKV 100 m speed")
    bottom.plot(days.index, days["100 m apart"], color=INK, linewidth=1, linestyle="--",
                label="mean |UKV − ERA5|")
    bottom.set_ylabel("m/s, mean over units")
    bottom.legend(fontsize=8, ncols=3, loc="upper left")
    return figure


@credited(*CREDITS)
def plot_fleet_days(days: dict[str, pd.DataFrame]) -> plt.Figure:
    """One panel per day (`ukv_power_summary.fleet_day`): the metered fleet output and each
    source's median and 2.5-97.5 % range, as a share of capacity.
    """
    figure, axes = plt.subplots(
        1, len(days), figsize=(5.5 * len(days), 3.8), sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for axis, (title, frame) in zip(axes, days.items()):
        hours = frame.index.hour + frame.index.minute / 60
        for model, colour, name in ((summary.COARSE, COARSE_COLOUR, "ERA5"),
                                    (summary.FINE, FINE_COLOUR, "UKV")):
            axis.fill_between(hours, frame[f"{model} low"], frame[f"{model} high"],
                              color=colour, alpha=0.2, linewidth=0)
            axis.plot(hours, frame[f"{model} median"], color=colour, label=f"{name} median")
        axis.plot(hours, frame.metered, color=INK, linewidth=1.5, label="metered")
        hour_axis(axis)
        titles(axis, title, "fleet scored that half hour; range: sum of 2.5 and 97.5 % quantiles")
    axes[0].set_ylabel("output, % of capacity")
    axes[0].legend(fontsize=8)
    return figure


@credited(*CREDITS, "repd", "emodnet")
def plot_unit_map(units: pd.DataFrame) -> plt.Figure:
    """Each unit's gap over the year on a map, the marker area by its capacity."""
    figure, axis = uk_map(
        "Where UKV helps", "unit's CRPS on UKV minus on ERA5 (10 and 100 m wind); "
        "orange: UKV better, teal: ERA5 better",
    )
    import cartopy.crs as ccrs

    norm = bias_norm(units.gap)
    # The largest gaps on top
    order = units.gap.abs().sort_values().index
    shown = units.loc[order]
    points = axis.scatter(
        shown.lon, shown.lat, s=8 + shown.capacity / 4, c=shown.gap, cmap=GAP_CMAP,
        norm=norm, edgecolor=INK, linewidth=0.3, transform=ccrs.PlateCarree(), zorder=3,
    )
    figure.colorbar(points, ax=axis, shrink=0.6, label="UKV minus ERA5, % of capacity")
    return figure
