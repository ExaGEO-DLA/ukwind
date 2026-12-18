"""Figures for `power_input_sets.ipynb`, in the house style of `ukwind.style`.

Pure functions from the frames of `ukwind.energy.input_sets_summary` to a Figure. The sets of
wind alone go from light to dark teal as they add heights; the sets with the stability of the
air are orange; the inputs of the model comparison grey.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ukwind.energy import input_sets_summary as summary
from ukwind.style import (
    INK_MUTED, ORANGE, REFERENCE_GREY, SEQUENTIAL_CMAP, TEAL_RAMP, credited, hour_axis,
    month_axis, titles, zero_line,
)


CREDITS = ("era5", "elexon", "neso", "twp")
LOCATIONS = ["all", "onshore", "offshore"]
COLOURS = {
    "hub wind": TEAL_RAMP[1],
    "10 and 100 m wind": TEAL_RAMP[2],
    "10 m and pressure-level wind": TEAL_RAMP[3],
    "whole wind profile": TEAL_RAMP[5],
    "profile and stability": ORANGE,
    "everything, with hub wind and shear": "#a8431b",
    "inputs of the model comparison": REFERENCE_GREY,
}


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
        "CRPS of the forest on each set of inputs", x=0, ha="left", fontweight="bold",
    )
    return figure


@credited(*CREDITS)
def plot_steps(steps: pd.DataFrame) -> plt.Figure:
    """Each step's gap in CRPS with its 95 % interval, a marker per location."""
    names = list(dict.fromkeys(steps.index.get_level_values("step")))
    figure, axis = plt.subplots(figsize=(10, 0.55 * len(names) + 1.6), constrained_layout=True)
    positions = np.arange(len(names))[::-1]
    markers = {"all": ("o", "black"), "onshore": ("s", TEAL_RAMP[4]), "offshore": ("D", ORANGE)}
    for offset, location in zip((0.2, 0.0, -0.2), LOCATIONS):
        rows = steps.xs(location, level="location").reindex(names)
        marker, colour = markers[location]
        axis.errorbar(
            rows.gap, positions + offset, xerr=[rows.gap - rows.low, rows.high - rows.gap],
            fmt=marker, color=colour, capsize=3, markersize=5, label=location,
        )
    zero_line(axis, vertical=True)
    axis.set_yticks(positions, names)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("CRPS of the first set minus the second's, % of capacity")
    axis.legend(loc="lower right", fontsize=8)
    titles(
        axis, "What each set adds",
        "negative: the first set is better; 95 % interval, days resampled",
    )
    return figure


@credited(*CREDITS)
def plot_by_month(by_month: pd.DataFrame) -> plt.Figure:
    """CRPS per test month and set, relative to the hub-wind set's."""
    reference = summary.LABELS["hub"]
    figure, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for label in by_month.columns.drop("half hours"):
        axis.plot(
            by_month.index, by_month[label] - by_month[reference], color=COLOURS[label],
            marker="o", markersize=4, label=label,
        )
    month_axis(axis)
    axis.set_ylabel("CRPS minus the hub wind's, % of capacity")
    axis.legend(fontsize=8, ncols=2)
    titles(axis, "By month", "each month predicted from the months before it")
    return figure


@credited(*CREDITS)
def plot_gain_by_hour(gains: pd.DataFrame, title: str) -> plt.Figure:
    """A step's CRPS gap by hour of the day (UTC), a line per location."""
    figure, axis = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
    for location, colour in (("onshore", TEAL_RAMP[4]), ("offshore", ORANGE)):
        axis.plot(gains.index, gains[location], color=colour, marker="o", markersize=3,
                  label=location)
    zero_line(axis)
    hour_axis(axis)
    axis.set_ylabel("CRPS gap, % of capacity")
    axis.legend(fontsize=8)
    titles(axis, title, "negative: the inputs help; hour of the day, UTC")
    return figure


@credited(*CREDITS)
def plot_importances(importances: pd.DataFrame) -> plt.Figure:
    """Mean importance of each input [%] per set, as a grid; blank where a set lacks it."""
    values = importances.to_numpy(dtype=float)
    figure, axis = plt.subplots(
        figsize=(1.3 * values.shape[1] + 3, 0.28 * values.shape[0] + 1.5),
        constrained_layout=True,
    )
    image = axis.imshow(
        np.ma.masked_invalid(values), cmap=SEQUENTIAL_CMAP, aspect="auto",
        vmin=0, vmax=np.nanpercentile(values, 98),
    )
    for (row, column), value in np.ndenumerate(values):
        if np.isfinite(value):
            colour = "white" if value > 0.6 * image.norm.vmax else "black"
            axis.text(column, row, f"{value:.1f}", ha="center", va="center", fontsize=7,
                      color=colour)
    axis.set_xticks(range(values.shape[1]), importances.columns, rotation=30, ha="right")
    axis.set_yticks(range(values.shape[0]), importances.index, fontsize=8)
    axis.grid(False)
    figure.colorbar(image, ax=axis, label="importance, %", shrink=0.6)
    titles(axis, "What each forest uses", "mean over the ten test months; inputs that are "
           "closely related share their importance")
    axis.tick_params(axis="x", labelcolor=INK_MUTED)
    return figure
