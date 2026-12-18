"""Figures for `power_quantiles.ipynb`, in the house style of `ukwind.style`.

Pure functions from the frames of `ukwind.energy.quantile_summary` to a Figure. Grey is the
TWP curve; violet the models of the hub wind alone, per farm (the fitted curves, dashed where
a month is held out, and the binned quantiles and IDR in lighter shades); teal the forests;
orange CatBoost.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ukwind.energy import quantile_models
from ukwind.energy import quantile_summary as summary
from ukwind.style import (
    INK_MUTED, ORANGE, REFERENCE_GREY, TEAL, VIOLET, credited, month_axis, titles, zero_line,
)


CREDITS = ("era5", "elexon", "neso", "twp")
LIGHT_VIOLET = "#a99cf0"
DARK_VIOLET = "#3b2d8f"
LIGHT_TEAL = "#74b3c4"
LIGHT_ORANGE = "#f4a582"
LOCATIONS = ["all", "onshore", "offshore"]
# Colour and line style of each model (`summary.LABELS`)
MODEL_STYLES = {
    "TWP curve": (REFERENCE_GREY, ":"),
    "fitted curve, month held out": (VIOLET, "--"),
    "fitted curve, months before": (VIOLET, "-"),
    "binned quantiles": (LIGHT_VIOLET, "-"),
    "IDR": (DARK_VIOLET, "-"),
    "forest, hub wind": (LIGHT_TEAL, "-"),
    "forest": (TEAL, "-"),
    "CatBoost, one model": (ORANGE, "-"),
    "CatBoost, per unit": (LIGHT_ORANGE, "-"),
}
UNIT_POINT_AREA = 0.25
# Top of the rank histograms' axis: higher bars are cut there and labelled with their value
RANK_TOP = 2.5


@credited(*CREDITS)
def plot_scores(scores: pd.DataFrame, column: str = "CRPS %") -> plt.Figure:
    """One bar per model of `summary.scores`, a panel per location."""
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True, constrained_layout=True)
    for axis, location in zip(axes, LOCATIONS):
        values = scores.loc[location, column]
        positions = np.arange(len(values))[::-1]
        colours = [MODEL_STYLES[model][0] for model in values.index]
        axis.barh(positions, values.to_numpy(), color=colours, height=0.6)
        for position, value in zip(positions, values.to_numpy()):
            axis.text(value, position, f" {value:.1f}", va="center", fontsize=9)
        axis.set_yticks(positions, values.index if location == "all" else [])
        axis.grid(axis="y", visible=False)
        units = int(scores.loc[location, "units"].iloc[0])
        titles(axis, location.capitalize(), f"{units} units")
        axis.set_xlabel(f"{column.removesuffix(' %')}, % of capacity")
    figure.suptitle(
        f"{column.removesuffix(' %')} of each model, over the same half hours",
        x=0, ha="left", fontweight="bold",
    )
    return figure


@credited(*CREDITS)
def plot_gaps(gaps: dict[str, pd.DataFrame]) -> plt.Figure:
    """Each model's CRPS minus a reference's with its 95 % interval, per location: one panel
    per reference (`summary.gaps` keyed by the reference's code).
    """
    figure, axes = plt.subplots(
        1, len(gaps), figsize=(6.5 * len(gaps), 3.8), sharey=True, constrained_layout=True,
    )
    positions = np.arange(len(LOCATIONS))[::-1]
    for axis, (reference, frame) in zip(np.atleast_1d(axes), gaps.items()):
        models = list(dict.fromkeys(frame.index.get_level_values("model")))
        offsets = np.linspace(-0.25, 0.25, len(models))
        for offset, model in zip(offsets, models):
            rows = frame.xs(model, level="model").reindex(LOCATIONS)
            axis.errorbar(
                rows.gap, positions + offset,
                xerr=[rows.gap - rows.low, rows.high - rows.gap], fmt="o",
                color=MODEL_STYLES[model][0], capsize=3, label=model,
            )
        zero_line(axis, vertical=True)
        axis.set_yticks(positions, LOCATIONS)
        axis.grid(axis="y", visible=False)
        axis.set_xlabel("CRPS minus the reference's, % of capacity")
        axis.legend(loc="lower left", fontsize=8)
        titles(
            axis, f"Against the {summary.LABELS[reference]}",
            "negative is better; 95 % interval, days resampled",
        )
    return figure


@credited(*CREDITS)
def plot_by_month(by_month: pd.DataFrame) -> plt.Figure:
    """Mean CRPS per test month and model."""
    figure, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for model in by_month.columns.drop("half hours"):
        colour, line = MODEL_STYLES[model]
        axis.plot(
            by_month.index, by_month[model], color=colour, linestyle=line, marker="o",
            markersize=4, label=model,
        )
    month_axis(axis)
    axis.set_ylabel("CRPS, % of capacity")
    axis.legend(fontsize=8)
    titles(axis, "CRPS by month", "each month predicted from the months before it")
    return figure


@credited(*CREDITS)
def plot_units(units: pd.DataFrame, model: str, reference: str) -> plt.Figure:
    """Each unit's CRPS with `model` against `reference`'s (labels of `summary.LABELS`)."""
    figure, axis = plt.subplots(figsize=(6, 5.5), constrained_layout=True)
    for location, colour in (("onshore", TEAL), ("offshore", ORANGE)):
        rows = units[units.location == location]
        axis.scatter(
            rows[reference], rows[model], s=rows.capacity * UNIT_POINT_AREA + 6,
            color=colour, alpha=0.7, label=location,
        )
    top = float(np.nanmax(units[[reference, model]].to_numpy())) * 1.05
    axis.plot([0, top], [0, top], color=INK_MUTED, linewidth=0.8)
    axis.set_xlim(0, top)
    axis.set_ylim(0, top)
    axis.set_xlabel(f"CRPS, {reference}, % of capacity")
    axis.set_ylabel(f"CRPS, {model}, % of capacity")
    axis.legend(loc="upper left", fontsize=8)
    titles(axis, "Each unit", f"below the line: {model} better; area: capacity")
    return figure


@credited(*CREDITS)
def plot_rank_histogram(histogram: pd.DataFrame, location: str = "all") -> plt.Figure:
    """Share of half hours between consecutive quantiles over the share a calibrated model
    would have, per quantile model (`summary.rank_histogram`).
    """
    labels = list(summary.QUANTILE_MODELS.values())
    columns = 3
    rows = int(np.ceil(len(labels) / columns))
    figure, axes = plt.subplots(
        rows, columns, figsize=(13, 3.2 * rows), sharex=True, sharey=True,
        constrained_layout=True,
    )
    expected = histogram.loc[("expected", "calibrated")].to_numpy()
    positions = np.arange(len(expected))
    for axis, label in zip(axes.ravel(), labels):
        ratios = histogram.loc[(location, label)].to_numpy() / expected
        axis.bar(
            positions, np.minimum(ratios, RANK_TOP), color=MODEL_STYLES[label][0], width=0.85,
        )
        for position in np.flatnonzero(ratios > RANK_TOP):
            axis.text(
                position, RANK_TOP * 0.97, f"{ratios[position]:.1f}", ha="center", va="top",
                fontsize=8, color="white", rotation=90,
            )
        axis.axhline(1, color=INK_MUTED, linewidth=0.8)
        axis.set_ylim(0, RANK_TOP)
        ends = [0, len(positions) // 2, len(positions) - 1]
        axis.set_xticks(ends, ["below all", "middle", "above all"])
        axis.grid(axis="x", visible=False)
        titles(axis, label)
    for axis in axes[:, 0]:
        axis.set_ylabel("Observed over calibrated")
    figure.suptitle(
        f"Where the metered output falls among the quantiles ({location} units)",
        x=0, ha="left", fontweight="bold",
    )
    return figure


@credited(*CREDITS)
def plot_unit_window(window: pd.DataFrame, name: str, model: str) -> plt.Figure:
    """One unit over a window (`summary.unit_window`): `model`'s quantiles as bands and its
    median, the fitted curve (months before) and the metered output.
    """
    label = summary.QUANTILE_MODELS[model]
    colour = MODEL_STYLES[label][0]
    figure, axis = plt.subplots(figsize=(13, 4), constrained_layout=True)
    columns = [f"{model}_{column}" for column in quantile_models.QUANTILE_COLUMNS]
    quantiles = window[columns].to_numpy()
    count = quantile_models.QUANTILE_COUNT
    for low, alpha in ((0, 0.2), (count // 4, 0.4)):
        axis.fill_between(
            window.index, quantiles[:, low], quantiles[:, count - 1 - low], color=colour,
            alpha=alpha, linewidth=0,
        )
    median = quantiles[:, count // 2 - 1:count // 2 + 1].mean(axis=1)
    axis.plot(window.index, median, color=colour, linewidth=1.2, label=f"{label}: median")
    axis.plot(
        window.index, window.fitted_ordered_mw, color=VIOLET, linewidth=1,
        label="fitted curve, months before",
    )
    axis.plot(
        window.index, window.metered_mw, color="black", linewidth=1, label="Elexon metered",
    )
    axis.set_ylabel("Output, % of capacity")
    axis.legend(loc="upper right", fontsize=8, ncols=3)
    levels = quantile_models.QUANTILES
    titles(
        axis, name,
        f"bands: {levels[0]:.1%}–{levels[-1]:.1%} and {levels[count // 4]:.1%}–"
        f"{levels[count - 1 - count // 4]:.1%} quantiles; gaps are half hours not scored",
    )
    return figure


@credited(*CREDITS)
def plot_importances(importances: pd.DataFrame) -> plt.Figure:
    """Mean importance of each input per model that reports it (`summary.importances`)."""
    labels = list(importances.columns)
    figure, axes = plt.subplots(
        1, len(labels), figsize=(4 * len(labels), 4.5), sharey=True, constrained_layout=True,
    )
    order = importances.mean(axis=1).sort_values().index
    for axis, model in zip(np.atleast_1d(axes), labels):
        values = importances[model].reindex(order).fillna(0)
        colour = MODEL_STYLES.get(model, (TEAL, "-"))[0]
        axis.barh(values.index, values.to_numpy(), color=colour, height=0.6)
        axis.grid(axis="y", visible=False)
        axis.set_xlabel("Importance, %")
        titles(axis, model, "mean over the months (and units)")
    return figure
