"""Figures for `power_forecast_quantiles.ipynb`, in the house style of `ukwind.style`.

Pure functions from the frames of `ukwind.energy.forecast_quantiles_summary` to a Figure. Each
forecast system keeps its colour and marker of the power verification
(`ukwind.validation.ensemble_plots.SYSTEM_STYLES`); the forest is drawn solid and the fitted
curves dashed. At the fleet, the forest with the units correlated is solid, together
dash-dotted and independent dotted.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ukwind.energy import forecast_quantiles_summary as summary
from ukwind.style import credited, titles, zero_line
from ukwind.validation.ensemble_plots import SYSTEM_STYLES


CREDITS = ("ecmwf", "aifs", "era5", "elexon", "neso", "twp")
LINESTYLES = {
    "forest": "-", "curve": "--", "forest correlated": "-", "forest together": "-.",
    "forest independent": ":",
}
SYSTEMS = [*summary.SYSTEMS, summary.REFERENCE]
MODEL_LABELS = summary.MODELS
# The system and model of each label of `summary.LABELS`
OF_LABEL = {
    label: (key.split(" ", 1)[0], key.split(" ", 1)[1]) for key, label in summary.LABELS.items()
}


def _style(label: str) -> dict:
    system, model = OF_LABEL[label]
    style = SYSTEM_STYLES[system]
    return {"color": style["color"], "marker": style["marker"], "linestyle": LINESTYLES[model]}


@credited(*CREDITS)
def plot_by_day(panels: dict[str, pd.DataFrame]) -> plt.Figure:
    """CRPS % by forecast day of each forecast, a panel per frame of `summary.scores(...,
    by=["day"])` (e.g. at each unit and for the fleet).
    """
    figure, axes = plt.subplots(
        1, len(panels), figsize=(6.2 * len(panels), 4.4), constrained_layout=True,
        squeeze=False,
    )
    for axis, (title, scores) in zip(axes[0], panels.items()):
        for label in scores.index.get_level_values("system").unique():
            rows = scores.xs(label, level="system")
            axis.plot(rows.index, rows["CRPS %"], label=label, lw=1.6, ms=4, **_style(label))
        axis.set_xticks(sorted(scores.index.get_level_values("day").unique()))
        axis.set_xlabel("Forecast day")
        axis.set_ylabel("CRPS, % of metered output")
        titles(axis, title, "solid: forest; dashed: fitted curves")
        axis.legend(fontsize=7, loc="upper left")
    return figure


@credited(*CREDITS)
def plot_gains(gains: pd.DataFrame, title: str) -> plt.Figure:
    """The forest's CRPS % minus the curves' by forecast day, with its 90 % interval, a line per
    forecast (`summary.forest_gains(..., by=["day"])`).
    """
    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    labels = list(gains.index.get_level_values("forecast").unique())
    offsets = np.linspace(-0.15, 0.15, len(labels))
    for offset, label in zip(offsets, labels):
        rows = gains.xs(label, level="forecast")
        style = _style(label)
        axis.errorbar(
            rows.index + offset, rows["forest minus curve"],
            yerr=[rows["forest minus curve"] - rows.low, rows.high - rows["forest minus curve"]],
            color=style["color"], marker=style["marker"], linestyle=style["linestyle"],
            capsize=3, ms=4, lw=1.4, label=label,
        )
    zero_line(axis)
    axis.set_xticks(sorted(gains.index.get_level_values("day").unique()))
    axis.set_xlabel("Forecast day")
    axis.set_ylabel("Forest minus curves, CRPS % of metered output")
    axis.legend(fontsize=7)
    titles(axis, title, "negative: the forest is better; 90 % interval, start dates resampled")
    return figure


@credited(*CREDITS)
def plot_pit(histograms: pd.DataFrame) -> plt.Figure:
    """PIT histograms at each unit, a panel per forecast system: the forest's and the curves'
    (`summary.pit_histograms`).
    """
    figure, axes = plt.subplots(
        1, len(SYSTEMS), figsize=(4.2 * len(SYSTEMS), 3.4), constrained_layout=True, sharey=True,
    )
    width = 0.045
    for axis, system in zip(axes, SYSTEMS):
        for shift, model in ((-width / 2, "forest"), (width / 2, "curve")):
            label = summary.LABELS[f"{system} {model}"]
            if label not in histograms:
                continue
            colour = SYSTEM_STYLES[system]["color"]
            filled = model == "forest"
            axis.bar(
                histograms.index + shift, histograms[label], width=width,
                color=colour if filled else "none", edgecolor=colour, lw=1.0,
                label=MODEL_LABELS[model],
            )
        axis.axhline(1 / len(histograms), color="black", lw=0.8, ls=":")
        axis.set_xlabel("PIT")
        titles(axis, summary.forecast_summary.LABELS[system])
        axis.legend(fontsize=7)
    axes[0].set_ylabel("Share of cases")
    figure.suptitle("Calibration at each unit", x=0, ha="left", fontweight="bold")
    return figure

