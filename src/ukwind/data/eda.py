"""Figures the exploration notebooks share (ERA5, MIDAS, UKV), drawn in the house style.

These draw only. Each dataset's `plots` module wraps them with its own data credit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ukwind import style


@dataclass
class Panel:
    """One map of `field_maps`: a 2-D field with `latitude` / `longitude` coordinates."""
    field: Any
    title: str
    label: str
    cmap: Any = None   # the sequential teal map
    vmin: float | None = None
    vmax: float | None = None
    subtitle: str | None = None


def field_maps(
    panels: list[Panel],
    extent: list[float],
    width: float = 6.5,
    height: float = 7.5,
) -> plt.Figure:
    """Side-by-side UK maps, each field on its own colour scale."""
    import cartopy.crs as ccrs

    figure = plt.figure(figsize=(width * len(panels), height), constrained_layout=True)
    for index, panel in enumerate(panels, start=1):
        axis = style.uk_axis(figure, 1, len(panels), index, land=False, extent=extent)
        mesh = axis.pcolormesh(
            panel.field["longitude"], panel.field["latitude"], panel.field.values,
            cmap=panel.cmap or style.SEQUENTIAL_CMAP, vmin=panel.vmin, vmax=panel.vmax,
            shading="auto", transform=ccrs.PlateCarree(), zorder=0,
        )
        # The default coast is too faint on a filled field
        axis.coastlines("50m", linewidth=0.6, color=style.INK_SECONDARY)
        figure.colorbar(mesh, ax=axis, shrink=0.6, label=panel.label)
        style.titles(axis, panel.title, panel.subtitle)
    return figure


def through_time(hourly: pd.Series, what: str) -> plt.Figure:
    """Four panels of an hourly mean speed series: daily values, mean by hour, month and year."""
    daily = hourly.resample("1D").mean()
    smooth = daily.rolling(91, center=True, min_periods=30).mean()
    figure, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    (by_day, by_hour), (by_month, by_year) = axes
    by_day.plot(daily.index, daily, color=style.TEAL, linewidth=0.5)
    by_day.plot(smooth.index, smooth, color=style.ORANGE, linewidth=1.6, label="91-day mean")
    by_day.legend()
    style.titles(by_day, f"Daily {what}")

    cycles = [
        (by_hour, hourly.index.hour, "By hour of day", "Hour [UTC]"),
        (by_month, hourly.index.month, "By month", "Month"),
        (by_year, hourly.index.year, "By year", "Year"),
    ]
    for axis, period, title, xlabel in cycles:
        cycle = hourly.groupby(period).mean()
        axis.plot(
            cycle.index, cycle.values, color=style.TEAL, marker="o", markersize=5, linewidth=2,
        )
        axis.set_xlabel(xlabel)
        style.titles(axis, title)
    by_month.set_xticks(range(1, 13), style.MONTH_LABELS)
    for axis in axes.flat:
        axis.set_ylabel(f"Speed [{style.SPEED_UNIT}]")
    return figure


def speed_and_direction(
    speed: pd.Series,
    direction: pd.Series,
    count_label: str,
    max_speed: float = 30,
) -> plt.Figure:
    """Histogram of speed, and the share of values from each 10° direction sector."""
    figure = plt.figure(figsize=(13, 4.8), constrained_layout=True)
    histogram = figure.add_subplot(1, 2, 1)
    histogram.hist(speed.dropna(), bins=np.arange(0, max_speed + 0.5, 0.5), color=style.TEAL)
    histogram.set_xlabel(f"Speed [{style.SPEED_UNIT}]")
    histogram.set_ylabel(count_label)
    style.titles(histogram, "Speed")

    rose = figure.add_subplot(1, 2, 2, projection="polar")
    counts, edges = np.histogram(direction.dropna(), bins=np.arange(0, 361, 10))
    rose.bar(
        np.radians(edges[:-1] + 5),
        counts / counts.sum(),
        width=np.radians(10),
        color=style.TEAL,
        edgecolor="white",
    )
    rose.set_theta_zero_location("N")
    rose.set_theta_direction(-1)
    rose.set_title("Direction (from)", loc="center", pad=14)
    return figure
