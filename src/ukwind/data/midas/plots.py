"""Figures for `midas_eda.ipynb`, in the house style of `ukwind.style`.

Pure functions from the frames of `ukwind.data.midas.summary` to a Figure.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from ukwind import style
from ukwind.data import eda


@style.credited("midas")
def plot_distributions(midas: pd.DataFrame) -> plt.Figure:
    """Histogram of observed speed, and the share of observations from each direction."""
    return eda.speed_and_direction(
        midas.wind_speed_m_s, midas.wind_direction, "Station-hours", max_speed=40,
    )


@style.credited("midas")
def plot_through_time(network: pd.Series) -> plt.Figure:
    """The mean speed over the reporting stations: daily, and by hour of day, month and year."""
    return eda.through_time(network, "mean over the stations")


@style.credited("midas")
def plot_station_maps(stations: pd.DataFrame) -> plt.Figure:
    """Where the stations are, coloured by mean speed and by elevation."""
    located = stations.dropna(subset=["latitude", "longitude"])
    panels = [
        ("mean_speed_m_s", "Mean speed", f"Mean speed [{style.SPEED_UNIT}]", style.SEQUENTIAL_CMAP),
        ("height", "Station elevation", "Elevation [m]", "terrain"),
    ]
    figure = plt.figure(figsize=(13, 6), constrained_layout=True)
    for index, (column, title, label, cmap) in enumerate(panels, start=1):
        axis = style.uk_axis(figure, 1, len(panels), index)
        values = located[column]
        dots = axis.scatter(
            located.longitude, located.latitude, c=values,
            cmap=cmap, vmin=0, vmax=values.quantile(0.98),
            s=14, edgecolor="white", linewidth=0.3, transform=axis.projection, zorder=3,
        )
        figure.colorbar(dots, ax=axis, shrink=0.6, label=label, extend="max")
        style.titles(axis, title, f"{len(located):,} stations")
    return figure
