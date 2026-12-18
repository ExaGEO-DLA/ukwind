"""Figures for `era5_eda.ipynb`, in the house style of `ukwind.style`.

Pure functions from the frames and fields of `ukwind.data.era5.summary` to a Figure.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

from ukwind import style
from ukwind.data import eda
from ukwind.data.era5 import summary


SPEED_LABEL = f"10 m wind speed [{style.SPEED_UNIT}]"


@style.credited("era5")
def plot_hour(fields: xr.Dataset, extent: list[float]) -> plt.Figure:
    """Speed and direction over the box at one hour (`summary.hour`)."""
    when = f"{pd.Timestamp(fields.time.values):%Y-%m-%d %H:%M} UTC"
    panels = [
        eda.Panel(fields.speed, "Speed", SPEED_LABEL, subtitle=when),
        eda.Panel(
            fields.direction,
            "Direction",
            "Direction the wind blows from [°]",
            "twilight",
            0,
            360,
            when,
        ),
    ]
    return eda.field_maps(panels, extent, height=5.6)


@style.credited("era5")
def plot_distributions(sample: pd.DataFrame) -> plt.Figure:
    """Histograms of speed and of the two components, and how the components relate."""
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    speed, components, relation = axes
    speed.hist(sample.speed, bins=60, color=style.TEAL)
    speed.set_xlabel(SPEED_LABEL)
    speed.set_ylabel("Grid-cell hours in the sample")
    style.titles(speed, "Speed")

    components.hist(sample.u10, bins=60, color=style.TEAL, alpha=0.7, label="u10 (eastward)")
    components.hist(sample.v10, bins=60, color=style.ORANGE, alpha=0.7, label="v10 (northward)")
    components.set_xlabel(f"Component [{style.SPEED_UNIT}]")
    components.legend()
    style.titles(components, "Components")

    hexes = relation.hexbin(sample.u10, sample.v10, gridsize=50, bins="log", mincnt=1,
                            cmap=style.SEQUENTIAL_CMAP, linewidths=0)
    figure.colorbar(hexes, ax=relation, label="Grid-cell hours (log scale)")
    relation.set_xlabel(f"u10 [{style.SPEED_UNIT}]")
    relation.set_ylabel(f"v10 [{style.SPEED_UNIT}]")
    relation.set_aspect("equal")
    style.titles(relation, "u10 against v10")
    return figure


@style.credited("era5")
def plot_through_time(regional: pd.Series) -> plt.Figure:
    """The mean speed over the box: daily, and by hour of day, month and year."""
    return eda.through_time(regional, "mean over the box")


@style.credited("era5")
def plot_climate(stats: xr.Dataset, extent: list[float]) -> plt.Figure:
    """Mean speed, its standard deviation, and the prevailing direction per grid cell."""
    panels = [
        eda.Panel(stats.mean_speed, "Mean speed", SPEED_LABEL),
        eda.Panel(
            stats.std_speed, "Standard deviation", f"Standard deviation [{style.SPEED_UNIT}]",
        ),
        eda.Panel(summary.prevailing_direction(stats), "Prevailing direction",
                  "Direction of the mean wind [°]", "twilight", 0, 360),
    ]
    return eda.field_maps(panels, extent, width=5.6, height=4.9)


@style.credited("era5")
def plot_maximum(stats: xr.Dataset, extent: list[float]) -> plt.Figure:
    """The highest hourly speed of the record in each grid cell."""
    panel = eda.Panel(
        stats.max_speed,
        "Highest hourly speed",
        SPEED_LABEL,
        subtitle="Maximum over the whole record",
    )
    return eda.field_maps([panel], extent, width=8, height=6.6)
