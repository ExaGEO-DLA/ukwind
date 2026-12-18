"""Figures for `ukv_eda.ipynb`, in the house style of `ukwind.style`.

Pure functions from the frames and fields of `ukwind.data.ukv.summary` to a Figure.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from ukwind import style
from ukwind.data import eda
from ukwind.data.ukv.summary import EXTENT


SPEED_LABEL = f"10 m wind speed [{style.SPEED_UNIT}]"
ARROW_EVERY = 18   # grid cells between arrows: one every 36 km


@style.credited("ukv")
def plot_coverage(coverage: pd.DataFrame) -> plt.Figure:
    """Share of the 3-hourly runs on disk per month (`summary.monthly_coverage`), labelled where
    below 100 %.
    """
    figure, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
    mesh = axis.pcolormesh(
        coverage.columns,
        coverage.index,
        coverage.values,
        cmap=style.SEQUENTIAL_CMAP,
        vmin=0,
        vmax=1,
        shading="nearest",
    )
    for (year, month), share in coverage.stack().items():
        if share < 0.995:
            ink = "white" if share > 0.6 else style.INK
            axis.text(month, year, f"{share:.0%}", ha="center", va="center", fontsize=7, color=ink)
    axis.set_xticks(range(1, 13), style.MONTH_LABELS)
    axis.set_yticks(coverage.index)
    axis.invert_yaxis()
    axis.grid(False)
    figure.colorbar(mesh, ax=axis, label="Share of runs")
    style.titles(axis, "Share of 3-hourly runs downloaded", "Labels: months below 100 %")
    return figure


@style.credited("ukv", "midas")
def plot_constants(constants: xr.Dataset, positions: pd.DataFrame) -> plt.Figure:
    """Model orography (land only) and land fraction, with the MIDAS stations as dots."""
    orography = constants.orography.where(constants.land_fraction > 0)
    panels = [
        eda.Panel(orography, "Model orography", "Model orography [m]", "terrain", 0, 1100),
        eda.Panel(constants.land_fraction, "Land fraction", "Land fraction", vmin=0, vmax=1),
    ]
    figure = eda.field_maps(panels, EXTENT, width=7, height=6.6)
    for axis in figure.axes[::2]:   # every map is followed by its colour bar
        axis.scatter(
            positions.longitude,
            positions.latitude,
            s=4,
            color=style.INK,
            transform=axis.projection,
        )
    return figure


@style.credited("ukv")
def plot_wind_field(fields: xr.Dataset, title: str, subtitle: str | None = None) -> plt.Figure:
    """Speed as colour, with arrows pointing downwind every 36 km."""
    panel = eda.Panel(fields.speed, title, SPEED_LABEL, subtitle=subtitle)
    figure = eda.field_maps([panel], EXTENT, width=9, height=7.8)
    axis = figure.axes[0]
    sparse = fields.isel(y=slice(None, None, ARROW_EVERY), x=slice(None, None, ARROW_EVERY))
    from_direction = np.radians(sparse.direction.values)
    axis.quiver(
        sparse.longitude.values,
        sparse.latitude.values,
        -np.sin(from_direction),
        -np.cos(from_direction),
        transform=axis.projection,
        color=style.INK,
        scale=40,
        width=0.002,
    )
    return figure


@style.credited("ukv")
def plot_climatology(sample: xr.Dataset) -> plt.Figure:
    """Mean and 99th percentile of analysed speed over the sample of `summary.climatology`."""
    note = f"{sample.attrs['runs']} analyses (00/12 UTC, 1st and 15th of each month)"
    panels = [
        eda.Panel(sample["mean"], "Mean speed", f"Mean speed [{style.SPEED_UNIT}]", subtitle=note),
        eda.Panel(
            sample["p99"],
            "99th percentile",
            f"99th percentile [{style.SPEED_UNIT}]",
            subtitle=note,
        ),
    ]
    return eda.field_maps(panels, EXTENT, width=7, height=6.6)


@style.credited("ukv")
def plot_distributions(analyses: pd.DataFrame) -> plt.Figure:
    """Histogram of UKV speed at the stations, and the share of values from each direction."""
    return eda.speed_and_direction(
        analyses.ukv_wind_speed_m_s, analyses.ukv_wind_direction, "Station-hours",
    )


@style.credited("ukv")
def plot_through_time(network: pd.Series) -> plt.Figure:
    """The mean speed over the stations: daily, and by hour of day, month and year."""
    return eda.through_time(network, "mean over the stations")


@style.credited("ukv")
def plot_change_by_hour(change: pd.Series, year: int) -> plt.Figure:
    """Mean absolute hour-to-hour change per UTC hour; the hours a new run starts are in orange."""
    new_run = change.index % 3 == 0
    figure, axis = plt.subplots(figsize=(11, 4), constrained_layout=True)
    axis.bar(change.index[~new_run], change[~new_run], color=style.TEAL, label="within a run")
    axis.bar(change.index[new_run], change[new_run], color=style.ORANGE, label="new run starts")
    axis.set_xticks(range(0, 24, 3))
    axis.set_xlabel("Hour [UTC]")
    axis.set_ylabel(f"Mean |change| [{style.SPEED_UNIT}]")
    axis.legend(loc="upper left")
    style.titles(axis, f"Hour-to-hour change in UKV station speed, {year}")
    return figure
