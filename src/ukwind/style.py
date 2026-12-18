"""The house style every ukwind figure shares: palette, rcParams, titles, UK map axes, data credits.

Plot modules decorate their figure functions with `styled` or `credited`, so a notebook
never sets rcParams or colours itself. Teal is the data, orange the summary or comparison;
the diverging map is teal (negative) to red (positive) around a grey midpoint.
"""

from __future__ import annotations

import functools
import textwrap
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


SPEED_UNIT = "m/s"
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
UK_EXTENT = [-9.5, 3.5, 49.5, 61.5]  # west, east, south, north

# Ink and chrome
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
LAND = "#f4f3ef"
# Series: teal for data, orange for the summary (binned median, highlights), violet for a third
TEAL = "#1f6f8b"
ORANGE = "#eb6834"
VIOLET = "#6250d6"
REFERENCE_GREY = "#6f6e69"
# One-hue sequential ramp (magnitude) and a teal <-> red diverging map with a grey midpoint (bias)
TEAL_RAMP = ["#d5ebef", "#a9d3dd", "#74b3c4", "#3f8ea6", "#1f6f8b", "#17566e", "#0f3d50"]
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("ukwind_teals", TEAL_RAMP)
BIAS_CMAP = LinearSegmentedColormap.from_list(
    "ukwind_bias", ["#0f3d50", "#3f8ea6", "#a9d3dd", "#f0efec", "#f4b4b3", "#e34948", "#9a2425"]
)
SEA_CMAP = LinearSegmentedColormap.from_list("ukwind_sea", ["#ffffff", "#d6d5cf"])

RC = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 22,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "font.size": 10,
    "legend.frameon": False,
    "legend.fontsize": 9,
}

# Short attribution for the line under each figure. Each notebook ends with the full wording
# the licences ask for (ECMWF CC BY 4.0, Copernicus, Elexon BMRS, OGL, ...)
CREDITS = {
    "ecmwf": "ECMWF open data (CC BY 4.0)",
    "aifs": "AIFS ENS v2 run locally (ECMWF, CC BY 4.0)",
    "era5": "ERA5 (Copernicus C3S, CC BY 4.0)",
    "cerra": "CERRA (Copernicus C3S, CC BY 4.0, regridded)",
    "midas": "MIDAS Open (Met Office, OGL)",
    "ukv": "UKV (Met Office, CC BY-NC-SA 4.0)",
    "ukv_heights": "UKV height levels (© Crown copyright, Met Office, CC BY-SA 4.0)",
    "elexon": "BMRS © Elexon",
    "neso": "NESO Open Data",
    "repd": "REPD (DESNZ, OGL)",
    "emodnet": "EMODnet (CETMAR, CC BY 4.0)",
    "twp": "thewindpower.net (licensed)",
}
# Characters of the 7 pt credit line per inch of figure width
CREDIT_CHARS_PER_INCH = 17


def styled(function: Callable[..., plt.Figure]) -> Callable[..., plt.Figure]:
    """Draw the figure under the house style without changing global rcParams."""
    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> plt.Figure:
        with plt.rc_context(RC):
            return function(*args, **kwargs)
    return wrapper


def credit(figure: plt.Figure, *sources: str) -> plt.Figure:
    """Add the short data credit under the figure (inline and tight saves include it)."""
    line = "Data: " + " · ".join(CREDITS[source] for source in sources)
    # Wrapped to the figure's width, so that a tight save does not widen the figure for it
    width = int(figure.get_figwidth() * CREDIT_CHARS_PER_INCH)
    wrapped = textwrap.fill(line, width=width, break_long_words=False)
    figure.text(
        0, 0, wrapped, transform=figure.transFigure, ha="left", va="top", fontsize=7,
        color=INK_MUTED,
    )
    return figure


def credited(*sources: str) -> Callable[[Callable[..., plt.Figure]], Callable[..., plt.Figure]]:
    """`styled`, plus the data credit line of `sources` under the figure."""
    def decorate(function: Callable[..., plt.Figure]) -> Callable[..., plt.Figure]:
        draw = styled(function)

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> plt.Figure:
            return credit(draw(*args, **kwargs), *sources)
        return wrapper
    return decorate


def creditable(function: Callable[..., plt.Figure]) -> Callable[..., plt.Figure]:
    """`styled`, plus a `credit=(sources...)` argument for figures whose data depend on the call."""
    draw = styled(function)

    @functools.wraps(function)
    def wrapper(*args: Any, credit: tuple[str, ...] = (), **kwargs: Any) -> plt.Figure:
        figure = draw(*args, **kwargs)
        return _add_credit(figure, *credit) if credit else figure
    return wrapper


_add_credit = credit   # `creditable` has an argument called `credit`


def titles(axis: plt.Axes, title: str, subtitle: str | None = None) -> None:
    """Title, and a subtitle a fixed distance below it whatever the axis height."""
    axis.set_title(title, pad=24 if subtitle else 10)
    if subtitle:
        axis.annotate(
            subtitle,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 7),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=9,
            color=INK_SECONDARY,
        )


def zero_line(axis: plt.Axes, vertical: bool = False) -> None:
    line = axis.axvline if vertical else axis.axhline
    line(0, color=INK_SECONDARY, linewidth=0.9, zorder=1)


def hour_axis(axis: plt.Axes) -> None:
    axis.set_xlabel("Hour of day [UTC]")
    axis.set_xticks(range(0, 24, 3), [f"{hour:02d}:00" for hour in range(0, 24, 3)])


def month_axis(axis: plt.Axes) -> None:
    axis.set_xlabel("Month")
    axis.set_xticks(range(1, 13), MONTH_LABELS)


def bias_norm(values: pd.Series | np.ndarray, percentile: float = 98.0) -> TwoSlopeNorm:
    """Symmetric norm around zero, clipped at `percentile` of |values| against outliers."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    limit = float(np.percentile(np.abs(finite), percentile)) if finite.size else 1.0
    limit = max(limit, 1e-9)
    return TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)


def uk_axis(
    figure: plt.Figure,
    *subplot: int,
    land: bool = True,
    extent: list[float] = UK_EXTENT,
) -> Any:
    """A map axis over the UK (`extent`: west, east, south, north) with coast and gridlines."""
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError as exc:
        raise ImportError("Cartopy is required for UK map plots") from exc
    axis = figure.add_subplot(*subplot, projection=ccrs.PlateCarree())
    axis.set_extent(extent, crs=ccrs.PlateCarree())
    if land:
        axis.add_feature(cfeature.LAND.with_scale("50m"), facecolor=LAND, edgecolor="none")
    axis.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.5, edgecolor=INK_MUTED)
    axis.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.4, edgecolor=INK_MUTED)
    gridlines = axis.gridlines(draw_labels=True, linewidth=0.4, color=GRID)
    gridlines.top_labels = gridlines.right_labels = False
    gridlines.xlabel_style = gridlines.ylabel_style = {"color": INK_MUTED, "size": 8}
    return axis


def uk_map(title: str, subtitle: str | None = None, land: bool = True) -> tuple[plt.Figure, Any]:
    """A one-panel figure with a `uk_axis` and its titles."""
    figure = plt.figure(figsize=(8, 8.5), constrained_layout=True)
    axis = uk_axis(figure, 1, 1, 1, land=land)
    titles(axis, title, subtitle)
    return figure, axis
