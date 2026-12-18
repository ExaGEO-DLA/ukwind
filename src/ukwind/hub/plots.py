"""Figures for `hub_height_methods.ipynb`, in the house style of `ukwind.style`.

Every figure takes `credit=(sources...)`, the keys of `style.CREDITS` for the data it shows.

Error is always estimate − reference: red/positive means the method is too fast.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import Normalize

from ukwind.style import (
    BIAS_CMAP, GRID, INK, INK_MUTED, INK_SECONDARY, ORANGE, SEQUENTIAL_CMAP, TEAL, VIOLET,
    bias_norm, creditable, titles, uk_axis, zero_line,
)


REFERENCE_COLOURS = {"ref_era5_ml": TEAL, "ref_cerra": VIOLET, "ref_ukv": ORANGE}


@creditable
def score_bars(tables: dict[str, pd.DataFrame], labels: dict[str, str], metric: str = "rmse",
               title: str = "Error at hub height", subtitle: str | None = None,
               order: list[str] | None = None) -> plt.Figure:
    """Horizontal bars of `metric` per method, one bar per reference.

    `tables` is reference id -> `methods.score_table`.
    """
    refs = list(tables)
    order = order or list(tables[refs[0]].sort_values(metric, ascending=False).index)
    figure, axis = plt.subplots(
        figsize=(9, 0.42 * len(order) * max(1, len(refs) / 2) + 1.5), constrained_layout=True,
    )
    height = 0.8 / len(refs)
    y = np.arange(len(order))
    for k, ref in enumerate(refs):
        values = tables[ref].reindex(order)[metric].values
        axis.barh(y + (k - (len(refs) - 1) / 2) * height, values, height=height * 0.9,
                  color=REFERENCE_COLOURS.get(ref, INK_MUTED), label=f"vs {labels.get(ref, ref)}")
    axis.set_yticks(y, [labels.get(m, m) for m in order])
    axis.set_xlabel(
        {"rmse": "RMSE", "mae": "MAE", "bias": "Bias (estimate − reference)"}[metric] + " [m/s]"
    )
    axis.grid(axis="y", visible=False)
    if metric == "bias":
        zero_line(axis, vertical=True)
    axis.legend(loc="upper right")  # the best (shortest) bars are at the top
    titles(axis, title, subtitle)
    return figure


@creditable
def score_heatmap(
    table: pd.DataFrame,
    labels: dict[str, str],
    title: str,
    subtitle: str | None = None,
    diverging: bool = False,
    fmt: str = "{:.2f}",
) -> plt.Figure:
    """Methods (rows) by groups (columns) of a score, as a coloured grid with the values printed."""
    data = table.T  # rows: methods
    figure, axis = plt.subplots(
        figsize=(1.1 * data.shape[1] + 4, 0.38 * data.shape[0] + 1.6), constrained_layout=True,
    )
    values = data.values.astype(float)
    if diverging:
        cmap, norm = BIAS_CMAP, bias_norm(values, 100)
    else:
        cmap = SEQUENTIAL_CMAP
        norm = Normalize(vmin=np.nanmin(values), vmax=np.nanpercentile(values, 95))
    axis.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        if np.isfinite(value):
            shade = cmap(norm(value))
            ink = "white" if (0.299 * shade[0] + 0.587 * shade[1] + 0.114 * shade[2]) < 0.5 else INK
            axis.text(j, i, fmt.format(value), ha="center", va="center", fontsize=8, color=ink)
    axis.set_xticks(range(data.shape[1]), [str(c) for c in data.columns], rotation=30, ha="right")
    axis.set_yticks(range(data.shape[0]), [labels.get(m, m) for m in data.index])
    axis.grid(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_visible(False)
    titles(axis, title, subtitle)
    return figure


@creditable
def uk_maps(fields: dict[str, xr.DataArray], label: str, title: str, subtitle: str | None = None,
            diverging: bool = False, vmin: float | None = None, vmax: float | None = None,
            ncols: int = 3, cmap=None) -> plt.Figure:
    """Small multiples of (lat, lon) fields on one shared colour scale."""
    import cartopy.crs as ccrs

    n = len(fields)
    nrows = int(np.ceil(n / ncols))
    figure = plt.figure(figsize=(4.2 * min(n, ncols), 3.9 * nrows + 0.9), constrained_layout=True)
    stacked = np.concatenate([np.asarray(f.values).ravel() for f in fields.values()])
    if diverging:
        norm = bias_norm(stacked, 98) if vmin is None else Normalize(vmin=vmin, vmax=vmax)
        cmap = cmap or BIAS_CMAP
    else:
        finite = stacked[np.isfinite(stacked)]
        norm = Normalize(vmin=np.nanpercentile(finite, 1) if vmin is None else vmin,
                         vmax=np.nanpercentile(finite, 99) if vmax is None else vmax)
        cmap = cmap or SEQUENTIAL_CMAP
    mesh = None
    for k, (name, field) in enumerate(fields.items()):
        axis = uk_axis(figure, nrows, ncols, k + 1, land=False, extent=[-11, 2.5, 49.5, 62])
        mesh = axis.pcolormesh(field.lon, field.lat, field, cmap=cmap, norm=norm, shading="nearest",
                               transform=ccrs.PlateCarree())
        axis.set_title(name, fontsize=10, pad=6)
    figure.colorbar(mesh, ax=figure.axes, shrink=0.6, label=label)
    figure.suptitle(
        title + (f"\n{subtitle}" if subtitle else ""), x=0.01, ha="left", fontsize=12, color=INK,
    )
    return figure


@creditable
def mean_profiles(
    profiles: dict[str, tuple[np.ndarray, np.ndarray]],
    title: str,
    subtitle: str | None = None,
    colours: dict[str, str] | None = None,
    styles: dict[str, str] | None = None,
    hub: float | None = None,
    xlabel: str = "Wind speed [m/s]",
) -> plt.Figure:
    """Speed (x) against height (y) for several profiles: name -> (heights, speeds)."""
    figure, axis = plt.subplots(figsize=(6, 6), constrained_layout=True)
    for name, (z, u) in profiles.items():
        axis.plot(u, z, marker="o", markersize=4, linewidth=2, label=name,
                  color=(colours or {}).get(name), linestyle=(styles or {}).get(name, "-"))
    if hub is not None:
        axis.axhline(hub, color=INK_MUTED, linewidth=0.8, linestyle=":")
        axis.text(
            axis.get_xlim()[0], hub, f" {hub:.0f} m", va="bottom", fontsize=8, color=INK_MUTED,
        )
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Height above ground [m]")
    axis.legend(loc="best")
    titles(axis, title, subtitle)
    return figure


@creditable
def lines_by(
    table: pd.DataFrame,
    labels: dict[str, str],
    title: str,
    ylabel: str,
    subtitle: str | None = None,
    highlight: list[str] | None = None,
    xlabel: str = "",
) -> plt.Figure:
    """One line per column of `table` over its index (e.g. RMSE per method by hour).

    The `highlight` columns are drawn in colour, the others in grey.
    """
    figure, axis = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    palette = [TEAL, ORANGE, VIOLET, "#1baf7a", "#e34948", "#eda100"]
    highlight = highlight or list(table.columns)[:4]
    for name in table.columns:
        if name in highlight:
            colour = palette[highlight.index(name) % len(palette)]
            axis.plot(
                table.index, table[name], color=colour, linewidth=2, label=labels.get(name, name),
            )
        else:
            axis.plot(table.index, table[name], color=GRID, linewidth=1.2, zorder=0)
    axis.set_ylabel(ylabel)
    axis.set_xlabel(xlabel)
    axis.legend(loc="best")
    titles(axis, title, subtitle)
    return figure


@creditable
def regime_profiles(
    regimes: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    labels: dict[str, str],
    hub: float,
    title: str,
) -> plt.Figure:
    """Mean profile of each reference, one panel per regime (`summary.regime_profiles`)."""
    figure, axes = plt.subplots(
        1, len(regimes), figsize=(15, 5), sharey=True, constrained_layout=True,
    )
    for axis, (regime, by_reference) in zip(axes, regimes.items()):
        for name, (heights, speeds) in by_reference.items():
            axis.plot(
                speeds,
                heights,
                marker="o",
                markersize=3,
                linewidth=2,
                color=REFERENCE_COLOURS[name],
                label=labels[name],
            )
        axis.axhline(hub, color=INK_MUTED, linewidth=0.8, linestyle=":")
        axis.set_title(regime, fontsize=11)
        axis.set_xlabel("Mean wind speed [m/s]")
    axes[0].set_ylabel("Height above ground [m]")
    axes[0].legend(loc="upper left")
    figure.suptitle(title, x=0.01, ha="left")
    return figure


JET_PROFILE_COLOURS = {
    "ERA5 model levels": TEAL,
    "CERRA": VIOLET,
    "UKV": ORANGE,
    "ERA5 10/100 m + power law": INK_MUTED,
}


def jet_profile(profiles: dict[str, tuple[np.ndarray, np.ndarray]], hub: float, subtitle: str,
                credit: tuple[str, ...] = ()) -> plt.Figure:
    """Each source's profile at the strongest jet (`summary.strongest_jet`); power law dashed."""
    return mean_profiles(
        profiles,
        "The strongest jet of the month",
        subtitle,
        colours=JET_PROFILE_COLOURS,
        styles={"ERA5 10/100 m + power law": "--"},
        hub=hub,
        credit=credit,
    )


__all__ = [
    "score_bars", "score_heatmap", "uk_maps", "mean_profiles", "lines_by", "regime_profiles",
    "jet_profile", "REFERENCE_COLOURS",
]
