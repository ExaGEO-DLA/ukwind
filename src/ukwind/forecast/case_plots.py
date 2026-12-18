"""Figures for `aifs_ens_uk_wind.ipynb`, in the house style of `ukwind.style`.

Pure functions from the stores of `ukwind.forecast.case` and the fields of
`ukwind.forecast.case_summary` to a Figure.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from ukwind import style, wind
from ukwind.energy import turbine
from ukwind.forecast import case_summary, grid


EXTENT = [grid.WEST, grid.EAST, grid.SOUTH, grid.NORTH]
SPEED_UNIT = style.SPEED_UNIT
ENSEMBLE_COLOURS = {"AIFS ENS": style.VIOLET, "IFS ENS": style.TEAL}
ARROW_EVERY = 4   # grid cells between wind arrows


def _valid(field: Any) -> str:
    return f"{pd.Timestamp(field.time.values):%Y-%m-%d %H:%M} UTC"


def _uk_field(
    axis: Any,
    field: xr.DataArray,
    label: str,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    arrows: tuple[xr.DataArray, xr.DataArray] | None = None,
    pressure: xr.DataArray | None = None,
) -> None:
    """A (lat, lon) field on a UK map axis, with optional wind arrows (u, v) and MSLP [Pa]."""
    mesh = axis.pcolormesh(
        field.lon,
        field.lat,
        field,
        cmap=cmap or style.SEQUENTIAL_CMAP,
        vmin=vmin,
        vmax=vmax,
        shading="nearest",
        transform=axis.projection,
        zorder=0,
    )
    axis.coastlines("50m", linewidth=0.6, color=style.INK_SECONDARY)
    if arrows is not None:
        u, v = (
            component.isel(lat=slice(None, None, ARROW_EVERY), lon=slice(None, None, ARROW_EVERY))
            for component in arrows
        )
        quiver = axis.quiver(
            u.lon,
            u.lat,
            u.values,
            v.values,
            transform=axis.projection,
            color=style.INK,
            scale=60,
            scale_units="inches",
            width=0.002,
        )
        axis.quiverkey(
            quiver, 0.86, 1.03, 15, f"15 {SPEED_UNIT}", labelpos="E", fontproperties={"size": 8},
        )
    if pressure is not None:
        contours = axis.contour(
            pressure.lon,
            pressure.lat,
            pressure / 100,
            levels=np.arange(940, 1060, 4),
            colors=style.INK,
            linewidths=0.5,
            transform=axis.projection,
        )
        axis.clabel(contours, fontsize=6, fmt="%d")
    axis.figure.colorbar(mesh, ax=axis, shrink=0.7, label=label)


@style.credited("aifs")
def plot_wind_100m(forecast: xr.Dataset, date: datetime) -> plt.Figure:
    """100 m wind speed with arrows and MSLP contours at one time of the single forecast."""
    speed = wind.speed(forecast["100u"], forecast["100v"])
    figure = plt.figure(figsize=(8.5, 7.5), constrained_layout=True)
    axis = style.uk_axis(figure, 1, 1, 1, land=False, extent=EXTENT)
    _uk_field(axis, speed, f"100 m wind speed [{SPEED_UNIT}]", vmin=0, vmax=30,
              arrows=(forecast["100u"], forecast["100v"]), pressure=forecast.msl)
    style.titles(
        axis,
        "AIFS ENS v2 from the IFS analysis",
        f"Start {date:%Y-%m-%d %H} UTC, valid {_valid(forecast)}",
    )
    return figure


@style.credited("aifs")
def plot_site_plumes(
    site: xr.Dataset,
    date: datetime,
    machine: turbine.Turbine = turbine.IEA_15MW,
) -> plt.Figure:
    """Hub-height wind and capacity factor at each site: members, median and P10-P90 band."""
    sites = case_summary.SITES
    panels = [
        ("ws_hub", f"{case_summary.HUB_HEIGHT:.0f} m wind [{SPEED_UNIT}]"),
        ("cf", "Capacity factor"),
    ]
    figure, axes = plt.subplots(
        len(sites),
        2,
        figsize=(13, 2.4 * len(sites)),
        sharex=True,
        squeeze=False,
        constrained_layout=True,
    )
    for row, name in zip(axes, sites.index):
        at_site = site.sel(site=name)
        times = at_site.time.values
        for axis, (variable, label) in zip(row, panels):
            members = at_site[variable].transpose("time", "member")
            quantiles = at_site[variable].quantile([0.1, 0.5, 0.9], "member")
            axis.plot(times, members, color=style.AXIS, linewidth=0.7)
            axis.fill_between(times, quantiles.sel(quantile=0.1), quantiles.sel(quantile=0.9),
                              color=style.TEAL, alpha=0.3, linewidth=0, label="P10–P90")
            axis.plot(
                times, quantiles.sel(quantile=0.5), color=style.TEAL, linewidth=2, label="median",
            )
            axis.set_ylabel(label)
        for speed in (machine.cut_in, machine.rated, machine.cut_out):
            row[0].axhline(speed, color=style.INK_SECONDARY, linestyle=":", linewidth=0.8)
        row[0].set_title(f"{name} ({sites.loc[name, 'type']})", fontsize=10, pad=6)
        row[1].set_ylim(-0.02, 1.02)
    axes[0, 1].legend(loc="lower right", fontsize=8)
    figure.suptitle(f"AIFS ENS v2, {site.sizes['member']} members, start {date:%Y-%m-%d %H} UTC",
                    x=0.01, ha="left", fontsize=13, fontweight="bold", color=style.INK)
    figure.autofmt_xdate()
    return figure


@style.credited("aifs")
def plot_ensemble_maps(
    fields: xr.Dataset,
    lead_hours: int,
    machine: turbine.Turbine = turbine.IEA_15MW,
) -> plt.Figure:
    """One lead time: mean and spread of hub-height wind, chance of full power and of shutdown."""
    mean = fields.mean("member")
    hub = f"{case_summary.HUB_HEIGHT:.0f} m"
    figure = plt.figure(figsize=(14, 11), constrained_layout=True)
    axes = [style.uk_axis(figure, 2, 2, index, land=False, extent=EXTENT) for index in range(1, 5)]
    _uk_field(axes[0], mean.ws_hub, f"Ensemble-mean {hub} wind [{SPEED_UNIT}]", vmin=0, vmax=30,
              arrows=(mean["100u"], mean["100v"]), pressure=mean.msl)
    _uk_field(
        axes[1],
        fields.ws_hub.std("member", ddof=1),
        f"Ensemble standard deviation [{SPEED_UNIT}]",
        vmin=0,
    )
    _uk_field(
        axes[2],
        (fields.ws_hub >= machine.rated).mean("member"),
        "P(hub wind ≥ rated)",
        vmin=0,
        vmax=1,
    )
    _uk_field(
        axes[3],
        (fields.ws_hub >= machine.cut_out).mean("member"),
        "P(hub wind ≥ cut-out)",
        vmin=0,
        vmax=1,
    )
    panel_titles = ["Mean, 100 m arrows, MSLP", "Spread", "Full power", "Storm shutdown"]
    for axis, title in zip(axes, panel_titles):
        style.titles(axis, title)
    figure.suptitle(f"AIFS ENS v2 +{lead_hours} h, valid {_valid(fields)}",
                    x=0.01, ha="left", fontsize=13, fontweight="bold", color=style.INK)
    return figure


@style.credited("aifs")
def plot_ramps(
    ramp_up: xr.DataArray,
    ramp_down: xr.DataArray,
    ramp: float = case_summary.RAMP_CF,
) -> plt.Figure:
    """Share of members with a ramp up, and down, per site and 6 h step."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 3.4), sharey=True, constrained_layout=True)
    panels = [(axes[0], ramp_up, "Ramp up"), (axes[1], ramp_down, "Ramp down")]
    for axis, probability, title in panels:
        sites = np.arange(probability.sizes["site"])
        mesh = axis.pcolormesh(probability.lead_h, sites, probability.transpose("site", "time"),
                               cmap=style.SEQUENTIAL_CMAP, vmin=0, vmax=1, shading="nearest")
        axis.set_yticks(sites, probability.site.values)
        axis.set_xlabel("Lead time at the end of the step [h]")
        axis.grid(False)
        figure.colorbar(mesh, ax=axis, label="Share of members")
        style.titles(axis, title, f"Capacity factor changes by at least {ramp} in 6 h")
    return figure


@style.credited("aifs")
def plot_spread_growth(spread: xr.DataArray) -> plt.Figure:
    """Mean ensemble spread of 100 m wind over the box against lead time."""
    figure, axis = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    axis.plot(spread.lead_h, spread, color=style.TEAL, marker="o", markersize=5, linewidth=2)
    axis.set_xlabel("Lead time [h]")
    axis.set_xticks(range(0, int(spread.lead_h.max()) + 1, 24))
    axis.set_ylabel(f"Ensemble standard deviation [{SPEED_UNIT}]")
    axis.set_ylim(bottom=0)
    style.titles(axis, "Mean ensemble spread over the UK box", "100 m wind speed")
    return figure


@style.credited("aifs", "ecmwf")
def plot_verification(
    scores: dict[str, xr.Dataset],
    ranks: dict[str, np.ndarray],
    date: datetime,
) -> plt.Figure:
    """Fair CRPS, ensemble-mean RMSE against spread, and the rank histogram of each ensemble."""
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True)
    crps, skill, histogram = axes
    width = 0.8 / len(scores)
    for index, (name, score) in enumerate(scores.items()):
        colour = ENSEMBLE_COLOURS[name]
        lead = score.lead_h.values
        crps.plot(lead, score.crps, color=colour, marker="o", markersize=4, linewidth=2, label=name)
        skill.plot(
            lead,
            score.rmse,
            color=colour,
            marker="o",
            markersize=4,
            linewidth=2,
            label=f"{name} RMSE",
        )
        skill.plot(
            lead, score.spread, color=colour, linestyle="--", linewidth=1.6, label=f"{name} spread",
        )
        positions = np.arange(len(ranks[name])) + (index - (len(scores) - 1) / 2) * width
        histogram.bar(positions, ranks[name], width=width, color=colour, label=name)
    members = len(next(iter(ranks.values()))) - 1
    histogram.axhline(1 / (members + 1), color=style.INK_SECONDARY, linestyle=":", linewidth=1)
    histogram.set_xlabel("Rank of the analysis among the members")
    histogram.set_ylabel("Share of grid-point times")
    for axis in (crps, skill):
        axis.set_xlabel("Lead time [h]")
        axis.set_ylabel(f"[{SPEED_UNIT}]")
    style.titles(crps, "Fair CRPS")
    style.titles(skill, "Ensemble-mean RMSE and spread")
    style.titles(histogram, "Rank histogram", "All lead times; dotted: a reliable ensemble")
    for axis in (crps, skill, histogram):
        axis.legend(fontsize=8)
    figure.suptitle(
        "100 m wind speed over the UK box against IFS analyses, "
        f"start {date:%Y-%m-%d %H} UTC, {members} members",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=style.INK,
    )
    return figure


@style.credited("aifs")
def plot_zonal_wind(det: xr.Dataset) -> plt.Figure:
    """Zonal-mean zonal wind of the last step, by latitude and pressure: the jet streams."""
    levels = det.level.values
    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    filled = axis.contourf(
        det.latitude.values,
        levels,
        det.zonal_u.values,
        levels=np.arange(-40, 45, 5),
        cmap=style.BIAS_CMAP,
        extend="both",
    )
    axis.set_yscale("log")
    axis.invert_yaxis()
    axis.set_yticks(levels, levels)
    axis.set_xlabel("Latitude")
    axis.set_ylabel("Pressure [hPa]")
    axis.grid(False)
    figure.colorbar(filled, ax=axis, label=f"Zonal-mean eastward wind [{SPEED_UNIT}]")
    style.titles(
        axis,
        "Zonal-mean zonal wind",
        f"Valid {pd.Timestamp(det.time.values[-1]):%Y-%m-%d %H:%M} UTC",
    )
    return figure
