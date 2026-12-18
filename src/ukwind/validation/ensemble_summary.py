"""Tables for `aifs_vs_ifs.ipynb` beyond the scores of `ukwind.validation.ensemble`: what kind of
place each station is, and how the gap between the ensembles changes with it and with
aggregation.

The 10 m verification ranks IFS ENS first at the stations, while the power verification
(`ukwind.energy.forecast_summary`) ranks both AIFS ensembles ahead of it for the fleet. Two
things differ between them besides the truth: the fleet is a sum over many sites, and power is
a steep function of the wind. Both can be tried on the station data alone:

- `gap_by_group` splits the stations by elevation, distance to the coast, sea in the grid box
  and distance to the nearest onshore wind farm, to see whether IFS ENS's lead belongs to
  some kinds of site.
- `pseudo_power` puts every member and observation through one generic power curve, and
  `network_mean` averages the stations at each valid time with the members kept whole, as the
  fleet sums units. `aggregation_gaps` scores the four combinations.
- `error_split` splits the error of the ensemble mean at a station into the part shared by
  every station at that valid time and the local rest. A sum over sites keeps the first and
  averages the second away.

The generic curve stands in for no real farm: it only shows what a steep curve does to the
ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from ukwind.data.era5 import land_sea
from ukwind.data.twp import build as twp_build
from ukwind.energy import build, turbine
from ukwind.validation import ensemble, match


EARTH_RADIUS_KM = 6371.0
# Trait column, bin edges and bin labels of each way of grouping the stations
STATION_GROUPS = {
    "elevation": (
        "height", [-np.inf, 100, 300, np.inf], ["up to 100 m", "100–300 m", "above 300 m"],
    ),
    "distance to coast": (
        "coast_km", [-np.inf, 5, 25, np.inf], ["up to 5 km", "5–25 km", "over 25 km"],
    ),
    "sea in the grid box": (
        "sea_fraction", [-np.inf, 0.05, 0.3, np.inf], ["up to 5 %", "5–30 %", "over 30 %"],
    ),
    "nearest onshore wind farm": (
        "farm_km", [-np.inf, 30, 100, np.inf], ["up to 30 km", "30–100 km", "over 100 km"],
    ),
}
# Stations this close to a modelled onshore unit stand in for the onshore fleet
NEAR_FARM_KM = 100
# 10 m to hub height (100 m) with the 1/7 power law, for the generic curve
PSEUDO_HUB_FACTOR = 10 ** (1 / 7)
STATION_SETS = {"all stations": None, f"within {NEAR_FARM_KM} km of an onshore farm": NEAR_FARM_KM}


def _member_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith("m") and c[1:].isdigit()]


def _distance_km(lat: np.ndarray, lon: np.ndarray, to_lat: np.ndarray, to_lon: np.ndarray):
    """Great-circle distance (haversine) from each (lat, lon) to each (to_lat, to_lon), as
    (points, targets).
    """
    lat1, lon1 = np.radians(lat)[:, None], np.radians(lon)[:, None]
    lat2, lon2 = np.radians(to_lat)[None, :], np.radians(to_lon)[None, :]
    half_chord = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(half_chord))


def onshore_units() -> pd.DataFrame:
    """Position and capacity of the onshore units the power verification models."""
    units = build.modelled_units(twp_build.load())
    return units.loc[units.offshore.eq(False), ["lat", "lon", "capacity"]]


def station_traits(sites: pd.DataFrame) -> pd.DataFrame:
    """Per station (`sites` of `ensemble.load()`): elevation `height` [m], `coast_km` to the
    Natural Earth 1:10m coast, the ERA5 `sea_fraction` interpolated bilinearly like the
    forecasts, and `farm_km` to the nearest modelled onshore wind unit.
    """
    latitudes = xr.DataArray(sites.latitude.to_numpy(), dims="station")
    longitudes = xr.DataArray(sites.longitude.to_numpy(), dims="station")
    sea = land_sea.load_sea_fraction(era5_store=None)
    sea_at_station = sea.interp(latitude=latitudes, longitude=longitudes).to_numpy()
    coast = [
        match.distance_to_coast_km(latitude, longitude)
        for latitude, longitude in zip(sites.latitude, sites.longitude)
    ]
    units = onshore_units()
    farm = _distance_km(
        sites.latitude.to_numpy(), sites.longitude.to_numpy(),
        units.lat.to_numpy(dtype=float), units.lon.to_numpy(dtype=float),
    ).min(axis=1)
    return pd.DataFrame(
        {
            "station_name": sites.station_name,
            "height": sites.height.astype(float),
            "coast_km": coast,
            "sea_fraction": sea_at_station,
            "farm_km": farm,
        },
        index=sites.index,
    )


def station_groups(traits: pd.DataFrame) -> pd.DataFrame:
    """The group label of every station under each grouping of `STATION_GROUPS`."""
    groups = {
        name: pd.cut(traits[column], edges, labels=labels).astype(str)
        for name, (column, edges, labels) in STATION_GROUPS.items()
    }
    return pd.DataFrame(groups, index=traits.index)


def _paired_gap(cases: pd.DataFrame, reference: str, n: int) -> pd.DataFrame:
    """CRPS % and the paired difference from `reference` with its 90 % interval, per system."""
    boot = ensemble.bootstrap(cases, "CRPS %", n=n, reference=reference)
    return boot.rename(columns={f"minus {reference}": "minus reference"}).drop(
        columns=["low", "high"],
    )


def gap_by_group(
    cases: pd.DataFrame,
    traits: pd.DataFrame,
    reference: str = "ifs-ens",
    n: int = 1000,
) -> pd.DataFrame:
    """Per grouping, group and system: CRPS %, the paired difference from `reference` with its
    90 % interval, and the number of stations. Rows: panel (grouping), row (group, with its
    number of stations), system.
    """
    groups = station_groups(traits)
    frames = {}
    for name, (_, _, labels) in STATION_GROUPS.items():
        group_of_case = cases.station_id.map(groups[name])
        for label in labels:
            in_group = cases[(group_of_case == label).to_numpy()]
            stations = in_group.station_id.nunique()
            frame = _paired_gap(in_group, reference, n).assign(stations=stations)
            frames[(name, f"{label} ({stations})")] = frame
    return pd.concat(frames, names=["panel", "row", "system"])


def pseudo_power(raw: pd.DataFrame) -> pd.DataFrame:
    """`raw` with every member and the observation turned into the capacity factor of the
    generic IEA 15 MW curve, at 10 m wind times `PSEUDO_HUB_FACTOR`.
    """
    columns = ["obs_speed_m_s", *_member_columns(raw)]
    speeds = xr.DataArray(raw[columns].to_numpy(dtype=float) * PSEUDO_HUB_FACTOR)
    out = raw.copy()
    out[columns] = turbine.capacity_factor(speeds).to_numpy()
    return out


def network_mean(raw: pd.DataFrame) -> pd.DataFrame:
    """The mean over the stations of the observation and of each member, per system and case
    time, as one `network` station. Each member stays one weather scenario, as the fleet sums
    are made.
    """
    columns = ["obs_speed_m_s", *_member_columns(raw)]
    grouped = raw.groupby(["system", "init_time", "lead_h"], observed=True)[columns]
    # A member column another system filled stays NaN, as in `raw`
    means = grouped.mean().where(grouped.count() > 0)
    return means.reset_index().assign(station_id="network")


def _station_set(raw: pd.DataFrame, traits: pd.DataFrame, within_km: float | None):
    if within_km is None:
        return raw
    near = traits.index[traits.farm_km <= within_km]
    return raw[raw.station_id.isin(near)]


def aggregation_gaps(
    raw: pd.DataFrame,
    traits: pd.DataFrame,
    reference: str = "ifs-ens",
    n: int = 1000,
) -> pd.DataFrame:
    """CRPS %, the paired difference from `reference` (90 % interval), MAE % and spread / RMSE
    per system, for wind and generic power, scored at each station and as the network mean,
    over all stations and those near onshore farms. Rows: panel (station set), row, system.
    """
    frames = {}
    for station_set, within_km in STATION_SETS.items():
        stations = _station_set(raw, traits, within_km)
        for quantity, values in (("wind", stations), ("generic power", pseudo_power(stations))):
            for scale, frame in (("each station", values), ("network mean", network_mean(values))):
                cases = ensemble.add_case_scores(frame)
                scores = ensemble.scores(cases)[["MAE %", "spread / RMSE"]]
                gap = _paired_gap(cases, reference, n).join(scores)
                frames[(station_set, f"{quantity}, {scale}")] = gap
    return pd.concat(frames, names=["panel", "row", "system"])


def _split(values: pd.DataFrame) -> pd.DataFrame:
    """Total, shared and local RMSE of the ensemble mean of `values`, per system."""
    error = values[_member_columns(values)].mean(axis=1) - values.obs_speed_m_s
    keys = [values.system, values.init_time, values.lead_h]
    shared = error.groupby(keys, observed=True).transform("mean")
    squares = pd.DataFrame({
        "system": values.system.to_numpy(),
        "total RMSE": error.to_numpy() ** 2,
        "shared RMSE": shared.to_numpy() ** 2,
        "local RMSE": (error - shared).to_numpy() ** 2,
    })
    return np.sqrt(squares.groupby("system").mean())


def error_split(raw: pd.DataFrame, traits: pd.DataFrame) -> pd.DataFrame:
    """RMSE of the ensemble mean at the stations, in m/s for wind and capacity factor for
    generic power, and its two parts: `shared`, the mean error over the stations at each
    valid time, and `local`, each station's departure from it (total² = shared² + local²).
    Rows: station set, quantity, system.
    """
    frames = {}
    for station_set, within_km in STATION_SETS.items():
        stations = _station_set(raw, traits, within_km)
        frames[(station_set, "wind")] = _split(stations)
        frames[(station_set, "generic power")] = _split(pseudo_power(stations))
    out = pd.concat(frames, names=["stations", "quantity", "system"])
    return out.rename(index=ensemble.SYSTEMS, level="system")


# Hill stations near the farms: above this elevation [m] and within this distance [km] of a
# modelled onshore unit
HILL_HEIGHT_M = 200
HILL_FARM_KM = 30


def bias_by_group(cases: pd.DataFrame, traits: pd.DataFrame) -> pd.DataFrame:
    """Bias % of every system's ensemble mean per group of `STATION_GROUPS`, and for the hill
    stations near the farms (above `HILL_HEIGHT_M`, within `HILL_FARM_KM` of an onshore unit),
    with the number of stations. Rows: grouping, group; columns: stations and the systems.
    """
    groups = station_groups(traits)
    hill_label = f"above {HILL_HEIGHT_M} m, within {HILL_FARM_KM} km of a farm"
    hills = (traits.height > HILL_HEIGHT_M) & (traits.farm_km <= HILL_FARM_KM)
    groups["hill stations near farms"] = np.where(hills, hill_label, "other")
    # Rows in the order of the bins, not alphabetical
    orders = {name: labels for name, (_, _, labels) in STATION_GROUPS.items()}
    orders["hill stations near farms"] = [hill_label, "other"]
    frames = {}
    for name in groups:
        grouped = cases.assign(group=cases.station_id.map(groups[name]).to_numpy())
        bias = ensemble.scores(grouped, by=["group"])["bias %"].unstack("system")
        stations = grouped.groupby("group").station_id.nunique().rename("stations")
        frames[name] = pd.concat([stations, bias], axis=1).reindex(orders[name])
    out = pd.concat(frames, names=["grouping", "group"])
    return out.rename(columns=ensemble.SYSTEMS)
