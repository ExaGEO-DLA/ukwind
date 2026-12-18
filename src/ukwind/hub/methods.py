"""Every way of getting the hub-height wind, applied to the store `ukwind.hub.build` writes.

`estimate_all(ds)` returns one (time, lat, lon) estimate of the wind speed at
`hub.hub_height` per method in `METHODS`; `references(ds)` the three 150 m references;
`score_table` and `scores_by` compare them (bias = estimate - reference, as elsewhere
in this repo). `ml_estimates` trains the random-forest methods with spatial-block
cross-validation, so every cell is predicted by a model that never saw its block; with
`folds="space+time"` it also never saw the month. `subsets` and `speed_band` pick out the
cases outside a model's comfort zone, for scoring a store of several months.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import files, paths, wind
from ukwind.hub import levels, profiles


CONFIG = paths.config("hub")
HUB = float(CONFIG["hub_height"])
AIFS_LEVELS = [1000, 925]  # the only pressure levels of AIFS (and IFS open data) below 850 hPa


@dataclass(frozen=True)
class Method:
    id: str
    group: str
    label: str
    inputs: str
    aifs: bool  # can it run on AIFS output alone?


METHODS = [
    Method("pow_1/7", "from 10 m", "power law, α = 1/7", "U10", True),
    Method("pow_0.2", "from 10 m", "power law, α = 0.2", "U10", True),
    Method("log_neutral", "from 10 m", "neutral log law", "U10, z0", False),
    Method("most_bh91", "from 10 m", "MOST, Beljaars–Holtslag stable", "U10, z0, L", False),
    Method("most_linear", "from 10 m", "MOST, linear stable (−5z/L)", "U10, z0, L", False),
    Method("gryning", "from 10 m", "Gryning et al. 2007", "U10, z0, L, u*, BLH", False),
    Method("persist_100", "from 100 m", "U150 = U100", "U100", True),
    Method("pow_dynamic", "from 100 m", "power law, α from 10 and 100 m", "U10, U100", True),
    Method("log_fit_z0", "from 100 m", "log law, z0 fitted to 10 and 100 m", "U10, U100", True),
    Method("most_bh91_100", "from 100 m", "MOST anchored at 100 m", "U100, z0, L", False),
    Method("gryning_100", "from 100 m", "Gryning anchored at 100 m", "U100, z0, L, u*, BLH", False),
    Method(
        "pl_era5",
        "levels",
        "10 m, 100 m + 1000/975/950/925/900 hPa",
        "ERA5 pressure levels",
        False,
    ),
    Method("pl_aifs", "levels", "10 m, 100 m + 1000/925 hPa", "AIFS pressure levels", True),
    Method("pl_aifs_no100", "levels", "10 m + 1000/925 hPa", "AIFS without 100 m", True),
    Method("rf_alpha", "ML", "random forest predicts α(100→150)", "AIFS-available fields", True),
    Method(
        "rf_increment", "ML", "random forest predicts U150 − U100", "AIFS-available fields", True,
    ),
    Method(
        "rf_alpha_ukv", "ML", "random forest predicts α(100→150), UKV target",
        "AIFS-available fields", True,
    ),
    Method(
        "rf_increment_ukv", "ML", "random forest predicts U150 − U100, UKV target",
        "AIFS-available fields", True,
    ),
]
REFERENCES = {"ref_era5_ml": "ERA5 model levels", "ref_cerra": "CERRA", "ref_ukv": "UKV"}
LABELS = {m.id: m.label for m in METHODS} | REFERENCES


def method_table() -> pd.DataFrame:
    return pd.DataFrame([m.__dict__ for m in METHODS]).set_index("id")


# --- Derived fields -------------------------------------------------------------------------

def speed(ds: xr.Dataset, height: int) -> xr.DataArray:
    return wind.speed(ds[f"u{height}"], ds[f"v{height}"])


def direction(ds: xr.Dataset, height: int) -> xr.DataArray:
    return wind.direction(ds[f"u{height}"], ds[f"v{height}"])


def roughness(ds: xr.Dataset) -> xr.DataArray:
    """z0 (m): ERA5 forecast roughness over land, Charnock and u* over sea.

    Gandoin and Garza (2024, doi:10.5194/wes-9-1727-2024) call ERA5's `fsr` faulty offshore,
    so it is not used there.
    """
    sea = profiles.z0_charnock(ds["zust"], ds["charnock"])
    return xr.where(ds["lsm"] > 0.5, ds["fsr"], sea).clip(min=1e-5)


def obukhov(ds: xr.Dataset) -> xr.DataArray:
    return profiles.obukhov_length(ds["zust"], ds["ishf"], ds["ie"], ds["t2m"], ds["d2m"], ds["sp"])


def stability(ds: xr.Dataset) -> xr.DataArray:
    """Stability class of each hour and cell, from the ERA5 Obukhov length."""
    L = obukhov(ds)
    return xr.DataArray(
        profiles.stability_class(L.values), coords=L.coords, dims=L.dims, name="stability",
    )


def surface_class(ds: xr.Dataset) -> xr.DataArray:
    """`land`, `coast` or `sea` for each hour and cell, from the ERA5 land-sea mask."""
    surface = xr.where(ds.lsm > 0.5, "land", xr.where(ds.lsm < 0.1, "sea", "coast"))
    return surface.broadcast_like(ds.u10)


def local_solar_hour(ds: xr.Dataset) -> xr.DataArray:
    """Local solar time of each hour and cell [h, 0-24), from UTC and longitude."""
    return ((ds.time.dt.hour + ds.lon / 15) % 24).broadcast_like(ds.u10)


def is_night(ds: xr.Dataset) -> xr.DataArray:
    """True from 21 to 05 local solar time."""
    hour = local_solar_hour(ds)
    return (hour < 5) | (hour >= 21)


OROGRAPHY_BANDS = ["<50 m", "50–150 m", "150–300 m", ">300 m"]


def orography_band(ds: xr.Dataset) -> xr.DataArray:
    """The band of `OROGRAPHY_BANDS` that the ERA5 surface height of each cell falls in."""
    band = pd.cut(ds.z_sfc.values.ravel(), [-50, 50, 150, 300, 2000], labels=OROGRAPHY_BANDS)
    band = np.asarray(band, dtype=object).reshape(ds.z_sfc.shape)
    return xr.DataArray(band, coords=ds.z_sfc.coords).broadcast_like(ds.u10)


# ERA5 100 m wind, the input every method anchored at 100 m starts from
SPEED_BANDS = ["0–3", "3–6", "6–9", "9–12", "12–15", "15–20", ">20"]
SPEED_EDGES = [0, 3, 6, 9, 12, 15, 20, np.inf]
# m/s at 100 m: about the rated speed of large turbines, where power stops following the wind
STRONG_WIND = 15.0


def speed_band(ds: xr.Dataset) -> xr.DataArray:
    """The band of `SPEED_BANDS` that the ERA5 100 m wind of each hour and cell falls in.

    Banded on the input rather than the reference, so a band does not pick out the hours a
    reference happens to be fast.
    """
    ws100 = speed(ds, 100)
    band = pd.cut(ws100.values.ravel(), SPEED_EDGES, labels=SPEED_BANDS, include_lowest=True)
    band = np.asarray(band, dtype=object).reshape(ws100.shape)
    return xr.DataArray(band, coords=ws100.coords, dims=ws100.dims, name="speed_band")


def months_of(ds: xr.Dataset) -> np.ndarray:
    """YYYY-MM of every hour of the store."""
    return ds.time.dt.strftime("%Y-%m").values


def month_masks(ds: xr.Dataset) -> dict[str, xr.DataArray]:
    """YYYY-MM -> True at the hours of that month, for each month in the store."""
    months = xr.DataArray(months_of(ds), coords={"time": ds.time}, dims="time")
    return {month: months == month for month in np.unique(months.values)}


def beyond_other_months(ds: xr.Dataset, quantile: float = 0.99) -> xr.DataArray:
    """True where the ERA5 100 m wind exceeds the `quantile` of every other month's.

    A forest trained on the other months (`folds="space+time"`) has seen few winds like these.
    """
    ws100 = speed(ds, 100)
    beyond = xr.zeros_like(ws100, dtype=bool)
    for in_month in month_masks(ds).values():
        other_months = ws100.where(~in_month).values
        threshold = np.nanquantile(other_months, quantile)
        beyond = beyond | (in_month & (ws100 > threshold))
    return beyond


def subsets(ds: xr.Dataset) -> dict[str, xr.DataArray]:
    """Name -> mask of the cases where a model trained on typical hours may not hold.

    Strong wind, very stable nights and high ground, plus (with more than one month) winds
    above anything common in the other months. The masks overlap.
    """
    ws100 = speed(ds, 100)
    very_stable_night = (stability(ds) == "very stable") & is_night(ds)
    masks = {
        "all": xr.ones_like(ws100, dtype=bool),
        f"100 m wind ≥ {STRONG_WIND:.0f} m/s": ws100 >= STRONG_WIND,
        "very stable night": very_stable_night,
        "ground above 300 m": orography_band(ds) == OROGRAPHY_BANDS[-1],
    }
    if len(month_masks(ds)) > 1:
        masks["100 m wind beyond the other month's 99th pct"] = beyond_other_months(ds)
    return masks


def references(ds: xr.Dataset) -> xr.Dataset:
    """The 150 m references present in the store."""
    out = {}
    if "ml_ws" in ds:
        out["ref_era5_ml"] = ds["ml_ws"].sel(height=HUB)
    if "cerra_ws" in ds:
        out["ref_cerra"] = ds["cerra_ws"].sel(cerra_height=HUB)
    if "ukv_ws" in ds:
        out["ref_ukv"] = ds["ukv_ws"].sel(ukv_height=HUB)
    return xr.Dataset(out).drop_vars(["height", "cerra_height", "ukv_height"], errors="ignore")


def all_references(refs: xr.Dataset) -> xr.DataArray:
    """True at the cell-hours where every reference exists: the ones that are scored."""
    return np.isfinite(refs.to_array()).all("variable")


# --- Physics and level methods --------------------------------------------------------------

def _pressure_level_wind(ds: xr.Dataset, plevs: list[int], with_100: bool = True) -> xr.DataArray:
    """u and v stacked with the 10 m (and 100 m) wind, interpolated in ln z to the hub height."""
    pl = ds[["pl_u", "pl_v", "pl_h"]].sel(plev=plevs).transpose(*ds["u10"].dims, "plev")
    heights = [np.full(ds["u10"].shape, 10.0)]
    us = [ds["u10"].values]
    vs = [ds["v10"].values]
    if with_100:
        heights.append(np.full(ds["u10"].shape, 100.0))
        us.append(ds["u100"].values)
        vs.append(ds["v100"].values)
    h = np.concatenate([np.stack(heights, -1), pl["pl_h"].values], axis=-1)
    u = np.concatenate([np.stack(us, -1), pl["pl_u"].values], axis=-1)
    v = np.concatenate([np.stack(vs, -1), pl["pl_v"].values], axis=-1)
    return xr.DataArray(
        levels.wind_at_height(u, v, h, HUB), coords=ds["u10"].coords, dims=ds["u10"].dims,
    )


def estimate_all(ds: xr.Dataset) -> xr.Dataset:
    """One hub-height wind-speed estimate per physics or level method of `METHODS`."""
    u10, u100 = speed(ds, 10), speed(ds, 100)
    z0, L = roughness(ds), obukhov(ds)
    lat = ds["lat"].broadcast_like(u10)
    alpha = profiles.shear_exponent(u10, 10.0, u100, 100.0)
    out = {
        "pow_1/7": profiles.power_law(u10, 10.0, HUB, 1 / 7),
        "pow_0.2": profiles.power_law(u10, 10.0, HUB, 0.2),
        "log_neutral": profiles.log_law_ratio(u10, 10.0, HUB, z0),
        "most_bh91": xr.apply_ufunc(profiles.most_ratio, u10, 10.0, HUB, z0, L, "bh91"),
        "most_linear": xr.apply_ufunc(profiles.most_ratio, u10, 10.0, HUB, z0, L, "linear"),
        "gryning": xr.apply_ufunc(
            profiles.gryning_ratio, u10, 10.0, HUB, z0, L, ds["blh"], ds["zust"], lat,
        ),
        "persist_100": u100,
        "pow_dynamic": profiles.power_law(u100, 100.0, HUB, alpha),
        "log_fit_z0": profiles.log_linear(u10, 10.0, u100, 100.0, HUB),
        "most_bh91_100": xr.apply_ufunc(profiles.most_ratio, u100, 100.0, HUB, z0, L, "bh91"),
        "gryning_100": xr.apply_ufunc(
            profiles.gryning_ratio, u100, 100.0, HUB, z0, L, ds["blh"], ds["zust"], lat,
        ),
    }
    if "pl_u" in ds:
        out["pl_era5"] = _pressure_level_wind(ds, list(ds["plev"].values))
        out["pl_aifs"] = _pressure_level_wind(ds, AIFS_LEVELS)
        out["pl_aifs_no100"] = _pressure_level_wind(ds, AIFS_LEVELS, with_100=False)
    return xr.Dataset({k: v.astype(np.float32) for k, v in out.items()})


AIFS_METHODS = ["persist_100", "pow_dynamic", "log_fit_z0", "pl_aifs", "pl_aifs_no100"]


def aifs_inputs(fc: xr.Dataset, static: xr.Dataset) -> xr.Dataset:
    """An AIFS forecast store (member, time, lat, lon) on the hub box, under the hub's ERA5 names.

    Pressure-level heights above ground use the ERA5 orography of `static` (the hub store); levels
    whose pressure exceeds the forecast surface pressure are set to NaN, as for ERA5.
    """
    fc = fc.sel(lat=static["lat"], lon=static["lon"], method="nearest", tolerance=1e-3)
    fc = fc.assign_coords(lat=static["lat"].values, lon=static["lon"].values)
    names = {"10u": "u10", "10v": "v10", "100u": "u100", "100v": "v100"}
    out = fc[list(names) + ["sp"]].rename(names)
    plev = pd.Index(AIFS_LEVELS, name="plev")
    out["pl_u"] = xr.concat([fc[f"u_{p}"] for p in AIFS_LEVELS], dim=plev)
    out["pl_v"] = xr.concat([fc[f"v_{p}"] for p in AIFS_LEVELS], dim=plev)
    h = xr.concat([fc[f"z_{p}"] / profiles.G for p in AIFS_LEVELS], dim=plev) - static["z_sfc"]
    out["pl_h"] = h.where(out["plev"] * 100.0 < fc["sp"])
    return out


def aifs_estimates(fc: xr.Dataset, static: xr.Dataset) -> xr.Dataset:
    """The AIFS-ready methods (`AIFS_METHODS`) applied to every member and lead of a forecast."""
    ds = aifs_inputs(fc, static)
    u10, u100 = speed(ds, 10), speed(ds, 100)
    alpha = profiles.shear_exponent(u10, 10.0, u100, 100.0)
    out = {
        "persist_100": u100,
        "pow_dynamic": profiles.power_law(u100, 100.0, HUB, alpha),
        "log_fit_z0": profiles.log_linear(u10, 10.0, u100, 100.0, HUB),
        "pl_aifs": _pressure_level_wind(ds, AIFS_LEVELS),
        "pl_aifs_no100": _pressure_level_wind(ds, AIFS_LEVELS, with_100=False),
    }
    return xr.Dataset({k: v.astype(np.float32) for k, v in out.items()})


def aifs_forecasts(ds: xr.Dataset, system: str = "aifs-ens-v2") -> xr.Dataset:
    """Every `system` forecast started in the store's month, as ensemble means on the hub box.

    Returns (init, lead, lat, lon): the `AIFS_METHODS` estimates at the hub height (mean of the
    members' speeds) and `u100`, the forecast 100 m speed, for comparison with ERA5's.
    """
    from ukwind.forecast.opendata import STORE_DIR, store_path

    inits = sorted(
        pd.Timestamp(p.stem)
        for p in (STORE_DIR / system).glob(f"{ds.attrs['month']}*.zarr")
    )
    if not inits:
        raise FileNotFoundError(
            f"no {system} forecasts for {ds.attrs['month']} in {STORE_DIR / system}"
        )
    parts, members = [], set()
    for init in inits:
        with xr.open_zarr(store_path(system, init.to_pydatetime()), consolidated=False) as fc:
            fc = fc.load()
        members.add(fc.sizes["member"])
        part = aifs_estimates(fc, ds)
        part["u100"] = speed(aifs_inputs(fc, ds), 100).astype(np.float32)
        part = part.mean("member").assign_coords(lead=("time", fc["lead_h"].values))
        parts.append(part.swap_dims(time="lead").drop_vars("time").expand_dims(init=[init]))
    return xr.concat(parts, "init").assign_attrs(system=system, members=max(members))


def at_valid_times(field: xr.DataArray, forecasts: xr.Dataset) -> xr.DataArray:
    """A (time, lat, lon) field of the store at each forecast's valid time: (init, lead, lat, lon).

    Valid times outside the store's month are NaN.
    """
    init_column = forecasts["init"].values[:, None]
    lead_row = forecasts["lead"].values[None, :].astype("timedelta64[h]")
    valid = init_column + lead_row   # (init, lead)
    at_valid = field.transpose("time", "lat", "lon").reindex(time=pd.DatetimeIndex(valid.ravel()))
    values = at_valid.values.reshape(*valid.shape, *at_valid.shape[1:])
    coords = {
        "init": forecasts["init"],
        "lead": forecasts["lead"],
        "lat": field["lat"],
        "lon": field["lon"],
    }
    return xr.DataArray(values, dims=("init", "lead", "lat", "lon"), coords=coords)


def speed_only_estimates(u_low: xr.DataArray, z_low: float, u100: xr.DataArray) -> xr.Dataset:
    """The methods that need only two wind speeds (z_low and 100 m): tested inside UKV and CERRA."""
    # Drop the scalar height coords
    u_low = u_low.reset_coords(drop=True)
    u100 = u100.reset_coords(drop=True)
    alpha = profiles.shear_exponent(u_low, z_low, u100, 100.0)
    return xr.Dataset({
        "pow_1/7": profiles.power_law(u_low, z_low, HUB, 1 / 7),
        "persist_100": u100,
        "pow_dynamic": profiles.power_law(u100, 100.0, HUB, alpha),
        "log_fit_z0": profiles.log_linear(u_low, z_low, u100, 100.0, HUB),
    })


# --- Scores -------------------------------------------------------------------------------

def _flat(da: xr.DataArray, like: xr.DataArray) -> np.ndarray:
    return np.asarray(da.broadcast_like(like).transpose(*like.dims).values).ravel()


def score_table(
    estimates: xr.Dataset,
    ref: xr.DataArray,
    mask: xr.DataArray | None = None,
) -> pd.DataFrame:
    """Bias (estimate - reference), MAE, RMSE, correlation and count per estimate, by RMSE."""
    r = _flat(ref, ref).astype(np.float64)  # float32 sums drift over millions of points
    keep = np.isfinite(r) & (_flat(mask, ref).astype(bool) if mask is not None else True)
    rows = {}
    for name in estimates.data_vars:
        e = _flat(estimates[name], ref).astype(np.float64)
        ok = keep & np.isfinite(e)
        d = e[ok] - r[ok]
        rows[name] = {"bias": d.mean(), "mae": np.abs(d).mean(), "rmse": np.sqrt((d**2).mean()),
                      "r": np.corrcoef(e[ok], r[ok])[0, 1], "n": int(ok.sum())}
    return pd.DataFrame(rows).T.sort_values("rmse").astype({"n": int})


def scores_by(estimates: xr.Dataset, ref: xr.DataArray, groups: xr.DataArray, metric: str = "rmse",
              mask: xr.DataArray | None = None) -> pd.DataFrame:
    """`metric` (rmse, mae or bias) of every estimate per group label: (group, method) table."""
    reference = _flat(ref, ref).astype(np.float64)  # float32 sums drift over millions of points
    group = _flat(groups, ref)
    keep = np.isfinite(reference)
    if mask is not None:
        keep = keep & _flat(mask, ref).astype(bool)
    frames = {}
    for name in estimates.data_vars:
        estimate = _flat(estimates[name], ref).astype(np.float64)
        valid = keep & np.isfinite(estimate)
        error = pd.Series(estimate[valid] - reference[valid])
        scores = {
            "rmse": np.sqrt((error ** 2).groupby(group[valid]).mean()),
            "mae": error.abs().groupby(group[valid]).mean(),
            "bias": error.groupby(group[valid]).mean(),
        }
        frames[name] = scores[metric]
    return pd.DataFrame(frames)


# --- Low-level jets -----------------------------------------------------------------------

def low_level_jet(
    profile: xr.DataArray,
    dim: str,
    min_excess: float = 2.0,
    min_ratio: float = 0.25,
) -> xr.DataArray:
    """True where the profile has a wind maximum below its top that exceeds the minimum above
    it by at least `min_excess` m/s and `min_ratio`, within the profile (in the style of
    Baas et al. 2009, doi:10.1175/2009JAMC1965.1)."""
    values = profile.transpose(..., dim).values
    imax = np.nanargmax(np.where(np.isfinite(values), values, -np.inf), axis=-1)
    vmax = np.take_along_axis(values, imax[..., None], -1)[..., 0]
    above = np.where(np.arange(values.shape[-1]) > imax[..., None], values, np.inf)
    vmin_above = np.min(above, axis=-1)
    below_top = imax < values.shape[-1] - 1
    large_excess = vmax - vmin_above >= min_excess
    large_ratio = vmax >= (1 + min_ratio) * vmin_above
    jet = below_top & large_excess & large_ratio
    dims = [d for d in profile.transpose(..., dim).dims if d != dim]
    return xr.DataArray(jet & np.isfinite(vmax), coords={d: profile[d] for d in dims}, dims=dims)


# --- Machine learning (AIFS-available predictors only) --------------------------------------

def features(ds: xr.Dataset) -> xr.Dataset:
    """Predictors that AIFS outputs too.

    10 and 100 m wind, 2t, 2d, skt, sp, tcc, ssrd, plus statics and time.
    """
    ws10 = speed(ds, 10)
    ws100 = speed(ds, 100)
    direction_100 = np.radians(direction(ds, 100))
    veer = (direction(ds, 100) - direction(ds, 10) + 180) % 360 - 180
    local_hour = (ds.time.dt.hour + ds.lon / 15.0) % 24
    hour_angle = 2 * np.pi * local_hour / 24
    return xr.Dataset({
        "ws10": ws10,
        "ws100": ws100,
        "alpha_10_100": profiles.shear_exponent(ws10, 10.0, ws100, 100.0),
        "dir100_sin": np.sin(direction_100),
        "dir100_cos": np.cos(direction_100),
        "veer_10_100": veer,
        "t2m_minus_skt": ds["t2m"] - ds["skt"],
        "t2m_minus_d2m": ds["t2m"] - ds["d2m"],
        "sp_hpa": ds["sp"] / 100,
        "tcc": ds["tcc"],
        "ssrd": ds["ssrd"],
        "lsm": ds["lsm"].broadcast_like(ws10),
        "z_sfc": ds["z_sfc"].broadcast_like(ws10),
        "hour_sin": np.sin(hour_angle).broadcast_like(ws10),
        "hour_cos": np.cos(hour_angle).broadcast_like(ws10),
    }).transpose("time", "lat", "lon")


def spatial_blocks(ds: xr.Dataset, size_deg: float = 2.5) -> xr.DataArray:
    """Block id of each cell, for leave-blocks-out cross-validation."""
    iy = np.floor((ds.lat - ds.lat.min()) / size_deg).astype(int)
    ix = np.floor((ds.lon - ds.lon.min()) / size_deg).astype(int)
    return (iy * 1000 + ix).rename("block")


# Output-name suffix of the forests per training target
ML_SUFFIX = {"ref_era5_ml": "", "ref_ukv": "_ukv"}
FOLD_SCHEMES = ("space", "space+time")


def ml_cache_path(ds: xr.Dataset, target: str, folds: str = "space") -> Path:
    """Where `ml_estimates` keeps its predictions for the months of `ds`, `target` and `folds`."""
    tags = "-".join(month.replace("-", "") for month in np.unique(months_of(ds)))
    name = f"{tags}_ml_{target.removeprefix('ref_')}_{folds.replace('+', '-')}.nc"
    return paths.resolve(CONFIG["store_dir"]) / name


def _space_folds(blocks: np.ndarray, n_splits: int, seed: int):
    """(train, test) positions holding out whole spatial blocks (GroupKFold)."""
    from sklearn.model_selection import GroupKFold

    folds = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from folds.split(blocks, groups=blocks)


def _space_time_folds(blocks: np.ndarray, months: np.ndarray, n_splits: int, seed: int):
    """(train, test) positions where each test set is one month and one fold of blocks.

    Its model trains on the other months and the other blocks only, so it has seen neither
    the season nor the place it predicts.
    """
    rng = np.random.default_rng(seed)
    block_folds = np.array_split(rng.permutation(np.unique(blocks)), n_splits)
    for month in np.unique(months):
        in_month = months == month
        for fold_blocks in block_folds:
            in_blocks = np.isin(blocks, fold_blocks)
            train = np.flatnonzero(~in_month & ~in_blocks)
            test = np.flatnonzero(in_month & in_blocks)
            if np.any(months[train] == month):
                raise AssertionError(f"rows of {month} leaked into its own training set")
            yield train, test


def ml_estimates(
    ds: xr.Dataset,
    target: xr.DataArray,
    folds: str = "space",
    n_splits: int = 5,
    n_train: int = 300_000,
    n_trees: int = 100,
    seed: int = 0,
    cache: Path | None = None,
) -> tuple[xr.Dataset, pd.DataFrame]:
    """Out-of-fold predictions of `rf_alpha` and `rf_increment`, and permutation importances.

    `rf_alpha` learns the shear exponent α between 100 m and the hub height and applies it
    to U100 (a physics-ML hybrid, as Liu et al. 2024, doi:10.5194/acp-24-4047-2024);
    `rf_increment` learns U_hub - U100 directly. `target` is a 150 m reference of
    `references(ds)`; the outputs of a target other than ERA5 model levels carry its
    `ML_SUFFIX` (`rf_alpha_ukv`). Only cells and hours where `target` is valid are used.

    `folds="space"` holds out whole 2.5° blocks (GroupKFold), so a cell is never predicted by
    a model trained on its own block. `folds="space+time"` (a store of several months) also
    holds out the month: each month and fold of blocks is predicted by a model trained on
    the other months and the other blocks.
    `cache` (a .nc path, see `ml_cache_path`) stores the result, reused when it exists.
    """
    if cache is not None and Path(cache).exists():
        with xr.open_dataset(cache) as cached:
            out = cached.load()
        return out, pd.read_json(Path(cache).with_suffix(".json"), orient="split")

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance

    if folds not in FOLD_SCHEMES:
        raise ValueError(f"folds must be one of {FOLD_SCHEMES}, not {folds!r}")
    suffix = ML_SUFFIX[target.name]
    X_ds = features(ds)
    names = list(X_ds.data_vars)
    X = np.stack([X_ds[n].values.ravel() for n in names], axis=1).astype(np.float32)
    y = _flat(target, X_ds["ws10"])
    ws100 = X_ds["ws100"].values.ravel()
    groups = _flat(spatial_blocks(ds), X_ds["ws10"])
    months = xr.DataArray(months_of(ds), coords={"time": ds.time}, dims="time")
    months = _flat(months, X_ds["ws10"])
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
    speed_ratio = np.maximum(y, profiles.MIN_SPEED) / np.maximum(ws100, profiles.MIN_SPEED)
    alpha = np.clip(
        np.log(speed_ratio) / np.log(HUB / 100.0),
        -0.5,
        1.5,
    )
    increment = y - ws100
    idx = np.flatnonzero(valid)
    pred_alpha = np.full(y.shape, np.nan, np.float32)
    pred_increment = np.full(y.shape, np.nan, np.float32)
    rng = np.random.default_rng(seed)
    if folds == "space":
        n_folds = n_splits
        splits = _space_folds(groups[idx], n_splits, seed)
    else:
        n_months = len(np.unique(months[idx]))
        if n_months < 2:
            raise ValueError("folds='space+time' needs a store of at least two months")
        n_folds = n_splits * n_months
        splits = _space_time_folds(groups[idx], months[idx], n_splits, seed)
    importances = []
    for fold, (train, test) in enumerate(splits):
        train, test = idx[train], idx[test]
        sample = rng.choice(train, size=min(n_train, train.size), replace=False)
        alpha_rows = sample[ws100[sample] >= 2.0]  # α is noise at near-calm 100 m wind
        model_kw = dict(
            n_estimators=n_trees,
            min_samples_leaf=20,
            max_features=0.5,
            n_jobs=-1,
            random_state=seed,
        )
        rf_a = RandomForestRegressor(**model_kw).fit(X[alpha_rows], alpha[alpha_rows])
        rf_i = RandomForestRegressor(**model_kw).fit(X[sample], increment[sample])
        pred_alpha[test] = ws100[test] * (HUB / 100.0) ** rf_a.predict(X[test])
        pred_increment[test] = ws100[test] + rf_i.predict(X[test])
        if fold == 0:
            check = rng.choice(test, size=min(50_000, test.size), replace=False)
            models = (("rf_alpha", rf_a, alpha), ("rf_increment", rf_i, increment))
            for label, model, yy in models:
                result = permutation_importance(
                    model, X[check], yy[check], n_repeats=3, random_state=seed, n_jobs=1,
                )
                importance_mean = pd.Series(result.importances_mean, index=names)
                importances.append(importance_mean.rename(label + suffix))
        print(
            f"fold {fold + 1}/{n_folds}: trained on {sample.size:,} rows, predicted {test.size:,}",
            flush=True,
        )
    shape = X_ds["ws10"].shape
    dims = X_ds["ws10"].dims
    out = xr.Dataset({"rf_alpha" + suffix: (dims, pred_alpha.reshape(shape)),
                      "rf_increment" + suffix: (dims, pred_increment.reshape(shape))},
                     coords=X_ds["ws10"].coords)
    importance = pd.concat(importances, axis=1).sort_values("rf_alpha" + suffix, ascending=False)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        # The importances first: the .nc is what marks the cache complete
        importance_json = importance.to_json(orient="split").encode()
        files.write_bytes(importance_json, Path(cache).with_suffix(".json"))
        files.write_netcdf(out, Path(cache))
    return out, importance


def forests(
    ds: xr.Dataset,
    refs: xr.Dataset,
    folds: str = "space",
) -> tuple[xr.Dataset, pd.DataFrame]:
    """`ml_estimates` for every training target of `ML_SUFFIX`, cached, merged into one result."""
    runs = [
        ml_estimates(ds, refs[target], folds, cache=ml_cache_path(ds, target, folds))
        for target in ML_SUFFIX
    ]
    predictions = xr.merge([run[0] for run in runs])
    importance = pd.concat([run[1] for run in runs], axis=1)
    return predictions, importance
