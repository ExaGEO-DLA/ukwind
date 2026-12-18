"""Tables behind `twp_eda.ipynb`: the UK farms of thewindpower.net, their turbines and hub
heights, the power curves, and the links to the Elexon wind units.

`farms` is `read.farms()`, `models` is `read.turbine_models()`, `curves` is
`read.power_curves()`, `units` is `read.bm_units()` and `turbines` is
`ukwind.data.twp.build.load()`, the per-unit table with the fixes of `site_overrides.yaml`.
Functions named `*_facts` return a column of formatted values to show as a table; the others
return frames to plot or analyse further.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


IN_PRODUCTION = "Production"
BUILT = ("Production", "Dismantled")
KW_PER_MW = 1e3
KW_PER_GW = 1e6
MW_PER_GW = 1e3
# The hub height the hub-height work extrapolates to (`hub.hub_height` in config.yaml)
TARGET_HUB_HEIGHT_M = 150
# A curve reaches its rated power at the first speed within this share of its highest output
RATED_SHARE = 0.995
FIELDS = {
    "lat": "position",
    "model": "turbine model",
    "hub_height_m": "hub height",
    "turbines": "number of turbines",
    "total_kw": "capacity",
    "commissioned": "commissioning year",
    "operator": "operator",
    "altitude_m": "altitude",
}


def _facts(rows: dict[str, object]) -> pd.DataFrame:
    return pd.Series(rows, name="value").to_frame()


def _gw(kw: pd.Series) -> float:
    return kw.sum() / KW_PER_GW


def _mw(kw: pd.Series) -> float:
    return kw.sum() / KW_PER_MW


def _share(part: float, whole: float) -> str:
    return f"{part / whole:.0%}"


def in_production(farms: pd.DataFrame) -> pd.DataFrame:
    return farms[farms.status == IN_PRODUCTION]


def with_curve(farms: pd.DataFrame, models: pd.DataFrame) -> pd.Series:
    """True for the farms whose turbine (manufacturer and model) has a power curve."""
    curve_keys = pd.MultiIndex.from_frame(models[["manufacturer", "model"]])
    farm_keys = pd.MultiIndex.from_frame(farms[["manufacturer", "model"]])
    return pd.Series(farm_keys.isin(curve_keys), index=farms.index)


# The farms

def overview_facts(
    farms: pd.DataFrame, models: pd.DataFrame, units: pd.DataFrame,
) -> pd.DataFrame:
    producing = in_production(farms)
    capacity_kw = producing.total_kw
    offshore_kw = capacity_kw[producing.offshore]
    curve_kw = capacity_kw[with_curve(producing, models)]
    linked_units = units.twp_id.notna().sum()
    return _facts({
        "farm records (a farm, or one phase of it)": f"{len(farms):,}",
        "in production": f"{len(producing):,}",
        "capacity in production": f"{_gw(capacity_kw):.1f} GW",
        "turbines in production": f"{producing.turbines.sum():,}",
        "offshore share of that capacity": _share(offshore_kw.sum(), capacity_kw.sum()),
        "share of that capacity whose turbine has a power curve": _share(
            curve_kw.sum(), capacity_kw.sum(),
        ),
        "turbine models with a power curve": f"{len(models):,}",
        "Elexon BM units linked to a farm record": f"{linked_units} of {len(units)}",
        "records last updated": (
            f"{farms.updated.min():%Y-%m} to {farms.updated.max():%Y-%m}"
        ),
    })


def by_status(farms: pd.DataFrame) -> pd.DataFrame:
    """Records, turbines and capacity by status, onshore and offshore."""
    location = farms.offshore.map({False: "onshore", True: "offshore"}).rename("where")
    table = farms.groupby(["status", location]).agg(
        records=("name", "size"),
        turbines=("turbines", "sum"),
        capacity_gw=("total_kw", _gw),
    )
    return table.unstack("where", fill_value=0).sort_values(
        ("capacity_gw", "onshore"), ascending=False,
    )


def completeness(farms: pd.DataFrame) -> pd.DataFrame:
    """Share of records with each field, over all records and over the capacity in production."""
    producing = in_production(farms)
    rows = {}
    for column, label in FIELDS.items():
        known_kw = producing.total_kw[producing[column].notna()].sum()
        rows[label] = {
            "records": farms[column].notna().sum(),
            "share_of_records": farms[column].notna().mean(),
            "share_of_capacity_in_production": known_kw / producing.total_kw.sum(),
        }
    return pd.DataFrame(rows).T.astype({"records": int})


# Hub heights and turbines

def hub_heights(farms: pd.DataFrame) -> pd.DataFrame:
    """Hub height of the farms in production, onshore and offshore [m]."""
    producing = in_production(farms)
    location = producing.offshore.map({False: "onshore", True: "offshore"}).rename("where")
    heights = producing.hub_height_m
    table = heights.groupby(location).describe(percentiles=[0.25, 0.5, 0.75])
    above_target = (heights >= TARGET_HUB_HEIGHT_M).groupby(location).sum()
    table = table.assign(
        share_known=heights.notna().groupby(location).mean(),
        at_or_above_150_m=above_target,
    )
    return table.rename(columns={"count": "farms_known", "50%": "median"})


def through_time(farms: pd.DataFrame) -> pd.DataFrame:
    """Hub height and turbine size of every farm built (in production or since dismantled),
    by commissioning year.
    """
    built = farms[farms.status.isin(BUILT) & farms.commissioned.notna()]
    turbine_mw = built.turbine_kw / KW_PER_MW
    columns = {
        "commissioned": built.commissioned.astype(int),
        "offshore": built.offshore,
        "hub_height_m": built.hub_height_m,
        "turbine_mw": turbine_mw,
        "total_kw": built.total_kw,
    }
    return pd.DataFrame(columns)


def yearly_median(time_table: pd.DataFrame, column: str) -> pd.Series:
    """Median of `column` per commissioning year, over the years with at least 3 farms."""
    values = time_table.dropna(subset=[column]).groupby("commissioned")[column]
    medians = values.median()
    return medians[values.size() >= 3]


def installed_models(farms: pd.DataFrame, models: pd.DataFrame) -> pd.DataFrame:
    """Turbine models in production, largest installed capacity first."""
    producing = in_production(farms).dropna(subset=["model"])
    producing = producing.assign(has_curve=with_curve(producing, models))
    table = producing.groupby(["manufacturer", "model"]).agg(
        farms=("name", "size"),
        turbines=("turbines", "sum"),
        capacity_mw=("total_kw", _mw),
        median_hub_height_m=("hub_height_m", "median"),
        offshore_farms=("offshore", "sum"),
        has_curve=("has_curve", "first"),
    )
    return table.sort_values("capacity_mw", ascending=False)


def manufacturers(farms: pd.DataFrame) -> pd.DataFrame:
    """Capacity in production by manufacturer, and its share of the capacity with one known."""
    producing = in_production(farms).dropna(subset=["manufacturer"])
    table = producing.groupby("manufacturer").agg(
        farms=("name", "size"),
        capacity_gw=("total_kw", _gw),
    )
    table = table.assign(share=table.capacity_gw / table.capacity_gw.sum())
    return table.sort_values("capacity_gw", ascending=False)


# Power curves

def curve_speeds(curves: pd.DataFrame) -> pd.DataFrame:
    """Cut-in, rated and cut-out speed of each curve [m/s].

    Cut-in is the first speed with output, rated the first within `RATED_SHARE` of the
    highest output, and cut-out the first speed above rated with no output again (missing
    where the curve still produces at 35 m/s).
    """
    speeds = curves.columns.to_series()
    rated_kw = curves.max(axis=1)
    producing = curves.gt(0)
    cut_in = producing.idxmax(axis=1)
    at_rated = curves.ge(rated_kw.mul(RATED_SHARE), axis=0)
    rated = at_rated.idxmax(axis=1)
    above_rated = pd.DataFrame(
        speeds.to_numpy()[None, :] > rated.to_numpy()[:, None],
        index=curves.index,
        columns=curves.columns,
    )
    stopped = above_rated & ~producing
    cut_out = stopped.idxmax(axis=1).where(stopped.any(axis=1))
    return pd.DataFrame({
        "rated_kw": rated_kw,
        "cut_in_m_s": cut_in,
        "rated_m_s": rated,
        "cut_out_m_s": cut_out,
    })


def installed_curve_ids(
    farms: pd.DataFrame, models: pd.DataFrame, top_n: int | None = None,
) -> pd.Series:
    """`turbine_id` of the models in production that have a curve, largest installed capacity
    first, named `manufacturer model`.
    """
    installed = installed_models(farms, models)
    installed = installed[installed.has_curve]
    ids = models.reset_index().set_index(["manufacturer", "model"]).turbine_id
    ids = ids[~ids.index.duplicated()]
    chosen = ids.reindex(installed.index)
    labels = [f"{manufacturer} {model}" for manufacturer, model in chosen.index]
    named = pd.Series(chosen.to_numpy(), index=labels, name="turbine_id")
    return named if top_n is None else named.head(top_n)


def normalised(curves: pd.DataFrame, turbine_ids: pd.Series) -> pd.DataFrame:
    """The curves of `turbine_ids` as a share of their rated power, one row per model label."""
    chosen = curves.loc[turbine_ids.to_numpy()]
    shares = chosen.div(chosen.max(axis=1), axis=0)
    shares.index = turbine_ids.index
    return shares


# The Elexon wind units (`turbines` is `ukwind.data.twp.build.load()`)

def unit_table(turbines: pd.DataFrame) -> pd.DataFrame:
    """Each unit with its farm record: name, turbine, curve, hub height and its source, turbine
    size, and the unit's capacity, farm code and offshore flag.
    """
    columns = {
        "farm": turbines.farm,
        "twp_id": turbines.twp_id,
        "twp_link": turbines.twp_link,
        "twp_name": turbines.twp_name,
        "manufacturer": turbines.manufacturer,
        "model": turbines.model,
        "turbine_id": turbines.turbine_id,
        "hub_height_m": turbines.hub_height_m,
        "hub_source": turbines.hub_source,
        "rotor_m": turbines.rotor_m,
        "turbine_mw": turbines.turbine_kw / KW_PER_MW,
        "capacity_mw": turbines.capacity,
        "offshore": turbines.offshore,
    }
    return pd.DataFrame(columns)


def _gw_of(turbines: pd.DataFrame, rows: pd.Series) -> float:
    return turbines.capacity[rows].sum() / MW_PER_GW


def link_facts(turbines: pd.DataFrame) -> pd.DataFrame:
    """How much of `wind_sites` gets a farm record, a curve and a hub height."""
    total_gw = turbines.capacity.sum() / MW_PER_GW
    linked = turbines.twp_id.notna()
    by_source = turbines.hub_source.value_counts()
    hub_gw = {
        source: _gw_of(turbines, turbines.hub_source == source)
        for source in ("twp", "override", "missing")
    }
    return _facts({
        "wind_sites units": f"{len(turbines)} ({total_gw:.1f} GW)",
        "linked to a farm record": (
            f"{linked.sum()} units, {_gw_of(turbines, linked):.1f} GW"
        ),
        "of which by an override": f"{turbines.twp_link.eq('override').sum()} units",
        "with a turbine model": f"{_gw_of(turbines, turbines.model.notna()):.1f} GW",
        "with a power curve": f"{_gw_of(turbines, turbines.turbine_id.notna()):.1f} GW",
        "hub height from thewindpower.net": (
            f"{by_source.get('twp', 0)} units, {hub_gw['twp']:.1f} GW"
        ),
        "hub height from a sourced override": (
            f"{by_source.get('override', 0)} units, {hub_gw['override']:.1f} GW"
        ),
        "no hub height": f"{by_source.get('missing', 0)} units, {hub_gw['missing']:.1f} GW",
        "with a rotor diameter": f"{_gw_of(turbines, turbines.rotor_m.notna()):.1f} GW",
    })


def by_link(turbines: pd.DataFrame) -> pd.DataFrame:
    """Units and capacity [GW] by where the link comes from and where the hub height does."""
    return turbines.groupby(["twp_link", "hub_source"]).agg(
        units=("farm", "size"),
        gw=("capacity", lambda capacity: capacity.sum() / MW_PER_GW),
    )


def overrides_applied(turbines: pd.DataFrame) -> pd.DataFrame:
    """The units whose link or hub height comes from `site_overrides.yaml`."""
    changed = turbines[turbines.twp_link.eq("override") | turbines.hub_source_url.notna()]
    columns = [
        "farm", "capacity", "twp_id", "alternative_ids", "twp_name", "model", "hub_height_m",
        "hub_source", "hub_source_url",
    ]
    return changed[columns].sort_values("capacity", ascending=False)


def hub_corrections(fixes: dict[str, dict], farms: pd.DataFrame) -> pd.DataFrame:
    """The farm records whose hub height `site_overrides.yaml` (`twp.hub_height`) sets from a
    cited source, `fixes` being `build.overrides()`: thewindpower.net's value, the source's (NaN
    where the source only rules TWP's out), the change [m] and the source link.
    """
    corrected = pd.DataFrame.from_dict(fixes["hub_height"], orient="index")
    records = farms.reindex(corrected.index)
    twp_name = (records.name + " " + records.phase.fillna("")).str.strip()
    source_hub_m = corrected.hub_height_m.astype("float64")
    table = pd.DataFrame({
        "twp_name": twp_name,
        "model": records.model,
        "twp_hub_m": records.hub_height_m,
        "source_hub_m": source_hub_m,
        "change_m": source_hub_m - records.hub_height_m,
        "source": corrected.source,
    })
    return table.rename_axis("twp_id")


def farms_on_several_records(turbines: pd.DataFrame) -> pd.DataFrame:
    """Units of the farm codes whose units point to different first records, to check that
    each record is a phase of the same farm and not a crossed link.
    """
    linked = turbines.dropna(subset=["twp_id"])
    records = linked.groupby("farm").twp_id.nunique()
    several = linked[linked.farm.isin(records[records > 1].index)]
    columns = ["farm", "name", "capacity", "twp_id", "twp_name", "model", "hub_height_m"]
    return several[columns].sort_values(["farm", "name"])


def missing_curves(turbines: pd.DataFrame) -> pd.DataFrame:
    """Turbine models of the units that have no power curve, largest capacity first [MW]."""
    without = turbines[turbines.model.notna() & turbines.turbine_id.isna()]
    table = without.groupby(["manufacturer", "model"]).agg(
        units=("farm", "size"),
        farms=("farm", lambda farm: ", ".join(sorted(set(farm)))),
        capacity_mw=("capacity", "sum"),
    )
    return table.sort_values("capacity_mw", ascending=False)


# Turbine size and curve rating may differ by this share before a record's model is doubted
RATING_TOLERANCE = 0.10


def rating_mismatch(turbines: pd.DataFrame) -> pd.DataFrame:
    """Farm codes whose turbine size (record capacity over turbines) is off the rating of their
    curve by more than `RATING_TOLERANCE`: the record names the wrong model, or a variant.
    """
    with_curve = turbines.dropna(subset=["curve_rated_kw", "turbine_kw"])
    ratio = with_curve.turbine_kw / with_curve.curve_rated_kw
    off = with_curve[(ratio - 1).abs() > RATING_TOLERANCE]
    return off.groupby(["farm", "model"]).agg(
        capacity_mw=("capacity", "sum"),
        turbine_kw=("turbine_kw", "first"),
        curve_rated_kw=("curve_rated_kw", "first"),
    ).sort_values("capacity_mw", ascending=False)


# Hub height against tip height

# A gap above this [m] is listed for checking
GAP_FLAG_M = 15
CHECK_COLUMNS = [
    "twp_name", "capacity_mw", "model", "hub_height_m", "hub_source", "rotor_m",
    "repd_tip_m", "tip_hub_m", "gap_m", "note",
]


def _single(values: pd.Series) -> float:
    """The value of `values` if they all agree, else NaN."""
    distinct = values.dropna().unique()
    return float(distinct[0]) if len(distinct) == 1 else np.nan


def _repd_tips(refs: object, tips: pd.Series) -> pd.Series:
    if not isinstance(refs, str):
        return pd.Series(dtype="float64")
    ids = [int(ref) for ref in refs.split(",")]
    return tips.reindex(ids).dropna()


def hub_versus_tip(turbines: pd.DataFrame, repd_sites: pd.DataFrame) -> pd.DataFrame:
    """Per farm code, the hub height against the one implied by REPD's tip height.

    `tip_hub_m` is REPD's tip height of the farm's sites (`repd_refs`) minus half the rotor,
    and `gap_m` the hub height minus that. Both are left out where the farm's units have more
    than one turbine model or hub height (`note`: several turbines), or its REPD sites give
    different tip heights (`note`: REPD tips differ, with the range). The note also says when
    some of the farm's units have no hub height (REPD's tip may be theirs), and when a REPD tip
    is no higher than the rotor diameter, which is probably the diameter itself.
    """
    tips = repd_sites.tip_height_m
    rows = {}
    for farm, units in turbines.groupby("farm"):
        farm_tips = _repd_tips(units.repd_refs.iloc[0], tips)
        hub = _single(units.hub_height_m)
        rotor = _single(units.rotor_m)
        tip = _single(farm_tips)
        models = units.model.dropna().unique()
        notes = []
        several = len(models) > 1 or units.hub_height_m.dropna().nunique() > 1
        if several:
            notes.append("several turbines")
        if farm_tips.nunique() > 1:
            notes.append(f"REPD tips differ ({farm_tips.min():.0f}-{farm_tips.max():.0f} m)")
        if units.hub_height_m.notna().any() and units.hub_height_m.isna().any():
            notes.append("some units have no hub height")
        if tip <= rotor:
            notes.append("REPD tip is no higher than the rotor diameter")
        tip_hub = tip - rotor / 2 if not several else np.nan
        rows[farm] = {
            "twp_name": " + ".join(units.twp_name.dropna().unique()),
            "capacity_mw": units.capacity.sum(),
            "offshore": bool(units.offshore.fillna(False).any()),
            "model": " + ".join(models),
            "hub_height_m": hub if not several else np.nan,
            "hub_source": "/".join(sorted(units.hub_source.dropna().unique())),
            "rotor_m": rotor,
            "repd_tip_m": tip,
            "tip_hub_m": tip_hub,
            "gap_m": hub - tip_hub if not several else np.nan,
            "note": "; ".join(notes),
        }
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("farm")
    return table.sort_values("capacity_mw", ascending=False)


def hub_tip_facts(check: pd.DataFrame) -> pd.DataFrame:
    """How many farm codes the check covers and how far off they are."""
    compared = check.dropna(subset=["gap_m"])
    with_tip = check.repd_tip_m.notna()
    far_off = compared.gap_m.abs() > GAP_FLAG_M
    return _facts({
        "farm codes with one REPD tip height": f"{with_tip.sum()} of {len(check)}",
        "compared (one turbine, hub and rotor known)": (
            f"{len(compared)} farm codes, {compared.capacity_mw.sum() / MW_PER_GW:.1f} GW"
        ),
        "median gap (hub − tip-implied hub)": f"{compared.gap_m.median():+.1f} m",
        f"gap over {GAP_FLAG_M} m": f"{far_off.sum()} farm codes",
    })


def offshore_hubs(check: pd.DataFrame) -> pd.DataFrame:
    """The offshore farm codes of `hub_versus_tip`, largest first, with the running share of
    the offshore capacity.
    """
    offshore = check[check.offshore].copy()
    share = offshore.capacity_mw.cumsum() / offshore.capacity_mw.sum()
    offshore.insert(2, "cumulative_share", share)
    return offshore[["cumulative_share", *CHECK_COLUMNS]]
