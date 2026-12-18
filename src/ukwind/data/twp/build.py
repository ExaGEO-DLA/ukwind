"""Give each Elexon wind unit its turbine, power curve and hub height from thewindpower.net.

Reads: `data/processed/wind_sites.parquet` (`sites.output`), `data/raw/twp/` (`twp.raw_dir`),
    `data/raw/repd/` and `site_overrides.yaml` (`twp`)
Writes: `data/processed/wind_turbines.parquet` (`twp.output`)
Run: python -m ukwind.data.twp.build   (after python -m ukwind.data.sites)

One row per unit of `wind_sites`. Its farm record comes from the BM unit file of the extract,
or from `site_overrides.yaml` (`twp.units`) where the file is crossed or has no link. The first
record of a unit gives its turbine and hub height; further records are other phases.

- `turbine_id` is the power curve whose manufacturer and model are the record's, or the curve
  named for that model in `twp.models` (the same machine, spelt differently).
- `hub_height_m` is the record's, or the value of a cited source in `twp.hub_height` (a
  correction or a confirmation; offshore above LAT, East Anglia One above mean sea level), which
  always carries its link
  (`hub_source_url`). An entry can also remove a value that a source contradicts, when no source
  gives the right one. Where the first record has no hub height and no correction, a further
  record of the same unit with the same turbine model gives it (Hornsea One: Heron Wind takes
  Njord's).
  `hub_source` is `twp`, `override` or `missing`; a missing hub height is never estimated.
- `rotor_m` is read from the model name (`rotor_diameter`), or from `twp.rotors`.

The table is kept separate from `wind_sites` because the extract is licensed: `ukwind.data.sites`
runs from public data alone. `load()` joins the two.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
import yaml

from ukwind import files, paths
from ukwind.data import sites
from ukwind.data.repd import read as repd
from ukwind.data.twp import read, summary


CONFIG = paths.config("twp")
OUTPUT = paths.resolve(CONFIG["output"])
SECTIONS = ("units", "hub_height", "rotors", "models")
# A model name gives the rotor diameter [m] in one of these places, tried in order
ROTOR_PATTERNS = (
    # Letters, rotor, then the rating: V164/9500, N133/4800, E82/3000, MM82/2050
    re.compile(r"^[A-Za-z]+(\d+)/"),
    # Rating, then rotor after the last dash: SWT-6.0-154, SG 8.0-167 DD, SWT-2.3-82 VS
    re.compile(r"-(\d+)(?: DD| VS)?$"),
    # Rotor straight after a letter at the end: 3.4M114, MM82
    re.compile(r"[A-Za-z](\d{2,3})$"),
)
# A larger number where the rotor should be is a rating (Nordtank NTK600/43 is 600 kW, 43 m)
MAX_ROTOR_M = 260
EARTH_RADIUS_KM = 6371
CANDIDATES_SHOWN = 3


def model_key(manufacturer: pd.Series, model: pd.Series) -> pd.Series:
    """`Manufacturer model`, the name of a turbine model in `site_overrides.yaml`."""
    return manufacturer.astype("string") + " " + model.astype("string")


def rotor_diameter(model: object) -> float:
    """Rotor diameter [m] read from a model name, or NaN where the name does not give it."""
    if not isinstance(model, str):
        return np.nan
    for pattern in ROTOR_PATTERNS:
        found = pattern.search(model.strip())
        if found:
            diameter = float(found.group(1))
            return diameter if diameter <= MAX_ROTOR_M else np.nan
    return np.nan


def overrides() -> dict[str, dict]:
    """The `twp` section of `site_overrides.yaml`: `units`, `hub_height`, `rotors`, `models`."""
    content = yaml.safe_load(sites.OVERRIDES_PATH.read_text(encoding="utf-8")) or {}
    section = content.get("twp") or {}
    return {name: section.get(name) or {} for name in SECTIONS}


def _check(fixes: dict[str, dict], units: pd.Index, farms: pd.DataFrame, models: pd.DataFrame):
    """Raise if an override names an unknown unit, record, model or curve, or has no source."""
    problems = []
    unknown_units = sorted(set(fixes["units"]) - set(units))
    if unknown_units:
        problems.append(f"units not in wind_sites: {unknown_units}")
    linked_ids = {twp_id for entry in fixes["units"].values() for twp_id in entry["twp_ids"]}
    hub_ids = set(fixes["hub_height"])
    unknown_ids = sorted((linked_ids | hub_ids) - set(farms.index))
    if unknown_ids:
        problems.append(f"farm records not in the extract: {unknown_ids}")
    farm_models = set(model_key(farms.manufacturer, farms.model).dropna())
    unknown_models = sorted((set(fixes["rotors"]) | set(fixes["models"])) - farm_models)
    if unknown_models:
        problems.append(f"models not in the farm file: {unknown_models}")
    curve_ids = {entry["turbine_id"] for entry in fixes["models"].values()}
    unknown_curves = sorted(curve_ids - set(models.index))
    if unknown_curves:
        problems.append(f"curves not in the power curve file: {unknown_curves}")
    sourced = list(fixes["hub_height"].items()) + list(fixes["rotors"].items())
    unsourced = sorted(str(key) for key, entry in sourced if not entry.get("source"))
    if unsourced:
        problems.append(f"corrections without a source: {unsourced}")
    if problems:
        raise ValueError("site_overrides.yaml (twp): " + "; ".join(problems))


def _links(units: pd.Index, fixes: dict[str, dict]) -> pd.DataFrame:
    """Farm record (`twp_id`), further records and where the link comes from, per unit."""
    links = read.bm_units().reindex(units)
    link = pd.Series("none", index=units).where(links.twp_id.isna(), "bmu_file")
    for unit, entry in fixes["units"].items():
        first, *further = entry["twp_ids"]
        links.loc[unit, "twp_id"] = first
        links.loc[unit, "alternative_ids"] = ",".join(str(twp_id) for twp_id in further) or pd.NA
        link[unit] = "override"
    return links.assign(twp_link=link)


def _record_hubs(farms: pd.DataFrame, fixes: dict[str, dict]) -> pd.DataFrame:
    """Hub height of every farm record, its source and link, with the corrections applied."""
    hubs = pd.DataFrame({
        "hub_height_m": farms.hub_height_m.astype("float64"),
        "hub_source": pd.Series("twp", index=farms.index).where(
            farms.hub_height_m.notna(), "missing",
        ),
        "hub_source_url": pd.Series(pd.NA, index=farms.index, dtype="string"),
        "hub_corrected": False,
    })
    for twp_id, entry in fixes["hub_height"].items():
        height = entry["hub_height_m"]
        corrected = height is not None
        hubs.loc[twp_id, "hub_height_m"] = float(height) if corrected else np.nan
        hubs.loc[twp_id, "hub_source"] = "override" if corrected else "missing"
        hubs.loc[twp_id, "hub_source_url"] = entry["source"]
        hubs.loc[twp_id, "hub_corrected"] = True
    return hubs


def _further_ids(alternative_ids: object) -> list[int]:
    if not isinstance(alternative_ids, str):
        return []
    return [int(twp_id) for twp_id in alternative_ids.split(",")]


def _unit_hubs(links: pd.DataFrame, farms: pd.DataFrame, hubs: pd.DataFrame) -> pd.DataFrame:
    """Each unit's hub height: its first record's, else a further record's with the same model."""
    keys = model_key(farms.manufacturer, farms.model)
    rows = {}
    for unit, twp_id, alternative_ids in zip(links.index, links.twp_id, links.alternative_ids):
        if pd.isna(twp_id):
            rows[unit] = {"hub_height_m": np.nan, "hub_source": "missing", "hub_source_url": pd.NA}
            continue
        chosen = hubs.loc[twp_id]
        same_model = [
            other for other in _further_ids(alternative_ids)
            if pd.notna(keys[other]) and keys[other] == keys[twp_id]
            and pd.notna(hubs.hub_height_m[other])
        ]
        if pd.isna(chosen.hub_height_m) and not chosen.hub_corrected and same_model:
            chosen = hubs.loc[same_model[0]]
        rows[unit] = chosen[["hub_height_m", "hub_source", "hub_source_url"]].to_dict()
    table = pd.DataFrame.from_dict(rows, orient="index")
    return table.astype({
        "hub_height_m": "float64", "hub_source": "string", "hub_source_url": "string",
    })


def _curve_ids(records: pd.DataFrame, models: pd.DataFrame, fixes: dict[str, dict]) -> pd.Series:
    """`turbine_id` of the curve of each record's model: same name, else a `twp.models` alias."""
    names = models.reset_index().drop_duplicates(["manufacturer", "model"])
    exact = names.set_index(model_key(names.manufacturer, names.model)).turbine_id
    aliases = pd.Series({key: entry["turbine_id"] for key, entry in fixes["models"].items()})
    keys = model_key(records.manufacturer, records.model)
    found = keys.map(exact).fillna(keys.map(aliases))
    return found.astype("Int64")


def turbines(where: pd.DataFrame) -> pd.DataFrame:
    """The turbine columns of every unit in `where` (`sites.read()`), indexed by unit."""
    farms = read.farms()
    models = read.turbine_models()
    fixes = overrides()
    _check(fixes, where.index, farms, models)

    links = _links(where.index, fixes)
    records = farms.reindex(links.twp_id.astype("float64").to_numpy())
    records.index = links.index
    turbine_id = _curve_ids(records, models, fixes)
    curve_rated_kw = models.rated_kw.reindex(turbine_id.astype("float64").to_numpy()).to_numpy()
    rotor_m = records.model.map(rotor_diameter)
    rotor_fixes = pd.Series({key: entry["rotor_m"] for key, entry in fixes["rotors"].items()})
    fixed_rotor = model_key(records.manufacturer, records.model).map(rotor_fixes)
    rotor_m = fixed_rotor.astype("float64").fillna(rotor_m)
    twp_name = (records.name + " " + records.phase.fillna("")).str.strip()
    hubs = _unit_hubs(links, farms, _record_hubs(farms, fixes))

    columns = {
        "twp_id": links.twp_id.astype("Int64"),
        "alternative_ids": links.alternative_ids.astype("string"),
        "twp_link": links.twp_link.astype("string"),
        "twp_name": twp_name.astype("string"),
        "twp_status": records.status.astype("string"),
        "manufacturer": records.manufacturer.astype("string"),
        "model": records.model.astype("string"),
        "turbine_id": turbine_id,
        "curve_rated_kw": curve_rated_kw,
        "turbine_kw": records.turbine_kw.astype("float64"),
        "hub_height_m": hubs.hub_height_m,
        "hub_source": hubs.hub_source,
        "hub_source_url": hubs.hub_source_url,
        "rotor_m": rotor_m,
    }
    return pd.DataFrame(columns, index=links.index).rename_axis("unit").sort_index()


def load() -> pd.DataFrame:
    """The per-unit table: `sites.read()` with the turbine columns `python -m
    ukwind.data.twp.build` wrote, indexed by Elexon unit id.

    `twp_id` is the unit's farm record and `alternative_ids` its further records; `twp_link`
    says where the link comes from (`bmu_file`, `override`, `none`). `twp_name`, `twp_status`,
    `manufacturer` and `model` are the record's. `turbine_id` is its power curve
    (`read.power_curves()`), `curve_rated_kw` the curve's highest output and `turbine_kw` the
    record's capacity over its turbines: they disagree where the record names the wrong model.
    `hub_height_m` [m] with `hub_source` (`twp`, `override`, `missing`) and `hub_source_url`,
    and `rotor_m` [m].
    """
    if not OUTPUT.exists():
        raise FileNotFoundError(f"{OUTPUT} not found: run python -m ukwind.data.twp.build")
    where = sites.read()
    table = pd.read_parquet(OUTPUT).set_index("unit")
    if not table.index.sort_values().equals(where.index.sort_values()):
        raise ValueError(
            f"{OUTPUT} and {sites.OUTPUT} list different units: run python -m ukwind.data.twp.build"
        )
    return where.join(table)


def _distance_km(lat: float, lon: float, lats: pd.Series, lons: pd.Series) -> pd.Series:
    """Great-circle distance [km] from one point to many."""
    lat_1, lon_1 = np.radians(lat), np.radians(lon)
    lat_2, lon_2 = np.radians(lats), np.radians(lons)
    half_chord = (
        np.sin((lat_2 - lat_1) / 2) ** 2
        + np.cos(lat_1) * np.cos(lat_2) * np.sin((lon_2 - lon_1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(half_chord))


def link_candidates(table: pd.DataFrame, farms: pd.DataFrame) -> pd.DataFrame:
    """For each unlinked unit, the farm records whose name starts with the unit's farm name,
    with their capacity and distance, to check by hand and add to `twp.units`.
    """
    keys = [sites.name_key(name) for name in farms.name]
    record_keys = pd.Series(keys, index=farms.index, dtype=object)
    rows = []
    for unit, unit_row in table[table.twp_link == "none"].iterrows():
        key = sites.name_key(unit_row["name"])
        if not key:
            continue
        matches = record_keys[record_keys.map(lambda record: record[:1] == key[:1])].index
        if not len(matches):
            continue
        chosen = farms.loc[matches]
        distance = _distance_km(unit_row.lat, unit_row.lon, chosen.lat, chosen.lon)
        nearest = distance.sort_values().head(CANDIDATES_SHOWN)
        for twp_id, km in nearest.items():
            rows.append({
                "unit": unit,
                "name": unit_row["name"],
                "capacity_mw": unit_row.capacity,
                "twp_id": twp_id,
                "twp_name": farms.name[twp_id],
                "twp_mw": farms.total_kw[twp_id] / summary.KW_PER_MW,
                "status": farms.status[twp_id],
                "km": km,
            })
    return pd.DataFrame(rows)


def report(table: pd.DataFrame) -> None:
    """Print link coverage, curve coverage and the hub-versus-tip check."""
    print(summary.link_facts(table).to_string())
    print("\nUnits by link:")
    print(summary.by_link(table).round(2).to_string())

    candidates = link_candidates(table, read.farms())
    unlinked = table[table.twp_link == "none"]
    print(f"\nStill unlinked ({len(unlinked)} units):")
    print(unlinked[["farm", "name", "capacity"]].round(1).to_string())
    if len(candidates):
        print("\nCandidate records for them (check name, capacity and distance by hand):")
        print(candidates.round(1).to_string(index=False))

    mixed = summary.farms_on_several_records(table)
    if len(mixed):
        print(f"\nFarm codes whose units point to different records ({mixed.farm.nunique()}):")
        print(mixed.round(1).to_string())

    print("\nModels with no power curve:")
    print(summary.missing_curves(table).round(0).to_string())
    mismatched = summary.rating_mismatch(table)
    if len(mismatched):
        print(
            "\nTurbine size (capacity / turbines) and curve rating disagree by more than "
            f"{summary.RATING_TOLERANCE:.0%}: the record probably names the wrong model"
        )
        print(mismatched.round(0).to_string())

    check = summary.hub_versus_tip(table, repd.sites())
    print("\nHub height against REPD tip height − rotor / 2, per farm code:")
    print(summary.hub_tip_facts(check).to_string())
    far_off = check[check.gap_m.abs() > summary.GAP_FLAG_M]
    print(f"\nGap over {summary.GAP_FLAG_M:.0f} m ({len(far_off)} farm codes):")
    print(far_off[summary.CHECK_COLUMNS].round(1).to_string())
    print("\nOffshore farm codes, largest first:")
    print(summary.offshore_hubs(check).round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.parse_args()
    where = sites.read()
    table = turbines(where)
    files.write_parquet(table.reset_index(), OUTPUT)
    report(where.join(table))
    print(f"\n-> {OUTPUT}")


if __name__ == "__main__":
    main()
