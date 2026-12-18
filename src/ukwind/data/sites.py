"""Locate the Elexon wind units: Elexon id -> NESO name -> REPD sites -> `sites.output`.

Reads: `data/raw/elexon/`, `data/raw/neso/`, `data/raw/repd/`, `data/raw/emodnet/` and
    `site_overrides.yaml`
Writes: `data/processed/wind_sites.parquet` (`sites.output`)
Run: python -m ukwind.data.sites

Elexon has the metered output of each wind BM unit but not where it is. The Renewable Energy
Planning Database (REPD) has the coordinates, turbines and start date of every wind site, but
no unit ids. NESO's wind forecast list joins the two: it is keyed on the same unit id as
Elexon and gives each unit a readable name (`Hornsea A1`, `Black Law`). REPD's point for an
offshore farm can be tens of km from its turbines, so offshore positions come from the farm
outlines of EMODnet instead.

The units of one Elexon farm code (`ukwind.data.elexon.read.farm_code`) are located together:

1. The farm's name is what the NESO names of its units have in common (`Hornsea A1`, `A2`,
   `A3` -> `Hornsea`); a unit NESO does not forecast falls back on its Elexon name.
2. Its candidates are the REPD wind sites in Great Britain, operational or under
   construction, whose name starts with the farm's name or the other way round, ignoring
   words such as "wind farm" and anything in brackets. Failing that, the closest spelling;
   failing that, the same two tests on the sites still awaiting construction.
3. Farms that share a candidate are solved together (Hornsea 1 and 2, Walney 1 to 4): the
   candidates whose capacities add up closest to the farms' are kept, and shared out so that
   each farm's sites match its own capacity. A farm that is one REPD record split into
   several farm codes (Triton Knoll East and West) shares the record.
4. `site_overrides.yaml` (`repd`) replaces the result for the farms where the names fail or
   mislead.
5. An offshore farm takes its position from the EMODnet outlines listed for it in
   `site_overrides.yaml` (`offshore`): the centre of the outlines, and their bounding box.

Onshore, a farm's position is the capacity-weighted centre of its REPD sites. The output has
one row per unit; `match` says how the farm was linked to REPD (`name`, `spelling`,
`override`, `none`), `capacity_ratio` is REPD capacity over the farm's capacity, so a weak
link shows, and `position` says where the coordinates come from (`repd`, `emodnet`).
"""

from __future__ import annotations

import argparse
import difflib
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyproj import Transformer

from ukwind import files, paths
from ukwind.data import emodnet
from ukwind.data.elexon import read as elexon
from ukwind.data.neso import read as neso
from ukwind.data.repd import read as repd


CONFIG = paths.config("sites")
OUTPUT = paths.resolve(CONFIG["output"])
OVERRIDES_PATH = Path(__file__).with_name("site_overrides.yaml")
# REPD statuses a farm's sites are looked for in, tried in this order
STATUSES = (("Operational", "Under Construction"), ("Awaiting Construction",))
# Words that do not tell one wind farm from another
FILLER = {
    "wind", "farm", "windfarm", "offshore", "onshore", "wf", "owf", "the", "of", "and",
    "project", "phase", "extension", "ext", "resubmission", "repowering", "repower", "revised",
    "limited", "ltd", "energy", "bmu",
}
# Numbering of a farm's units
UNIT_TOKEN = re.compile(r"^(\d+|[a-d]\d*|part|unit|module|osp[ew]?)$")
MAX_SPLIT = 5000   # ways of sharing sites out between farms that are tried
MAX_SUBSET_SITES = 12   # the largest candidate sites kept when choosing the best subset
MW_PER_GW = 1e3
BRITISH_NATIONAL_GRID = 27700
WGS84 = 4326


def name_key(text: object) -> tuple[str, ...]:
    """The words that identify a farm in `text`, lower case, without brackets and filler."""
    text = re.sub(r"\(.*?\)", " ", str(text)).lower().replace("'", "")
    words = re.split(r"[^a-z0-9]+", text)
    return tuple(word for word in words if word and word not in FILLER)


def _name_keys(names: pd.Series) -> pd.Series:
    """`name_key` of each name, as tuples.

    `Series.map` on a string column returns the keys as lists, which never equal a farm's
    tuple key, so every farm would fall through to the `spelling` match.
    """
    keys = [name_key(name) for name in names]
    return pd.Series(keys, index=names.index, dtype=object)


def farm_key(names: list[str]) -> tuple[str, ...]:
    """What the names of a farm's units have in common, without the numbering of the units."""
    keys = [name_key(name) for name in names]
    common = list(keys[0])
    for key in keys[1:]:
        common = common[:_shared_prefix_length(common, key)]
    while len(common) > 1 and UNIT_TOKEN.match(common[-1]):
        common.pop()
    return tuple(common)


def _shared_prefix_length(first: list[str], second: tuple[str, ...]) -> int:
    for position, (word, other) in enumerate(zip(first, second)):
        if word != other:
            return position
    return min(len(first), len(second))


def _is_prefix(short: tuple[str, ...], long: tuple[str, ...]) -> bool:
    return bool(short) and len(short) <= len(long) and long[:len(short)] == short


def candidates(key: tuple[str, ...], site_keys: pd.Series) -> tuple[list[int], str]:
    """REPD refs whose name fits `key`, and how: by `name`, by `spelling`, or `none`."""
    if not key:
        return [], "none"
    by_name = [
        ref for ref, site in site_keys.items()
        if _is_prefix(key, site) or _is_prefix(site, key)
    ]
    if by_name:
        return by_name, "name"
    joined = site_keys.map(" ".join)
    close = difflib.get_close_matches(" ".join(key), joined.tolist(), n=1, cutoff=0.85)
    if not close:
        return [], "none"
    return joined.index[joined == close[0]].tolist(), "spelling"


def _closest_subset(refs: list[int], mw: pd.Series, target: float) -> list[int]:
    """The sites whose capacities add up closest to `target` (the fewest sites on a tie)."""
    largest_first = sorted(refs, key=lambda ref: -mw[ref])[:MAX_SUBSET_SITES]
    subsets = (
        list(subset)
        for size in range(1, len(largest_first) + 1)
        for subset in itertools.combinations(largest_first, size)
    )

    def misfit(subset: list[int]) -> tuple[float, int]:
        relative_error = abs(mw[subset].sum() - target) / target
        return round(relative_error, 3), len(subset)

    return min(subsets, key=misfit)


def _sites_of(farm: str, refs: list[int], owners: tuple[str, ...]) -> list[int]:
    return [ref for ref, owner in zip(refs, owners) if owner == farm]


def _share_out(refs: list[int], mw: pd.Series, capacity: pd.Series) -> dict[str, list[int]]:
    """Give each farm in `capacity` the sites of `refs` that fit its capacity best.

    Every site goes to one farm.
    """
    farms = list(capacity.index)
    if len(farms) == 1 or len(refs) < len(farms) or len(farms) ** len(refs) > MAX_SPLIT:
        return {farm: refs for farm in farms}
    best = None
    best_cost = np.inf
    for owners in itertools.product(farms, repeat=len(refs)):
        if len(set(owners)) < len(farms):
            continue
        cost = 0
        for farm in farms:
            site_mw = sum(mw[ref] for ref in _sites_of(farm, refs, owners))
            cost += abs(site_mw - capacity[farm]) / capacity[farm]
        if cost < best_cost:
            best = owners
            best_cost = cost
    return {farm: _sites_of(farm, refs, best) for farm in farms}


def overrides(section: str) -> dict[str, list]:
    """Farm code -> list, from one section of `site_overrides.yaml`.

    The sections are `repd` (REPD refs) and `offshore` (EMODnet names).
    """
    if not OVERRIDES_PATH.is_file():
        return {}
    content = yaml.safe_load(OVERRIDES_PATH.read_text(encoding="utf-8")) or {}
    entries = content.get(section) or {}
    return {farm: list(values or []) for farm, values in entries.items()}


def _offshore_position(names: list[str] | None, polygons: pd.DataFrame | None) -> dict:
    """Centre and bounding box of the EMODnet outlines `names` (nothing if none are listed)."""
    if not names:
        return {}
    shape = emodnet.outline(names, polygons)
    west, south, east, north = shape.bounds
    return {
        "lat": shape.centroid.y,
        "lon": shape.centroid.x,
        "west": west,
        "south": south,
        "east": east,
        "north": north,
        "offshore": True,
        "position": "emodnet",
    }


def farms_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per Elexon farm code (name, capacity, NESO region), and the units behind them."""
    units = elexon.units().reset_index()
    neso_units = neso.units()[["name", "region", "capacity"]]
    neso_units = neso_units.rename(columns={"name": "neso_name", "capacity": "neso_mw"})
    units = units.join(neso_units, on="nationalGridBmUnit")
    units["label"] = units.neso_name.fillna(units.bmUnitName).fillna(units.leadPartyName)
    # NESO's capacity where it has one (it agrees with REPD far better than Elexon's), else
    # Elexon's
    capacity = units.neso_mw.where(units.neso_mw > 0, units.generationCapacity)
    units["capacity"] = capacity.astype("float64")
    by_farm = units.groupby("farm")
    farms = by_farm.agg(
        name=("label", "first"),
        capacity=("capacity", "sum"),
        region=("region", "first"),
    )
    farms["key"] = by_farm.label.apply(lambda labels: farm_key(labels.astype(str).tolist()))
    return farms, units.set_index("elexonBmUnit")


def _link_to_repd(
    farms: pd.DataFrame,
    pool: pd.DataFrame,
    fixed: dict[str, list[int]],
) -> tuple[dict[str, list[int]], dict[str, str]]:
    """The REPD refs of each farm code, and how each was linked.

    Overrides come first, then names: farms whose names fit the same sites are solved as one
    group, which keeps the sites closest to the group's capacity and shares them out.
    """
    site_keys = [_name_keys(pool.name[pool.status.isin(statuses)]) for statuses in STATUSES]
    refs: dict[str, list[int]] = {farm: fixed[farm] for farm in farms.index if farm in fixed}
    how: dict[str, str] = {farm: "override" if refs[farm] else "none" for farm in refs}
    found = {}
    for farm in farms.index.difference(list(fixed)):
        for keys in site_keys:
            found[farm], how[farm] = candidates(farms.key[farm], keys)
            if found[farm]:
                break
        else:
            refs[farm] = []
    claimed = {ref for chosen in refs.values() for ref in chosen}   # sites of an override
    found = {
        farm: [ref for ref in chosen if ref not in claimed]
        for farm, chosen in found.items()
        if chosen
    }

    group_of = pd.Series(_groups_sharing_a_site(found))
    for members in group_of.groupby(group_of).groups.values():
        members = list(members)
        pooled = sorted({ref for farm in members for ref in found[farm]})
        if not pooled:
            refs.update({farm: [] for farm in members})
            how.update({farm: "none" for farm in members})
            continue
        kept = _closest_subset(pooled, pool.mw, farms.capacity[members].sum())
        refs.update(_share_out(kept, pool.mw, farms.capacity[members]))
    return refs, how


def _groups_sharing_a_site(found: dict[str, list[int]]) -> dict[str, str]:
    """Farm code -> group, where farms that share a candidate site are in the same group."""
    group = {farm: farm for farm in found}
    owner: dict[int, str] = {}
    for farm, chosen in found.items():
        for ref in chosen:
            if ref in owner:
                absorbed = group[owner[ref]]
                absorbing = group[farm]
                group = {
                    member: absorbing if current == absorbed else current
                    for member, current in group.items()
                }
            owner[ref] = farm
    return group


def _repd_position(chosen: pd.DataFrame, to_wgs84: Transformer) -> tuple[float, float]:
    """Capacity-weighted centre (lat, lon) of the REPD sites `chosen`."""
    weight = chosen.mw.astype("float64").to_numpy()
    x = np.average(chosen.x.astype("float64"), weights=weight)
    y = np.average(chosen.y.astype("float64"), weights=weight)
    lon, lat = to_wgs84.transform(x, y)
    return lat, lon


def _locate(
    farms: pd.DataFrame,
    every: pd.DataFrame,
    refs: dict[str, list[int]],
    how: dict[str, str],
    outlines: dict[str, list],
) -> pd.DataFrame:
    """`farms` with the position and REPD facts of each farm code."""
    polygons = emodnet.farms() if outlines else None
    to_wgs84 = Transformer.from_crs(BRITISH_NATIONAL_GRID, WGS84, always_xy=True)
    rows = {}
    for farm in farms.index:
        chosen = every.loc[refs[farm]]
        offshore_position = _offshore_position(outlines.get(farm), polygons)
        if chosen.empty:
            rows[farm] = {"match": "none", **offshore_position}
            continue
        lat, lon = _repd_position(chosen, to_wgs84)
        # Farm codes on the same sites
        sharing = [other for other in farms.index if refs[other] == refs[farm]]
        site_mw = float(chosen.mw.sum())
        weight = chosen.mw.astype("float64").to_numpy()
        turbine_mw = chosen.turbine_mw.fillna(chosen.mw / chosen.turbines).astype("float64")
        rows[farm] = {
            "match": how[farm],
            "lat": lat,
            "lon": lon,
            "offshore": bool(chosen.offshore.any()),
            "country": chosen.country.iloc[0],
            "repd_refs": ",".join(str(ref) for ref in refs[farm]),
            "repd_name": " + ".join(chosen.name),
            "repd_mw": site_mw,
            "capacity_ratio": float(chosen.mw.sum() / farms.capacity[sharing].sum()),
            "turbines": int(chosen.turbines.sum()),
            "turbine_mw": float(np.average(turbine_mw, weights=weight)),
            "operational": chosen.operational.min(),
            "status": "/".join(sorted(set(chosen.status))),
            "position": "repd",
        }
        rows[farm].update(offshore_position)
    located = farms.join(pd.DataFrame.from_dict(rows, orient="index"))
    located["offshore"] = located.offshore.astype("boolean")
    located["turbines"] = located.turbines.astype("Int64")
    return located


def match() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Locate every farm. Returns the per-unit table and the per-farm table it was built from."""
    farms, units = farms_table()
    every = repd.sites()
    in_great_britain = every.country.ne("Northern Ireland")
    large_enough = every.mw >= CONFIG["min_site_mw"]
    pool = every[in_great_britain & large_enough & every.x.notna()]
    fixed = overrides("repd")
    outlines = overrides("offshore")
    unknown = sorted((set(fixed) | set(outlines)) - set(farms.index))
    missing = sorted({ref for refs in fixed.values() for ref in refs} - set(every.index))
    if unknown or missing:
        raise ValueError(
            f"site_overrides.yaml: unknown farm codes {unknown}, refs not in REPD {missing}"
        )

    refs, how = _link_to_repd(farms, pool, fixed)
    located = _locate(farms, every, refs, how, outlines)
    table = units[["nationalGridBmUnit", "farm", "label", "region", "capacity"]]
    table = table.rename(columns={"nationalGridBmUnit": "neso_unit", "label": "name"})
    table = table.join(located.drop(columns=["key", "name", "capacity", "region"]), on="farm")
    return table.rename_axis("unit").sort_index(), located


def read() -> pd.DataFrame:
    """The table `python -m ukwind.data.sites` wrote, indexed by Elexon unit id.

    `neso_unit` is the system operator's id, `farm` the farm code, `name` and `region` NESO's,
    `capacity` NESO's latest capacity [MW] (Elexon's where NESO has none). `lat`, `lon` are
    WGS84: onshore the capacity-weighted centre of the farm's REPD sites, offshore the centre
    of its EMODnet outlines, whose bounding box is `west`, `south`, `east`, `north`
    (`position` names the source). From REPD: `offshore`, `country`, `turbines`,
    `turbine_mw`, `operational` (the first site's start date), `status`, `repd_refs`,
    `repd_name` and `repd_mw`. `match` is how the farm was linked to REPD and
    `capacity_ratio` is `repd_mw` over the capacity of the farm codes on those sites.
    """
    if not OUTPUT.exists():
        raise FileNotFoundError(f"{OUTPUT} not found: run python -m ukwind.data.sites")
    return pd.read_parquet(OUTPUT).set_index("unit")


def report(table: pd.DataFrame, farms: pd.DataFrame) -> None:
    by_match = table.groupby("match").agg(
        units=("farm", "size"),
        farms=("farm", "nunique"),
        gw=("capacity", lambda capacity: capacity.sum() / MW_PER_GW),
    )
    print(by_match.round(1).to_string())
    done = table[table.match != "none"]
    located_gw = done.capacity.sum() / MW_PER_GW
    total_gw = table.capacity.sum() / MW_PER_GW
    share = done.capacity.sum() / table.capacity.sum()
    print(
        f"Located: {len(done)} of {len(table)} units, {located_gw:.1f} of {total_gw:.1f} GW "
        f"({share:.1%}); {int(done.offshore.sum())} units offshore"
    )
    disagrees = (farms.capacity_ratio < 0.75) | (farms.capacity_ratio > 1.33)
    weak = farms[(farms.match != "none") & disagrees]
    if len(weak):
        columns = ["name", "capacity", "match", "repd_name", "repd_mw", "capacity_ratio"]
        print(f"\nCapacity disagrees by more than a third ({len(weak)} farm codes):")
        print(weak[columns].round(2).to_string())
    points = farms[farms.offshore.fillna(False) & farms.position.eq("repd")]
    if len(points):
        print(
            f"\nOffshore farm codes positioned from the REPD point ({len(points)}): "
            "list their EMODnet outlines under `offshore`"
        )
        print(points[["name", "capacity", "repd_name"]].round(1).to_string())
    lost = farms[farms.match == "none"]
    if len(lost):
        lost_gw = lost.capacity.sum() / MW_PER_GW
        print(f"\nNot located ({len(lost)} farm codes, {lost_gw:.2f} GW):")
        print(lost[["name", "capacity", "region"]].round(1).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.parse_args()
    table, farms = match()
    files.write_parquet(table.reset_index(), OUTPUT)
    report(table, farms)
    print(f"\n-> {OUTPUT}")


if __name__ == "__main__":
    main()
