"""EMODnet Human Activities: outlines of the UK's offshore wind farms.

Reads: the EMODnet Human Activities WFS
Writes: `data/raw/emodnet/windfarms_uk.geojson` (`emodnet.path`)
Run: python -m ukwind.data.emodnet

EMODnet (the European Marine Observation and Data Network) publishes every European
offshore wind farm as a polygon, through a public WFS (`emodnet.wfs`, no key). REPD gives an
offshore farm one point, and for several farms that point is tens of km from the turbines
(Westermost Rough 83 km, Dogger Bank over 100 km), so `ukwind.data.sites` takes offshore
positions from these outlines instead. The file is GeoJSON, with UK farms at every stage.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from ukwind import files, paths
from ukwind.data import http


CONFIG = paths.config("emodnet")
PATH = paths.resolve(CONFIG["path"])
PROPERTIES = ("name", "power_mw", "n_turbines", "status", "year")


def download() -> None:
    """Fetch the UK polygons of `emodnet.layer` as GeoJSON (WGS84) and write them to `emodnet.path`.
    """
    params = {
        "service": "WFS",
        "version": "1.1.0",
        "request": "GetFeature",
        "typeName": CONFIG["layer"],
        "outputFormat": "application/json",
        "CQL_FILTER": "country='United Kingdom'",
    }
    content = http.get(CONFIG["wfs"], params, timeout=(10, 120)).content
    features = json.loads(content)["features"]   # fails here if the service returned an error page
    files.write_bytes(content, PATH)
    print(f"EMODnet: {len(features)} UK wind farm outlines -> {PATH}")


def farms() -> pd.DataFrame:
    """One row per outline: `name`, `power_mw`, `n_turbines`, `status`, `year` and `geometry`.

    Names are not unique, and a farm can be several outlines (Hornsea 1 is West, Centre and
    East). `status` is `Production`, `Construction`, `Approved`, `Planned` or `Dismantled`.
    The layer also holds export-cable corridors (`... OFTO`) and met masts.
    """
    if not PATH.exists():
        raise FileNotFoundError(f"{PATH} not found: run python -m ukwind.data.emodnet")
    features = json.loads(PATH.read_text(encoding="utf-8"))["features"]
    rows = []
    for feature in features:
        if not feature["geometry"]:
            continue
        row = {name: feature["properties"].get(name) for name in PROPERTIES}
        row["geometry"] = shape(feature["geometry"])
        rows.append(row)
    return pd.DataFrame(rows)


def outline(names: list[str], table: pd.DataFrame | None = None) -> BaseGeometry:
    """The union of the outlines called `names`. Raises if a name is not in the layer."""
    table = farms() if table is None else table
    missing = sorted(set(names) - set(table.name))
    if missing:
        raise KeyError(f"Not in the EMODnet layer: {missing}")
    geometry = table.geometry[table.name.isin(names)].tolist()
    union = geometry[0]
    for other in geometry[1:]:
        union = union.union(other)
    return union


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.parse_args()
    download()


if __name__ == "__main__":
    main()
