"""Read the thewindpower.net extract: UK wind farms, turbine power curves and BM unit links.

Reads: `data/raw/twp/` (`twp.raw_dir`)
Writes: nothing

The Wind Power (thewindpower.net) is a commercial database of wind farms and turbines. The
group licensed an extract (snapshot of 9 September 2024), a zip of three files unpacked as
they are into `twp.raw_dir`:

- `Windfarms_United-Kingdom_*.csv`: one row per farm record (a farm, or one phase of it)
  with position, turbine model, hub height, turbine count, capacity, dates and status
  (`farms()`)
- `Power_curves_*.csv`: one row per turbine model, output every 0.5 m/s
  (`turbine_models()` and `power_curves()`)
- `BMRA_TWP_equivalence*.xlsx`: the farm record of each Elexon wind BM unit (`bm_units()`)

Each function reads the newest file of its kind, so a later extract can sit beside this one.
The extract is licensed, not public: it stays in `data/raw/` and out of git. Fields and
caveats are in `docs/TWP_DATASET_METADATA.md`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ukwind import paths


CONFIG = paths.config("twp")
RAW_DIR = paths.resolve(CONFIG["raw_dir"])
FARMS_FILES = "Windfarms_United-Kingdom_*.csv"
CURVES_FILES = "Power_curves_*.csv"
UNITS_FILES = "BMRA_TWP_equivalence*.xlsx"
NO_DATA = ["#ND", ""]
UK_NATIONS = ("England", "Scotland", "Wales", "Northern Ireland")
FARM_COLUMNS = {
    "ID (#ND = no data)": "twp_id",
    "Name": "name",
    "2nd name": "phase",
    "Area": "area",
    "City": "city",
    "Latitude (WGS84)": "lat",
    "Longitude (WGS84)": "lon",
    "Altitude/Depth (m)": "altitude_m",
    "Location accuracy (Yes = accurate location)": "location_accurate",
    "Offshore - Shore distance (km)": "offshore_text",
    "Manufacturer": "manufacturer",
    "Turbine": "model",
    "Hub height (m)": "hub_height_m",
    "Number of turbines": "turbines",
    "Total power (kW)": "total_kw",
    "Developer": "developer",
    "Operator": "operator",
    "Owner": "owner",
    "Commissioning date (Format: yyyy or yyyymm)": "commissioned_text",
    "Status": "status",
    "Decommissioning date (Format: yyyy or yyyymm)": "decommissioned_text",
    "Update": "updated",
}
FARM_NUMBERS = ["lat", "lon", "altitude_m", "hub_height_m", "turbines", "total_kw"]
MODEL_COLUMNS = {
    "Turbine ID": "turbine_id",
    "Manufacturer name": "manufacturer",
    "Turbine name": "model",
    "Conditions (#ND = unknown)": "conditions",
}
SPEED_PREFIX = "kW at "
SPEED_SUFFIX = " m/s"
UNIT_COLUMNS = ["unit", "twp_id", "alternative_id", "second_alternative_id"]


def latest_file(pattern: str) -> Path:
    """The newest file in `twp.raw_dir` matching `pattern` (by modification time)."""
    files = sorted(RAW_DIR.glob(pattern), key=lambda path: path.stat().st_mtime)
    if not files:
        raise FileNotFoundError(
            f"No {pattern} in {RAW_DIR}: unzip the licensed extract there, or run "
            "`python -m ukwind.data.backup restore raw/twp`"
        )
    return files[-1]


def _year(text: pd.Series) -> pd.Series:
    """The year of a `yyyy` or `yyyy/mm` date."""
    return pd.to_numeric(text.str[:4], errors="coerce").astype("Int64")


def farms(overseas: bool = False) -> pd.DataFrame:
    """The farm records, indexed by `twp_id`; the six in overseas territories only if `overseas`.

    One row per farm record: a farm, or one phase or extension of it (`phase`).

    - `country` is the nation in brackets after `area`, or `Offshore` for offshore farms.
    - `lat`, `lon` are WGS84; `location_accurate` is False where thewindpower.net places the
      farm only roughly. `altitude_m` is mostly missing.
    - `offshore` and `shore_km`, the distance to shore where given.
    - `manufacturer`, `model` name the turbine, as in `turbine_models()`; `hub_height_m` [m].
    - `turbines`, `total_kw` (the farm's capacity) and `turbine_kw`, their ratio.
    - `commissioned`, `decommissioned`: years. `status`: `Production`, `Construction`,
      `Approved`, `Planned` or `Dismantled`. `updated`: when the record last changed.
    """
    frame = pd.read_csv(
        latest_file(FARMS_FILES),
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        na_values=NO_DATA,
    )
    frame = frame[list(FARM_COLUMNS)].rename(columns=FARM_COLUMNS)
    for column in FARM_NUMBERS:
        frame[column] = pd.to_numeric(frame[column])
    nation = frame.area.str.extract(r"\(([^)]+)\)$")[0]
    offshore = frame.offshore_text.str.startswith("Yes")
    country = nation.where(~offshore, "Offshore").fillna(frame.area)
    shore_km = pd.to_numeric(frame.offshore_text.str.extract(r"\((\d+(?:\.\d+)?) km\)")[0])
    turbine_kw = frame.total_kw / frame.turbines
    frame = frame.assign(
        twp_id=frame.twp_id.astype(int),
        country=country,
        offshore=offshore,
        shore_km=shore_km,
        location_accurate=frame.location_accurate.eq("Yes"),
        turbines=frame.turbines.astype("Int64"),
        turbine_kw=turbine_kw,
        commissioned=_year(frame.commissioned_text),
        decommissioned=_year(frame.decommissioned_text),
        updated=pd.to_datetime(frame.updated, dayfirst=True),
    )
    frame = frame.drop(columns=["offshore_text", "commissioned_text", "decommissioned_text"])
    if not overseas:
        frame = frame[frame.country.isin(UK_NATIONS + ("Offshore",))]
    return frame.set_index("twp_id").sort_index()


def _curve_table() -> pd.DataFrame:
    # This file is Latin-1, unlike the farms (UTF-8). One model (Sany SE9320III-S3) has two
    # curves under the same id: the first is kept.
    frame = pd.read_csv(
        latest_file(CURVES_FILES), encoding="latin-1", keep_default_na=False, na_values=NO_DATA,
    )
    frame = frame.drop_duplicates("Turbine ID")
    return frame.set_index("Turbine ID").rename_axis("turbine_id")


def turbine_models() -> pd.DataFrame:
    """Turbine models with a power curve, indexed by `turbine_id`: `manufacturer`, `model`,
    `conditions` (the air density or method of the curve, mostly missing) and `rated_kw`, the
    curve's highest output.
    """
    frame = _curve_table()
    names = {column: name for column, name in MODEL_COLUMNS.items() if column != "Turbine ID"}
    rated_kw = _curves_of(frame).max(axis=1)
    return frame[list(names)].rename(columns=names).assign(rated_kw=rated_kw)


def _curves_of(frame: pd.DataFrame) -> pd.DataFrame:
    speed_columns = [column for column in frame.columns if column.startswith(SPEED_PREFIX)]
    speeds = [
        float(column.removeprefix(SPEED_PREFIX).removesuffix(SPEED_SUFFIX))
        for column in speed_columns
    ]
    curves = frame[speed_columns].astype(float)
    curves.columns = pd.Index(speeds, name="speed_m_s")
    return curves


def power_curves() -> pd.DataFrame:
    """Output [kW] of each turbine model (rows, `turbine_id`) at each wind speed (columns,
    0 to 35 m/s every 0.5 m/s).
    """
    return _curves_of(_curve_table())


def _farm_id(text: pd.Series) -> pd.Series:
    """Farm ids are written as quoted text (`'24364'`)."""
    return pd.to_numeric(text.str.strip("'")).astype("Int64")


def _joined(ids: pd.Series) -> str | None:
    """The ids of a row joined by commas, or None if it has none."""
    present = [str(value) for value in ids.dropna()]
    return ",".join(present) if present else None


def bm_units() -> pd.DataFrame:
    """The farm record of each Elexon wind BM unit, indexed by `unit` (Elexon's id, e.g.
    `T_WDNSO-1`): `twp_id`, and `alternative_ids`, the further records of the same unit
    (phases, extensions) joined by commas. Three units have no record.
    """
    frame = pd.read_excel(latest_file(UNITS_FILES), dtype=str)
    frame.columns = UNIT_COLUMNS
    alternatives = frame[["alternative_id", "second_alternative_id"]].apply(_farm_id)
    alternative_ids = alternatives.apply(_joined, axis=1)
    table = pd.DataFrame({
        "unit": frame.unit.str.strip(),
        "twp_id": _farm_id(frame.twp_id),
        "alternative_ids": alternative_ids.astype("string"),
    })
    return table.set_index("unit").sort_index()
