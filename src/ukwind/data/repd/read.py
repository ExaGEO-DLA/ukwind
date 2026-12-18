"""Read the Renewable Energy Planning Database extract as a tidy frame of sites."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from ukwind import paths


CONFIG = paths.config("repd")
RAW_DIR = paths.resolve(CONFIG["raw_dir"])
WIND = ("Wind Onshore", "Wind Offshore")
COLUMNS = {
    "Ref ID": "ref",
    "Site Name": "name",
    "Operator (or Applicant)": "operator",
    "Technology Type": "technology",
    "Development Status (short)": "status",
    "Installed Capacity (MWelec)": "mw",
    "Turbine Capacity (MW)": "turbine_mw",
    "No. of Turbines": "turbines",
    "Height of Turbines (m)": "tip_height_m",
    "Country": "country",
    "Region": "region",
    "X-coordinate": "x",
    "Y-coordinate": "y",
    "Operational": "operational",
}
BRITISH_NATIONAL_GRID = 27700
WGS84 = 4326
NUMBERS = ["mw", "turbine_mw", "turbines", "tip_height_m", "x", "y"]


def latest_file() -> Path:
    """The newest extract in `repd.raw_dir` (files are named by quarter, e.g.
    `REPD_Publication_Q2_2026.csv`).
    """
    files = sorted(RAW_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No REPD extract in {RAW_DIR}: run ukwind.data.repd.download")
    return files[-1]


def sites(technologies: tuple[str, ...] | None = WIND, path: Path | None = None) -> pd.DataFrame:
    """REPD projects of the given technologies (default: wind; None: all), indexed by `ref`.

    One row per planning record, at any stage: filter on `status` (`Operational`, `Under
    Construction`, ...). An extension or a later phase of a farm is a record of its own.

    - `mw` is installed capacity, `turbines` and `turbine_mw` the number and size of turbines.
    - `tip_height_m` is the height to the blade tip, not the hub, and is mostly missing.
    - `x`, `y` are British National Grid metres; `lat`, `lon` are WGS84. Northern Ireland's
      `x`, `y` are on the Irish Grid, so its `lat`, `lon` are left missing.
    - `operational` is the date the site started generating.
    """
    frame = pd.read_csv(path or latest_file(), encoding="cp1252", low_memory=False)
    frame.columns = [c.strip() for c in frame.columns]
    frame = frame[list(COLUMNS)].rename(columns=COLUMNS)
    if technologies is not None:
        frame = frame[frame.technology.isin(technologies)]
    for column in NUMBERS:
        frame[column] = pd.to_numeric(
            frame[column].astype("string").str.replace(",", "").str.strip(), errors="coerce",
        )
    # Names carry non-breaking spaces and stray mojibake
    for column in ["name", "operator"]:
        text = frame[column].astype("string")
        frame[column] = text.str.replace("\xa0", " ").str.replace("�", "").str.strip()
    frame["operational"] = pd.to_datetime(frame.operational, dayfirst=True, errors="coerce")
    british = frame.country.ne("Northern Ireland").to_numpy()
    x = frame.x.astype("float64").to_numpy(na_value=np.nan)
    y = frame.y.astype("float64").to_numpy(na_value=np.nan)
    to_wgs84 = Transformer.from_crs(BRITISH_NATIONAL_GRID, WGS84, always_xy=True)
    lon, lat = to_wgs84.transform(np.where(british, x, np.nan), np.where(british, y, np.nan))
    # pyproj turns NaN into inf
    lat = np.where(np.isfinite(lat), lat, np.nan)
    lon = np.where(np.isfinite(lon), lon, np.nan)
    offshore = frame.technology.eq("Wind Offshore")
    return frame.assign(lat=lat, lon=lon, offshore=offshore).set_index("ref").sort_index()
