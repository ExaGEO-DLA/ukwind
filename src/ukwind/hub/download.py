"""Download the inputs and 150 m references of the hub-height comparison, a month at a time.

Reads: the Copernicus Climate Data Store and Microsoft Planetary Computer
Writes: `data/raw/hub/<source>/` (`hub.raw_dir`)
Run: python -m ukwind.hub.download [--step ukv] [--month 2025-07]

Each step writes into `hub.raw_dir/<source>/` and is skipped when its output exists
(delete it to fetch again). Files are written to a `.tmp` name and renamed when complete.

- `era5-single`: ERA5 single levels (CDS): 10 m and 100 m wind, the stability inputs
  (boundary-layer height, sensible heat and moisture flux, friction velocity, Charnock,
  roughness), screen, dew-point and skin temperature, SST, surface pressure, cloud, solar
  radiation, land-sea mask and orography.
- `era5-pressure`: ERA5 u, v, z, t on `hub.era5_pressure_levels` (CDS).
- `era5-model`: ERA5 u, v, t, q on model levels `hub.era5_model_levels` plus ln surface
  pressure (CDS `reanalysis-era5-complete`, from MARS tape: expect hours in the queue).
- `cerra`: CERRA wind speed and temperature on its 11 height levels (CDS), regridded by the
  CDS to 0.05° and cropped to `hub.area`. Analyses every 3 h plus the 1 h and 2 h forecasts
  from each make an hourly series.
- `ukv`: Met Office UKV wind speed on height levels (Microsoft Planetary Computer), the T+0
  file of every hourly run. Each 37 MB file holds 33 heights over the UK; only
  `hub.ukv_heights` are kept, averaged onto the 0.25° box, one `.npy` per hour, so an
  interrupted run resumes.

    python -m ukwind.hub.download                         # every step, every hub.months
    python -m ukwind.hub.download --step ukv --month 2025-07
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ukwind import paths
from ukwind.hub import grid


LOGGER = logging.getLogger(__name__)
CONFIG = paths.config("hub")
RAW_DIR = paths.resolve(CONFIG["raw_dir"])
STEPS = ["era5-single", "era5-pressure", "era5-model", "cerra", "ukv"]

ERA5_SINGLE = [
    "10m_u_component_of_wind", "10m_v_component_of_wind",
    "100m_u_component_of_wind", "100m_v_component_of_wind",
    "boundary_layer_height",
    "instantaneous_surface_sensible_heat_flux", "instantaneous_moisture_flux",
    "friction_velocity", "charnock", "forecast_surface_roughness",
    "2m_temperature", "2m_dewpoint_temperature", "skin_temperature", "sea_surface_temperature",
    "surface_pressure", "total_cloud_cover", "surface_solar_radiation_downwards",
    "land_sea_mask", "geopotential",
]
ERA5_PRESSURE = ["u_component_of_wind", "v_component_of_wind", "geopotential", "temperature"]
CERRA_VARIABLES = ["wind_speed", "temperature"]
CERRA_LEADS = [1, 2]  # h; with the 3-hourly analyses, every hour of the day

UKV_TOKEN_URL = (
    "https://planetarycomputer.microsoft.com/api/sas/v1/token/"
    "met-office-uk-deterministic-height"
)
UKV_URL = (
    "https://ukmoeuwest.blob.core.windows.net/deterministic/uk/height/"
    "{run:%Y%m%dT%H%MZ}/{valid:%Y%m%dT%H%MZ}-PT{lead:04d}H00M-wind_speed_on_height_levels.nc"
)
UKV_TIMEOUT = 120
UKV_RETRIES = 4


def months() -> list[str]:
    """`hub.months` as YYYY-MM strings; the first is the default month."""
    return [str(month)[:7] for month in CONFIG["months"]]


def month_start(month: str | None = None) -> pd.Timestamp:
    return pd.Timestamp(str(month or months()[0])[:7] + "-01")


def month_tag(month: str | None = None) -> str:
    return f"{month_start(month):%Y%m}"


def hours(month: str | None = None) -> pd.DatetimeIndex:
    start = month_start(month)
    return pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="h", inclusive="left")


def output(step: str, month: str | None = None) -> Path:
    """The file (or, for `ukv`, the directory) a step writes."""
    tag = month_tag(month)
    return {
        "era5-single": RAW_DIR / "era5" / f"single_{tag}.grib",
        "era5-pressure": RAW_DIR / "era5" / f"pressure_{tag}.grib",
        "era5-model": RAW_DIR / "era5" / f"model_{tag}.grib",
        "cerra": RAW_DIR / "cerra" / f"height_{tag}.grib",
        "ukv": RAW_DIR / "ukv" / tag,
    }[step]


def _days(month: str | None) -> dict[str, list[str]]:
    start = month_start(month)
    days = pd.date_range(start, start + pd.offsets.MonthEnd(0), freq="D")
    return {"year": [f"{start:%Y}"], "month": [f"{start:%m}"], "day": [f"{d:%d}" for d in days]}


# --- CDS ------------------------------------------------------------------------------

def _retrieve(dataset: str, request: dict, target: Path) -> None:
    import cdsapi

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    LOGGER.info("CDS %s -> %s: %s", dataset, target.name, json.dumps(request))
    cdsapi.Client().retrieve(dataset, request).download(str(tmp))
    tmp.replace(target)


def era5_single(month: str | None = None) -> None:
    _retrieve("reanalysis-era5-single-levels", {
        "product_type": ["reanalysis"], "variable": ERA5_SINGLE, **_days(month),
        "time": [f"{h:02d}:00" for h in range(24)], "area": CONFIG["area"],
        "data_format": "grib", "download_format": "unarchived",
    }, output("era5-single", month))


def era5_pressure(month: str | None = None) -> None:
    _retrieve("reanalysis-era5-pressure-levels", {
        "product_type": ["reanalysis"], "variable": ERA5_PRESSURE,
        "pressure_level": [str(p) for p in CONFIG["era5_pressure_levels"]], **_days(month),
        "time": [f"{h:02d}:00" for h in range(24)], "area": CONFIG["area"],
        "data_format": "grib", "download_format": "unarchived",
    }, output("era5-pressure", month))


def era5_model(month: str | None = None) -> None:
    """Model-level u, v, t, q and ln surface pressure; one month per request (one tape chunk)."""
    start = month_start(month)
    first, last = CONFIG["era5_model_levels"]
    north, west, south, east = CONFIG["area"]
    common = {
        "class": "ea", "expver": "1", "stream": "oper", "type": "an", "levtype": "ml",
        "date": f"{start:%Y-%m-%d}/to/{start + pd.offsets.MonthEnd(0):%Y-%m-%d}",
        "time": "00/to/23/by/1", "grid": "0.25/0.25", "area": f"{north}/{west}/{south}/{east}",
    }
    target = output("era5-model", month)
    parts = [
        (target.with_name(target.stem + "_lnsp.grib"), {**common, "levelist": "1", "param": "152"}),
        (target, {**common, "levelist": f"{first}/to/{last}", "param": "130/131/132/133"}),
    ]
    for path, request in parts:
        if path.exists():
            print(f"exists: {path}", flush=True)
            continue
        _retrieve("reanalysis-era5-complete", request, path)


def cerra(month: str | None = None) -> None:
    target = output("cerra", month)
    common = {
        "variable": CERRA_VARIABLES,
        "height_level": [f"{height}_m" for height in CONFIG["cerra_heights"]],
        "data_type": ["reanalysis"],
        **_days(month),
        "time": [f"{hour:02d}:00" for hour in range(0, 24, 3)],
        "data_format": "grib",
        "area": CONFIG["area"],
        "grid": [0.05, 0.05],
    }
    parts = [
        (target.with_name(target.stem + "_an.grib"), {**common, "product_type": ["analysis"]}),
        (target.with_name(target.stem + "_fc.grib"),
         {**common, "product_type": ["forecast"], "leadtime_hour": [str(h) for h in CERRA_LEADS]}),
    ]
    for path, request in parts:
        if path.exists():
            print(f"exists: {path}", flush=True)
            continue
        _retrieve("reanalysis-cerra-height-levels", request, path)
    target.touch()  # marks the step done; the data are in the _an and _fc files


# --- UKV height levels ----------------------------------------------------------------

class _Token:
    """Planetary Computer SAS token for the UKV container, refreshed before it expires."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._token, self._expiry = "", datetime(2000, 1, 1, tzinfo=timezone.utc)

    def get(self) -> str:
        with self._lock:
            if datetime.now(timezone.utc) > self._expiry - timedelta(minutes=15):
                reply = requests.get(UKV_TOKEN_URL, timeout=60).json()
                self._token = reply["token"]
                self._expiry = datetime.fromisoformat(reply["msft:expiry"].replace("Z", "+00:00"))
            return self._token


class _UKV:
    def __init__(self, heights: list[float]) -> None:
        self.heights = heights
        self.token = _Token()
        self.parse_lock = threading.Lock()  # the netCDF-C library is not thread-safe
        self.matrix = None
        self.local = threading.local()

    def session(self) -> requests.Session:
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        return self.local.session

    def fetch(self, valid: pd.Timestamp) -> tuple[bytes, int] | None:
        """The file's bytes and its lead time: T+0 of the run at `valid`, else T+1 of the run
        before.
        """
        for lead in (0, 1):
            url = UKV_URL.format(run=valid - pd.Timedelta(lead, "h"), valid=valid, lead=lead)
            for attempt in range(UKV_RETRIES + 1):
                try:
                    reply = self.session().get(f"{url}?{self.token.get()}", timeout=UKV_TIMEOUT)
                    if reply.status_code == 404:
                        break
                    reply.raise_for_status()
                    return reply.content, lead
                except requests.RequestException as error:
                    if attempt == UKV_RETRIES:
                        raise
                    LOGGER.debug("retrying %s: %s", url, error)
                    time.sleep(2.0 ** attempt)
        return None

    def parse(self, content: bytes) -> np.ndarray:
        """(heights, lat, lon) box means of the wanted heights."""
        import netCDF4
        from pyproj import CRS, Transformer

        with self.parse_lock:
            with netCDF4.Dataset("ukv.nc", memory=content) as ds:
                all_heights = np.asarray(ds["height"][:], dtype=float)
                index = [int(np.flatnonzero(np.isclose(all_heights, h))[0]) for h in self.heights]
                speed = np.ma.filled(ds["wind_speed"][index], np.nan).astype(np.float32)
                if self.matrix is None:
                    x = np.asarray(ds["projection_x_coordinate"][:], dtype=float)
                    y = np.asarray(ds["projection_y_coordinate"][:], dtype=float)
                    crs = CRS.from_cf(ds["lambert_azimuthal_equal_area"].__dict__)
                    xx, yy = np.meshgrid(x, y)
                    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
                    lon, lat = to_wgs84.transform(xx, yy)
                    self.matrix = grid.averaging_matrix(lat, lon)
        return grid.average_onto_box(self.matrix, speed.reshape(len(self.heights), -1))


def ukv(month: str | None = None, workers: int | None = None) -> None:
    """Hourly UKV wind speed on `hub.ukv_heights`, box-averaged, one .npy per hour."""
    out_dir = output("ukv", month)
    out_dir.mkdir(parents=True, exist_ok=True)
    heights = [float(h) for h in CONFIG["ukv_heights"]]
    (out_dir / "heights.json").write_text(json.dumps(heights))
    todo = [t for t in hours(month) if not (out_dir / f"{t:%Y%m%dT%H}.npy").exists()]
    print(f"UKV: {len(todo)} of {len(hours(month))} hours to fetch", flush=True)
    reader, missing, leads = _UKV(heights), [], {}

    def one(valid: pd.Timestamp) -> None:
        got = reader.fetch(valid)
        if got is None:
            missing.append(valid)
            return
        content, lead = got
        box = reader.parse(content)
        path = out_dir / f"{valid:%Y%m%dT%H}.npy"
        tmp = path.with_name(path.name + ".tmp.npy")
        np.save(tmp, box)
        tmp.replace(path)
        leads[valid] = lead

    started = time.perf_counter()
    with ThreadPoolExecutor(workers or CONFIG["ukv_workers"]) as pool:
        futures = {pool.submit(one, t): t for t in todo}
        for n, future in enumerate(as_completed(futures), 1):
            future.result()
            if n % 24 == 0 or n == len(todo):
                rate = n / (time.perf_counter() - started)
                print(f"UKV: {n}/{len(todo)} hours ({rate * 3600:.0f}/h)", flush=True)
    if missing:
        examples = [f"{hour:%m-%d %H}" for hour in sorted(missing)][:10]
        print(f"UKV: {len(missing)} hours missing from the archive: {examples}")
    late = sorted(t for t, lead in leads.items() if lead)
    if late:
        print(f"UKV: {len(late)} hours from the previous run's T+1 (no T+0 file)")


# --------------------------------------------------------------------------------------

def run(steps: list[str], month: str | None = None) -> None:
    functions = {
        "era5-single": era5_single,
        "era5-pressure": era5_pressure,
        "era5-model": era5_model,
        "cerra": cerra,
        "ukv": ukv,
    }
    for step in steps:
        path = output(step, month)
        if path.exists() and step != "ukv":
            print(f"{step}: exists ({path})", flush=True)
            continue
        t0 = time.perf_counter()
        functions[step](month)
        print(f"{step}: {time.perf_counter() - t0:.0f} s -> {path}", flush=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("cdsapi").setLevel(logging.INFO)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--step", choices=STEPS, action="append", help="default: all, in order")
    parser.add_argument("--month", help="YYYY-MM (default: every month of hub.months)")
    args = parser.parse_args()
    for month in [args.month] if args.month else months():
        print(f"--- {month}", flush=True)
        run(args.step or STEPS, month)


if __name__ == "__main__":
    main()
