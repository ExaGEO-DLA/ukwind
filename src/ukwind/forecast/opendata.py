"""Download IFS ENS and operational AIFS ENS members from ECMWF open data, over the UK.

Reads: ECMWF open data
Writes: `data/processed/forecasts/<system>/<YYYYMMDDTHH>.zarr` (`forecast.store_dir`)
Run: python -m ukwind.forecast.opendata [--system ifs-ens] [--date 2025-11-01T00]

For each start date, members 1..N of `forecast.params` and the system's `forecast.hub_params`
at every lead time are fetched (one HTTP request per lead time and level type, several in
parallel), cropped to the UK box and written to `store_dir/<system>/<YYYYMMDDTHH>.zarr`.
Stores grow by variable: a param the store already has is not downloaded again, so adding
one to the config and re-running downloads only that param, and an interrupted run resumes.
AIFS ENS v2 run locally (`ukwind.forecast.aifs_ens`) writes the same layout.

A param named `<name>_<hPa>` (e.g. `u_925`) is on a pressure level. `z_<hPa>` is the
geopotential [m2/s2], as in the AIFS ENS v2 stores; IFS ENS open data has the geopotential
height `gh` instead, which is converted.

    python -m ukwind.forecast.opendata                    # every system and date in config.yaml
    python -m ukwind.forecast.opendata --system ifs-ens --date 2025-11-01T00
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import files, paths
from ukwind.forecast import grid


CONFIG = paths.config("forecast")
STORE_DIR = paths.resolve(CONFIG["store_dir"])
# system name -> `model` of ecmwf.opendata.Client
SYSTEMS = {"ifs-ens": "ifs", "aifs-ens": "aifs-ens"}
# Open data models with geopotential height `gh` on pressure levels instead of geopotential `z`
GEOPOTENTIAL_HEIGHT_MODELS = {"ifs"}
GRAVITY = 9.80665  # m/s2, ECMWF's value
WORKERS = 8
SOCKET_TIMEOUT = 120  # s without data before a download is abandoned


def start_dates() -> list[datetime]:
    dates = CONFIG["dates"]
    first = datetime.fromisoformat(str(dates["start"])).replace(hour=dates["hour"])
    last = datetime.fromisoformat(str(dates["end"])).replace(hour=dates["hour"])
    return list(pd.date_range(first, last, freq=f"{dates['every_days']}D").to_pydatetime())


def lead_hours() -> list[int]:
    first, last, step = CONFIG["lead_hours"]
    return list(range(first, last + 1, step))


def members() -> list[int]:
    return list(range(1, CONFIG["members"] + 1))


def quiet_downloads() -> None:
    """Prepare for batch downloads: no progress bars, and no connection that waits forever.

    ecmwf-opendata shows one progress bar per request, which would flood a batch log. It
    also sets no read timeout, so a connection that dies (e.g. while the machine sleeps)
    would hang the batch. multiurl passes its own timeout (None) to requests, which overrides
    the socket default, so the timeout goes to multiurl too; a dead connection is then retried
    a few times, after which that date fails and the next pass redoes it.
    """
    import socket

    import ecmwf.opendata.client
    import multiurl
    from multiurl.base import NoBar

    ecmwf.opendata.client.download = partial(
        multiurl.download,
        progress_bar=NoBar,
        timeout=SOCKET_TIMEOUT,
        maximum_retries=5,
        retry_after=30,
    )
    socket.setdefaulttimeout(SOCKET_TIMEOUT)


def store_path(system: str, date: datetime) -> Path:
    return STORE_DIR / system / f"{date:%Y%m%dT%H}.zarr"


def to_dataset(
    fields: dict[str, np.ndarray],
    numbers: list[int],
    date: datetime,
    leads: list[int],
    /,
    **attrs,
) -> xr.Dataset:
    """(member, lead, lat, lon) arrays per param -> the stored layout; `attrs` may include one named
    fields.
    """
    times = [date + timedelta(hours=h) for h in leads]
    ds = xr.Dataset(
        {name: (("member", "time", "lat", "lon"), values) for name, values in fields.items()},
        coords={
            "member": numbers,
            "time": pd.to_datetime(times),
            "lead_h": ("time", np.asarray(leads)),
            "lat": grid.latitudes(),
            "lon": grid.longitudes(),
        },
    )
    ds.attrs.update(init_time=f"{date:%Y-%m-%dT%H:%M}", **attrs)
    return ds


def write(ds: xr.Dataset, path: Path) -> Path:
    """Write a store (`files.write_zarr`), replacing any existing one.

    Each variable is one chunk: the stores are read whole, and ~120 files per AIFS store
    copy and back up much faster than ~1000.
    """
    ds = ds.load()
    encoding = {name: {"chunks": ds[name].shape} for name in ds.data_vars if ds[name].ndim}
    files.write_zarr(ds, path, consolidated=False, zarr_format=3, encoding=encoding)
    return path


def stored(path: Path) -> tuple[set[str], dict]:
    """Variables and attributes of the store at `path`; empty if there is none."""
    if not path.exists():
        return set(), {}
    with xr.open_zarr(path, consolidated=False) as ds:
        return set(ds.data_vars), dict(ds.attrs)


def complete(path: Path, params: list[str] | None) -> bool:
    """Whether the store at `path` has every param; None means every model output field.

    Stores written with every output field of a model carry the attribute fields="all".
    """
    names, attrs = stored(path)
    if params is None:
        return attrs.get("fields") == "all"
    return bool(names) and set(params) <= names


def _label(request: dict) -> str:
    """A readable start for a cached file's name; the hash after it tells requests apart."""
    number = request.get("number")
    member = f"_m{number[0]:02d}" if isinstance(number, list) and len(number) == 1 else ""
    start = f"{request['date']}T{int(request['time']):02d}"
    step = request.get("step", 0)
    stream = request.get("stream", "oper")
    return f"{start}_step{step}_{stream}{member}"


@contextmanager
def grib(request: dict, model: str = "ifs", cache: Path | None = None) -> Iterator[Path]:
    """One ecmwf.opendata request as a GRIB file.

    With `cache`, the file is kept there under a name made from the request and reused on the
    next call, so a re-run never downloads it again; without, it is deleted after use.
    """
    from ecmwf.opendata import Client

    def download(target: Path) -> None:
        Client(source=CONFIG["source"], model=model).retrieve(target=str(target), **request)

    if cache is None:
        with tempfile.TemporaryDirectory(prefix="ukwind-opendata-") as tmp:
            target = Path(tmp) / "fields.grib2"
            download(target)
            yield target
        return
    key = json.dumps(
        {"model": model, "source": CONFIG["source"], **request}, sort_keys=True, default=str,
    )
    path = cache / f"{_label(request)}-{hashlib.sha1(key.encode()).hexdigest()[:12]}.grib2"
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        # Unique per thread: two threads may fetch the same request at once
        tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
        try:
            download(tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    yield path


def system_params(system: str) -> list[str]:
    """`forecast.params` and the system's `forecast.hub_params`, in order, without repeats."""
    hub_params = CONFIG.get("hub_params", {}).get(system, [])
    return list(dict.fromkeys([*CONFIG["params"], *hub_params]))


def _pressure_level(param: str) -> tuple[str, int] | None:
    """(name, hPa) of a pressure-level param such as `u_925`; None for a surface param."""
    name, _, level = param.rpartition("_")
    if name and level.isdigit():
        return name, int(level)
    return None


def _fetch_lead(model: str, date: datetime, lead: int, numbers: list[int], params: list[str],
                cache: Path | None = None) -> dict:
    """{(param, member): UK field} of one lead time: one request for the surface params and
    one for the pressure-level params.
    """
    import earthkit.data as ekd

    base = dict(date=date.strftime("%Y-%m-%d"), time=date.hour, stream="enfo", type="pf",
                number=numbers, step=lead)
    surface = [p for p in params if _pressure_level(p) is None]
    on_levels = [_pressure_level(p) for p in params if _pressure_level(p) is not None]
    use_gh = model in GEOPOTENTIAL_HEIGHT_MODELS
    requests = []
    if surface:
        requests.append(dict(base, param=surface))
    if on_levels:
        names = sorted({"gh" if name == "z" and use_gh else name for name, _ in on_levels})
        levels = sorted({level for _, level in on_levels})
        requests.append(dict(base, levtype="pl", levelist=levels, param=names))
    out = {}
    for request in requests:
        with grib(request, model, cache) as path:
            for f in ekd.from_source("file", str(path)):
                short_name = f.metadata("shortName")
                values = grid.crop_open_data(f.to_numpy())
                if short_name == "gh":
                    short_name = "z"
                    values = values * GRAVITY
                if request.get("levtype") == "pl":
                    short_name = f"{short_name}_{int(f.metadata('level'))}"
                out[(short_name, int(f.metadata("number")))] = values
    return out


def _same_layout(ds: xr.Dataset, numbers: list[int], leads: list[int]) -> bool:
    same_members = list(ds["member"].values) == numbers
    same_leads = list(ds["lead_h"].values) == leads
    same_box = (
        np.array_equal(ds["lat"].values, grid.latitudes())
        and np.array_equal(ds["lon"].values, grid.longitudes())
    )
    return same_members and same_leads and same_box


def fetch(system: str, date: datetime, overwrite: bool = False, params: list[str] | None = None,
          path: Path | None = None, cache: Path | None = None) -> list[str]:
    """Add the members of `params` (default: `system_params`) that the store lacks.

    Returns the params added.

    The store is `path` (default: `store_path`). Params it already has are kept and not
    downloaded again, unless `overwrite`, or the members, lead times or box in config.yaml
    have changed since it was written. `cache` keeps the downloaded GRIB files (`grib`).
    """
    path = path or store_path(system, date)
    model = SYSTEMS[system]
    numbers = members()
    leads = lead_hours()
    params = list(params or system_params(system))
    existing = None
    if path.exists() and not overwrite:
        with xr.open_zarr(path, consolidated=False) as ds:
            if _same_layout(ds, numbers, leads):
                existing = ds.load()
            else:
                print(
                    f"{path}: members, lead times or box differ from config.yaml; "
                    "fetching every param again",
                    flush=True,
                )
    todo = [p for p in params if existing is None or p not in existing.data_vars]
    if not todo:
        return []
    with ThreadPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(lambda h: _fetch_lead(model, date, h, numbers, todo, cache), leads))
    missing = [
        (p, n, h)
        for h, part in zip(leads, parts)
        for p in todo
        for n in numbers
        if (p, n) not in part
    ]
    if missing:
        raise RuntimeError(
            f"{system} {date:%Y-%m-%d %H}Z: {len(missing)} fields missing, e.g. {missing[:3]}"
        )
    fields = {
        p: np.stack([np.stack([part[(p, n)] for part in parts]) for n in numbers])
        for p in todo
    }
    ds = to_dataset(
        fields,
        numbers,
        date,
        leads,
        system=system,
        source=f"ECMWF open data ({CONFIG['source']}), {model}",
    )
    if existing is not None:
        # The coordinates are equal (_same_layout) and the variables disjoint
        ds = xr.merge([existing, ds], compat="override", join="exact", combine_attrs="override")
    write(ds, path)
    return todo


def main() -> None:
    quiet_downloads()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--system", choices=list(SYSTEMS), action="append", help="default: all")
    parser.add_argument(
        "--date", type=datetime.fromisoformat, action="append", help="default: config.yaml dates",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    dates = args.date or start_dates()
    for system in args.system or list(SYSTEMS):
        for i, date in enumerate(dates, 1):
            t0 = time.perf_counter()
            try:
                added = fetch(system, date, args.overwrite)
            except Exception as error:  # e.g. a run missing from the mirror; carry on with the rest
                failure = f"{type(error).__name__}: {error}"
                print(f"[{i}/{len(dates)}] {system} {date:%Y-%m-%d %H}Z: FAILED {failure}")
                continue
            state = "exists"
            if added:
                state = f"added {', '.join(added)}: {time.perf_counter() - t0:.0f} s"
            print(f"[{i}/{len(dates)}] {system} {date:%Y-%m-%d %H}Z: {state}", flush=True)


if __name__ == "__main__":
    main()
