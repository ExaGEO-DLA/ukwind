"""Run AIFS ENS v2 locally for many start dates, writing the same stores as `opendata`.

Reads: ECMWF open data, the checkpoint in `data/raw/aifs/`, and ERA5 from the CDS for the
    filled inputs (cached in `forecast.aifs_fill_dir`)
Writes: `data/processed/forecasts/aifs-ens-v2/<YYYYMMDDTHH>.zarr` (`forecast.store_dir`)
Run: python -m ukwind.forecast.aifs_ens [--date 2026-10-12T00] [--fill always]

Member n starts from IFS ENS perturbed member n in ECMWF open data, as in the notebook
`notebooks/forecast/aifs_ens_uk_wind.ipynb`. Every output field (~120: surface, wave,
cloud, radiation and 13 pressure levels) is kept over the UK box, so a new variable is a
read rather than a re-run, in `store_dir/aifs-ens-v2/<YYYYMMDDTHH>.zarr` (~330 MB per start
date). Such stores carry the attribute fields="all"; a store without it (e.g. an older
10u/10v one) is run again, so the plain command upgrades the old stores one date at a time.
Needs the `aifs` extra and a GPU.

Open data before ~May 2026 lacks some inputs, so for the 2025 dates that MIDAS covers
they are filled in, and listed in the store's `filled_inputs` attribute:

- 10 hPa gh, t, u, v, w, the wave drag coefficient `cdww` and snow depth `sd`: ERA5,
  from the Copernicus Climate Data Store (needs a CDS key in ~/.cdsapirc), on the 0.25° grid.
- `wmb`, the wave model bathymetry: a static field, taken from a run that has it.
- The significant wave heights in period bands (h1012 ... h2530), which ERA5 does not
  have: estimated from the member's own `swh` and `mwp`, assuming a Pierson-Moskowitz
  spectrum, whose energy below frequency f is exp(-5/4 (fp / f)^4) of the total.

`--fill always` fills them even when open data has them, as `aifs-ens-v2-filled`, to
measure what the filling changes on a date that has every input.

    python -m ukwind.forecast.aifs_ens                    # every date in config.yaml
    python -m ukwind.forecast.aifs_ens --date 2026-10-12T00 --fill always
"""

from __future__ import annotations

import argparse
import os
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

from ukwind import paths
from ukwind.forecast import grid, opendata


CONFIG = paths.config("forecast")
CHECKPOINT = paths.resolve(CONFIG["aifs_checkpoint"])
LSM_PATH = paths.resolve(CONFIG["aifs_lsm"])
FILL_DIR = paths.resolve(CONFIG["aifs_fill_dir"])

PARAM_SFC = ["10u", "10v", "2d", "2t", "msl", "skt", "sp", "tcw", "sd"]
PARAM_SFC_FC = ["lsm", "z", "slor", "sdor"]
PARAM_SOIL = ["vsw", "sot"]
PARAM_WAVE = [
    "wmb", "h1012", "h1214", "h1417", "h1721", "h2125", "h2530", "mwd", "cdww", "mwp", "swh",
]
PARAM_PL = ["gh", "t", "u", "v", "w", "q"]
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50, 10]
SOIL_LEVELS = [1, 2]
SOIL_NAMES = {"sot_1": "stl1", "sot_2": "stl2", "vsw_1": "swvl1", "vsw_2": "swvl2"}

# Inputs that may be missing from open data, and how each is filled
# Wave period band of each significant wave height, in seconds
WAVE_BANDS = {
    "h1012": (10, 12),
    "h1214": (12, 14),
    "h1417": (14, 17),
    "h1721": (17, 21),
    "h2125": (21, 25),
    "h2530": (25, 30),
}
ERA5_10HPA = {
    "gh": "geopotential",
    "t": "temperature",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "w": "vertical_velocity",
}
ERA5_SINGLE = {"cdww": "coefficient_of_drag_with_waves", "sd": "snow_depth"}
# GRIB shortName of each ERA5 field -> its name here (geopotential comes as z)
ERA5_NAMES = {
    "z": "gh_10",
    **{param: f"{param}_10" for param in ERA5_10HPA if param != "gh"},
    **{param: param for param in ERA5_SINGLE},
}
FILLABLE = {*WAVE_BANDS, *ERA5_SINGLE, "wmb", *(f"{param}_10" for param in ERA5_10HPA)}
# A run whose open data has every input, for the static `wmb`
STATIC_REFERENCE = datetime(2026, 10, 12, 0)

GRAVITY = 9.80665
LATLON_SHAPE = (721, 1440)  # the global 0.25° grid
ANALYSIS_STEP = timedelta(hours=6)  # the model starts from two states, 6 h apart
# For a Pierson-Moskowitz spectrum, T(m-1,0) = 0.857 Tp; ECMWF's mwp is T(m-1,0)
PM_TM10_OVER_TP = 0.8572
SYSTEM = "aifs-ens-v2"
PREFETCH = 2  # members whose inputs download while the GPU runs
# Prefetch threads of one start date share its fill files: one writes them, the others wait
_FILL_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _ll_to_n320():
    matrix, _ = grid.find_matrix({"grid": (0.25, 0.25)}, {"grid": "N320"})
    return matrix


def regrid_ll(values: np.ndarray) -> np.ndarray:
    """(n, 721, 1440) fields on the 0.25° grid with lon 0..360 -> (n, N320 points)."""
    return (_ll_to_n320() @ values.reshape(len(values), -1).T).T


def _retrieve(date: datetime, cache: Path | None = None, **request) -> dict[str, np.ndarray]:
    """One open data request at step 0 -> {name: N320 values}; names gain _<level> with levelist.

    `cache` keeps the downloaded GRIB file for the next run (`opendata.grib`).
    """
    import earthkit.data as ekd

    request = dict(date=date.strftime("%Y-%m-%d"), time=date.hour, step=0, **request)
    with opendata.grib(request, "ifs", cache) as path:
        fields = ekd.from_source("file", str(path))
        names = [field.metadata("shortName") for field in fields]
        if "levelist" in request:
            levels = [field.metadata("levelist") for field in fields]
            names = [f"{name}_{level}" for name, level in zip(names, levels)]
        values = fields.to_numpy()
    assert values.shape[1:] == LATLON_SHAPE
    # Open data is between -180 and 180, the model grid between 0 and 360
    values = np.roll(values, -values.shape[2] // 2, axis=2)
    return dict(zip(names, regrid_ll(values)))


def get_open_data(date: datetime, cache: Path | None = None, **request) -> dict[str, np.ndarray]:
    """Fields at `date` - 6 h and `date`, stacked as (2, N320 points) per name."""
    times = _two_states(date)
    with ThreadPoolExecutor(len(times)) as pool:
        earlier, current = pool.map(lambda time_: _retrieve(time_, cache, **request), times)
    return {
        name: np.stack([earlier[name], current[name]])
        for name in current
        if name in earlier
    }


def _two_states(date: datetime) -> list[datetime]:
    return [date - ANALYSIS_STEP, date]


def _cds(dataset: str, times: list[datetime], **request) -> dict[tuple[str, datetime], np.ndarray]:
    """ERA5 fields at `times` on the 0.25° grid -> {(shortName, time): values}.

    The grid runs from lat 90 to -90 and lon 0 to 360.
    """
    import cdsapi
    import earthkit.data as ekd

    request = dict(
        product_type=["reanalysis"],
        date=sorted({f"{time_:%Y-%m-%d}" for time_ in times}),
        time=sorted({f"{time_:%H}:00" for time_ in times}),
        grid=[0.25, 0.25],
        data_format="grib",
        download_format="unarchived",
        **request,
    )
    with tempfile.TemporaryDirectory(prefix="ukwind-era5-") as tmp:
        target = Path(tmp) / "fields.grib"
        cdsapi.Client(quiet=True, progress=False).retrieve(dataset, request, str(target))
        out = {}
        # The request is every date x every time, so keep only the wanted times
        for field in ekd.from_source("file", str(target)):
            stamp = f"{field.metadata('dataDate')}{field.metadata('dataTime'):04d}"
            when = datetime.strptime(stamp, "%Y%m%d%H%M")
            if when in times:
                out[field.metadata("shortName"), when] = field.to_numpy()
    assert all(values.shape == LATLON_SHAPE for values in out.values())
    return out


def era5_fields(date: datetime) -> dict[str, np.ndarray]:
    """ERA5 10 hPa fields, cdww and sd at `date` - 6 h and `date`, cached in FILL_DIR."""
    path = FILL_DIR / f"era5_{date:%Y%m%dT%H}.npz"
    with _FILL_LOCK:
        if not path.is_file():
            _write_era5_fields(date, path)
    with np.load(path) as data:
        return {name: regrid_ll(data[name]) for name in data.files}


def _write_era5_fields(date: datetime, path: Path) -> None:
    times = _two_states(date)
    pressure_request = dict(variable=list(ERA5_10HPA.values()), pressure_level=["10"])
    single_request = dict(variable=list(ERA5_SINGLE.values()))
    with ThreadPoolExecutor(2) as pool:
        pressure = pool.submit(_cds, "reanalysis-era5-pressure-levels", times, **pressure_request)
        single = pool.submit(_cds, "reanalysis-era5-single-levels", times, **single_request)
        by_key = {**pressure.result(), **single.result()}
    fields = {}
    for short_name, name in ERA5_NAMES.items():
        states = [by_key[short_name, time_] for time_ in times]
        fields[name] = np.stack(states).astype(np.float32)
    # ERA5 has geopotential; gh_* is converted back later
    fields["gh_10"] = fields["gh_10"] / GRAVITY
    FILL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **fields)
    tmp.replace(path)


def static_wmb() -> np.ndarray:
    """Wave model bathymetry on N320, from a run that has it, cached in FILL_DIR."""
    path = FILL_DIR / "wmb_n320.npy"
    with _FILL_LOCK:
        if path.is_file():
            return np.load(path)
        reference = get_open_data(STATIC_REFERENCE, param=["wmb"], stream="waef", number=[1])
        wmb = reference["wmb"][-1]
        FILL_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, wmb)
    return np.load(path)


def wave_bands(swh: np.ndarray, mwp: np.ndarray) -> dict[str, np.ndarray]:
    """Significant wave height per period band, from a Pierson-Moskowitz spectrum."""
    with np.errstate(divide="ignore", invalid="ignore"):
        peak_frequency = PM_TM10_OVER_TP / mwp

        def energy_below(frequency):
            """Fraction of the wave energy below `frequency`."""
            return np.exp(-1.25 * (peak_frequency / frequency) ** 4)

        heights = {}
        for name, (shortest_period, longest_period) in WAVE_BANDS.items():
            energy = energy_below(1 / shortest_period) - energy_below(1 / longest_period)
            heights[name] = swh * np.sqrt(np.clip(energy, 0, 1))
        return heights


@lru_cache(maxsize=1)
def _constants(date: datetime, cache: Path | None = None) -> dict[str, np.ndarray]:
    return get_open_data(date, cache, param=PARAM_SFC_FC, levtype="sfc")


@lru_cache(maxsize=1)
def _ocean() -> np.ndarray:
    import earthkit.data as ekd

    land_sea_mask = ekd.from_source("file", str(LSM_PATH))[0].to_numpy(flatten=True)
    return np.equal(land_sea_mask, 0)


def _required_inputs() -> list[str]:
    pressure_level_fields = [f"{param}_{level}" for param in PARAM_PL for level in LEVELS]
    names = [*PARAM_SFC, *PARAM_SFC_FC, *PARAM_WAVE, *pressure_level_fields]
    return [name for name in names if name != "q_10"]


def build_input_state(
    date: datetime,
    number: int | None,
    fill: str = "auto",
    cache: Path | None = None,
) -> tuple[dict, list[str]]:
    """Download and transform one initial state, plus filling.

    Returns the state and what was filled. `number` is an IFS ENS perturbed member; None
    takes the IFS analysis (HRES and wave streams). `cache` keeps the downloaded GRIB files
    there and reuses them (`opendata.grib`).
    """
    if number is None:
        member = {}
        wave = dict(stream="wave")
    else:
        member = dict(stream="enfo", number=[number])
        wave = dict(stream="waef", number=[number])
    # One request per group (pressure levels per variable), all at once: a single
    # connection to the mirror gets ~1 MB/s, and a member needs ~130 MB
    surface_request = dict(param=PARAM_SFC, levtype="sfc", **member)
    wave_request = dict(param=PARAM_WAVE, **wave)
    soil_request = dict(param=PARAM_SOIL, levelist=SOIL_LEVELS, **member)
    level_requests = [dict(param=[param], levelist=LEVELS, **member) for param in PARAM_PL]
    requests_ = [surface_request, wave_request, soil_request, *level_requests]
    with ThreadPoolExecutor(len(requests_)) as pool:
        parts = list(pool.map(lambda request: get_open_data(date, cache, **request), requests_))
    surface, waves, soil, *pressure_levels = parts
    fields = dict(_constants(date, cache))
    for part in (surface, waves, *pressure_levels):
        fields.update(part)
    fields.pop("q_10", None)

    if fill == "always":
        filled = sorted(FILLABLE)
    else:
        filled = sorted(name for name in FILLABLE if name not in fields)
    if filled:
        fields.update(_fill(filled, fields, date))
    missing = [name for name in _required_inputs() if name not in fields]
    if missing:
        raise RuntimeError(f"{date:%Y-%m-%d %H}Z member {number}: missing inputs {missing}")

    wave_direction = np.deg2rad(fields.pop("mwd"))
    fields["cos_mwd"] = np.cos(wave_direction)
    fields["sin_mwd"] = np.sin(wave_direction)
    for name, values in soil.items():
        fields[SOIL_NAMES[name]] = values
    for name in ["sd", "swvl1", "swvl2"]:
        fields[name][:, _ocean()] = np.nan
    for level in LEVELS:
        fields[f"z_{level}"] = fields.pop(f"gh_{level}") * GRAVITY
    return dict(date=date, fields=fields), filled


def _fill(names: list[str], fields: dict[str, np.ndarray], date: datetime) -> dict[str, np.ndarray]:
    """The inputs `names`, from ERA5, the static bathymetry or the member's own wave fields."""
    needs_era5 = any(name in ERA5_SINGLE or name.endswith("_10") for name in names)
    needs_bands = any(name in WAVE_BANDS for name in names)
    era5 = era5_fields(date) if needs_era5 else {}
    bands = wave_bands(fields["swh"], fields["mwp"]) if needs_bands else {}
    filled = {}
    for name in names:
        if name == "wmb":
            filled[name] = np.stack([static_wmb()] * 2)
        elif name in bands:
            filled[name] = bands[name]
        else:
            filled[name] = era5[name]
    return filled


@lru_cache(maxsize=1)
def runner():
    # Before anemoi-models is imported: run the mapper in chunks so the model fits in 16 GB
    # (unchunked it peaks at ~21 GiB, and under WSL2 the spill to system memory is ~6x slower)
    os.environ.setdefault("ANEMOI_INFERENCE_NUM_CHUNKS", "16")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from anemoi.inference.runners.simple import SimpleRunner

    processor = {"attention_implementation": "scaled_dot_product_attention"}
    patch_metadata = {"config": {"model": {"processor": processor}}}
    return SimpleRunner(str(CHECKPOINT), patch_metadata=patch_metadata)


def system_name(fill: str) -> str:
    return SYSTEM + ("-filled" if fill == "always" else "")


def run_date(
    date: datetime,
    fill: str = "auto",
    overwrite: bool = False,
    params: list[str] | None = None,
    path: Path | None = None,
    cache: Path | None = None,
) -> Path | None:
    """Run every member for one start date; later members' inputs download during each run.

    Keeps `params` over the UK box, or every output field if None (the default), in `path`
    (default: the verification store of this system and date). Returns None if the store
    already has them. `cache` keeps the downloaded inputs there (`build_input_state`).
    """
    import torch

    path = path or opendata.store_path(system_name(fill), date)
    if not overwrite and opendata.complete(path, params):
        return None
    numbers = opendata.members()
    leads = opendata.lead_hours()
    names = list(params) if params else None  # every output field: known from the first step
    members_by_field: dict[str, list[np.ndarray]] = {}
    filled_inputs: set[str] = set()
    with ThreadPoolExecutor(PREFETCH) as pool:

        def prefetch(number: int):
            return pool.submit(build_input_state, date, number, fill, cache)

        # At most PREFETCH members ahead: each input state holds ~1 GB
        pending = deque(prefetch(number) for number in numbers[:PREFETCH])
        for index, number in enumerate(numbers):
            state, filled = pending.popleft().result()
            if index + PREFETCH < len(numbers):
                pending.append(prefetch(numbers[index + PREFETCH]))
            filled_inputs.update(filled)
            torch.manual_seed(number)
            box_by_lead = {}
            for output in runner().run(input_states=state, lead_time=leads[-1]):
                lead = int(output["step"].total_seconds() // 3600)
                if lead in leads:
                    names = names or sorted(output["fields"])
                    boxes = [grid.n320_to_box(output["fields"][name]) for name in names]
                    box_by_lead[lead] = np.stack(boxes)
            for position, name in enumerate(names):
                member = np.stack([box_by_lead[lead][position] for lead in leads])
                members_by_field.setdefault(name, []).append(member)
            del state, box_by_lead
            torch.cuda.empty_cache()
    fields = {name: np.stack(members) for name, members in members_by_field.items()}
    ds = opendata.to_dataset(
        fields, numbers, date, leads,
        system=system_name(fill),
        checkpoint=CHECKPOINT.name,
        fields="all" if params is None else "selected",
        initial_conditions="IFS ENS open data, perturbed member n",
        filled_inputs=", ".join(sorted(filled_inputs)) or "none",
    )
    return opendata.write(ds, path)


def main() -> None:
    opendata.quiet_downloads()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--date", type=datetime.fromisoformat, action="append", help="default: config.yaml dates",
    )
    parser.add_argument(
        "--fill", choices=["auto", "always"], default="auto",
        help="auto: fill only inputs open data lacks; always: fill them all (sensitivity test)",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    dates = args.date or opendata.start_dates()
    for position, date in enumerate(dates, 1):
        progress = f"[{position}/{len(dates)}]"
        start = time.perf_counter()
        try:
            path = run_date(date, args.fill, args.overwrite)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
            print(f"{progress} {date:%Y-%m-%d %H}Z: FAILED {failure}", flush=True)
            continue
        state = "exists" if path is None else f"{time.perf_counter() - start:.0f} s"
        print(f"{progress} {system_name(args.fill)} {date:%Y-%m-%d %H}Z: {state}", flush=True)


if __name__ == "__main__":
    main()
