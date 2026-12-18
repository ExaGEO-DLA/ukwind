"""Run the forecasts of the one-date AIFS ENS v2 case study, for `aifs_ens_uk_wind.ipynb`.

Reads: ECMWF open data and the checkpoint in `data/raw/aifs/`
Writes: `data/processed/aifs_case/<YYYYMMDDTHH>/` (`forecast.case_dir`) and the downloaded
    GRIB files in `data/raw/aifs_case/<YYYYMMDDTHH>/` (`forecast.case_raw_dir`)
Run: python -m ukwind.forecast.case [--date 2026-10-12T00] [--step analysis]

This is the run stage; the notebook is the analysis stage and only reads what this writes.
Run it once per start date (the model parts need the `aifs` extra and a GPU), then change
the plots as often as needed without running anything again.

Each step writes one store in `forecast.case_dir/<YYYYMMDDTHH>/` and is skipped when that
store is complete (`--overwrite` redoes it). The model runs keep every output field, so a
new plot never needs the GPU again:

- `deterministic.zarr`: AIFS ENS v2 from the IFS analysis, `--lead-time` hours. Every
  output field on the UK box, a few global numbers per step, and the zonal-mean zonal
  wind and global MSLP of the last step.
- `aifs-ens-v2.zarr`: the ensemble. Member n starts from IFS ENS perturbed member n, as
  in the verification (`aifs_ens.run_date`), with every output field on the UK box.
- `ifs-ens.zarr`: IFS ENS members 1..n of `OPEN_DATA_PARAMS`, the same start and lead
  times (`opendata.fetch`; a param added later downloads only that param).
- `ifs-analysis.zarr`: IFS analyses of `OPEN_DATA_PARAMS` at every valid time, written
  only once all of them are published (5 days after the start).

Every GRIB file the run downloads is kept in `forecast.case_raw_dir/<YYYYMMDDTHH>/`
(~2 GB), so a re-run, even with `--overwrite`, reads them instead of the network.

Members and lead times are `forecast.members` and `forecast.lead_hours`; the start date
defaults to `forecast.case_date`.

    python -m ukwind.forecast.case                       # forecast.case_date
    python -m ukwind.forecast.case --date 2026-10-12T00 --step analysis
"""

from __future__ import annotations

import argparse
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import paths, wind
from ukwind.forecast import aifs_ens, grid, opendata


CONFIG = paths.config("forecast")
CASE_DIR = paths.resolve(CONFIG["case_dir"])
CASE_RAW_DIR = paths.resolve(CONFIG["case_raw_dir"])
CASE_DATE = datetime.fromisoformat(str(CONFIG["case_date"]))
# IFS ENS and analysis fields from open data; the AIFS runs keep every output field
OPEN_DATA_PARAMS = ["10u", "10v", "100u", "100v", "msl"]
STEPS = ["deterministic", "aifs-ens-v2", "ifs-ens", "ifs-analysis"]
MODEL_STEPS = ("deterministic", "aifs-ens-v2")
# variable in deterministic.zarr -> label of the summary table
STAT_LABELS = {
    "mean_2t_c": "mean 2t (C)",
    "max_ws10": "max 10 m wind (m/s)",
    "max_ws100": "max 100 m wind (m/s)",
    "min_msl_hpa": "min MSLP (hPa)",
    "mean_tp_mm": "mean tp (mm / 6 h)",
}
REGULAR_RES = 0.25
DOWNLOAD_THREADS = 8


def case_dir(date: datetime) -> Path:
    return CASE_DIR / f"{date:%Y%m%dT%H}"


def store(step: str, date: datetime) -> Path:
    return case_dir(date) / f"{step}.zarr"


def raw_dir(date: datetime) -> Path:
    """Where the GRIB files downloaded for `date` are kept."""
    return CASE_RAW_DIR / f"{date:%Y%m%dT%H}"


def to_regular(values: np.ndarray) -> np.ndarray:
    """N320 -> global regular 0.25° grid (lat 90 -> -90, lon 0 -> 359.75), as earthkit-regrid's
    interpolate.
    """
    matrix, shape = grid.find_matrix({"grid": "N320"}, {"grid": [REGULAR_RES, REGULAR_RES]})
    return (matrix @ np.asarray(values).ravel()).reshape(shape)


def run_deterministic(date: datetime, lead_time: int = 12, verbose: bool = False,
                      cache: Path | None = None) -> xr.Dataset:
    """AIFS ENS v2 from the IFS analysis at `date`: every output field on the UK box, plus global
    summaries.
    """
    state, filled = aifs_ens.build_input_state(date, None, cache=cache)
    steps = []
    for out in aifs_ens.runner().run(input_states=state, lead_time=lead_time):
        if verbose:
            from anemoi.inference.outputs.printer import print_state

            print_state(out)
        steps.append({"date": out["date"], "step": out["step"],
                      "fields": {k: np.array(v, copy=True) for k, v in out["fields"].items()}})
    fields = [s["fields"] for s in steps]
    last = fields[-1]
    # (time, lat, lon)
    uk = {name: np.stack([grid.n320_to_box(f[name]) for f in fields]) for name in sorted(last)}
    stats = {
        "mean_2t_c": [np.mean(f["2t"]) - 273.15 for f in fields],
        "max_ws10": [np.max(wind.speed(f["10u"], f["10v"])) for f in fields],
        "max_ws100": [np.max(wind.speed(f["100u"], f["100v"])) for f in fields],
        "min_msl_hpa": [np.min(f["msl"]) / 100 for f in fields],
        "mean_tp_mm": [np.mean(f["tp"]) * 1000 for f in fields],
    }
    zonal_u = np.stack([to_regular(last[f"u_{p}"]).mean(axis=1) for p in aifs_ens.LEVELS])
    ds = xr.Dataset(
        {
            **{name: (("time", "lat", "lon"), values) for name, values in uk.items()},
            **{
                name: ("time", np.asarray(values, dtype=np.float64))
                for name, values in stats.items()
            },
            "zonal_u": (("level", "latitude"), zonal_u.astype(np.float32)),
            "msl_global": (("latitude", "longitude"), to_regular(last["msl"]).astype(np.float32)),
        },
        coords={
            "time": pd.to_datetime([s["date"] for s in steps]),
            "lead_h": ("time", [int(s["step"].total_seconds() // 3600) for s in steps]),
            "lat": grid.latitudes(),
            "lon": grid.longitudes(),
            "level": aifs_ens.LEVELS,
            "latitude": np.linspace(90, -90, 721),
            "longitude": np.arange(0, 360, REGULAR_RES),
        },
    )
    ds.attrs.update(
        init_time=f"{date:%Y-%m-%dT%H:%M}",
        checkpoint=aifs_ens.CHECKPOINT.name,
        fields="all",
        initial_conditions="IFS analysis (open data)",
        filled_inputs=", ".join(sorted(filled)) or "none",
        output_fields=", ".join(sorted(last)),
        n320_points=int(next(iter(last.values())).size),
    )
    return ds


def _analysis(valid: datetime, cache: Path | None = None) -> dict[str, np.ndarray] | None:
    """OPEN_DATA_PARAMS of the IFS analysis (step 0) valid at `valid`, or None if not published."""
    import earthkit.data as ekd

    request = dict(
        date=valid.strftime("%Y-%m-%d"),
        time=valid.hour,
        step=0,
        param=OPEN_DATA_PARAMS,
        levtype="sfc",
    )
    try:
        with opendata.grib(request, "ifs", cache) as path:
            found = {
                f.metadata("shortName"): grid.crop_open_data(f.to_numpy())
                for f in ekd.from_source("file", str(path))
            }
    except Exception:  # not yet published, or older than the archive
        return None
    return found if set(OPEN_DATA_PARAMS) <= set(found) else None


def analyses(date: datetime, cache: Path | None = None) -> tuple[xr.Dataset | None, list[datetime]]:
    """IFS analyses at every valid time of the forecasts, and the valid times still missing."""
    times = [date + timedelta(hours=h) for h in opendata.lead_hours()]
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        found = dict(zip(times, pool.map(lambda t: _analysis(t, cache), times)))
    missing = [t for t, f in found.items() if f is None]
    if missing:
        return None, missing
    ds = xr.Dataset(
        {
            p: (("time", "lat", "lon"), np.stack([found[t][p] for t in times]))
            for p in OPEN_DATA_PARAMS
        },
        coords={"time": pd.to_datetime(times), "lat": grid.latitudes(), "lon": grid.longitudes()},
    )
    ds.attrs.update(source=f"ECMWF open data ({CONFIG['source']}), IFS analysis (oper, step 0)")
    return ds, []


def run(date: datetime, steps: list[str] = STEPS, lead_time: int = 12, fill: str = "auto",
        overwrite: bool = False) -> None:
    """Make every missing or incomplete store of `steps` for `date`, printing what each step did."""
    cache = raw_dir(date)
    for step in steps:
        path = store(step, date)
        t0 = time.perf_counter()
        needed_params = None if step in MODEL_STEPS else OPEN_DATA_PARAMS
        if not overwrite and opendata.complete(path, needed_params):
            print(f"{step}: exists ({path})", flush=True)
            continue
        if step == "deterministic":
            opendata.write(run_deterministic(date, lead_time, cache=cache), path)
        elif step == "aifs-ens-v2":
            aifs_ens.run_date(date, fill, overwrite=True, path=path, cache=cache)
        elif step == "ifs-ens":
            opendata.fetch(
                "ifs-ens", date, overwrite, params=OPEN_DATA_PARAMS, path=path, cache=cache,
            )
        elif step == "ifs-analysis":
            ds, missing = analyses(date, cache)
            if missing:
                print(
                    f"{step}: {len(missing)} analyses not published yet "
                    f"(first {missing[0]:%Y-%m-%d %H}Z); run again later",
                    flush=True,
                )
                continue
            opendata.write(ds, path)
        print(f"{step}: {time.perf_counter() - t0:.0f} s -> {path}", flush=True)


def load(date: datetime = CASE_DATE) -> dict[str, xr.Dataset | None]:
    """Every store of `date`, by step. The analyses are None if not made yet; the rest must exist.
    """
    out = {}
    for step in STEPS:
        path = store(step, date)
        if path.exists():
            out[step] = xr.open_zarr(path, consolidated=False).load()
        elif step == "ifs-analysis":
            out[step] = None
        else:
            raise FileNotFoundError(f"{path} does not exist: run `python -m ukwind.forecast.case "
                                    f"--date {date:%Y-%m-%dT%H}` first (needs a GPU)")
    return out


def main() -> None:
    # anemoi-models 0.11.2 (pinned for this checkpoint) indexes with a list of slices in its
    # imputer; torch 2.14 still treats it as a tuple, so results are unaffected. Re-check if
    # torch is upgraded.
    warnings.filterwarnings(
        "ignore",
        message="Using a non-tuple sequence for multidimensional indexing",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore", message="`torch.jit.script` is deprecated", category=FutureWarning,
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--date",
        type=datetime.fromisoformat,
        default=CASE_DATE,
        help="default: forecast.case_date",
    )
    parser.add_argument("--step", choices=STEPS, action="append", help="default: all")
    parser.add_argument(
        "--lead-time", type=int, default=12, help="hours of the deterministic run (default 12)",
    )
    parser.add_argument(
        "--fill", choices=["auto", "always"], default="auto", help="as in ukwind.forecast.aifs_ens",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    opendata.quiet_downloads()
    run(args.date, args.step or STEPS, args.lead_time, args.fill, args.overwrite)


if __name__ == "__main__":
    main()
