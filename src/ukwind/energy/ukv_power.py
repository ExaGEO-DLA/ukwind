"""The weather-to-power forest on Met Office UKV (2 km) wind against the same forest on ERA5
(about 31 km) wind: the same model, folds and half hours, with each source's inputs, to find
when the finer wind helps before fine-tuning AIFS towards UKV.

Reads: the UKV wind at each unit of `ukwind.energy.ukv_download` (`data/raw/power/ukv/`) and
    what `quantile_models.training_table` reads
Writes: `data/processed/power_ukv.parquet` (`power.ukv_output`) and the setting and input
    importances of every fold in `data/processed/power_ukv_folds.parquet`
    (`power.ukv_folds_output`). Each set's results wait in `power_ukv.parts/` until every set
    has run, so the sets can run as separate jobs; a rerun skips the sets already run since
    the baseline and the UKV files were last written.
Run: python -m ukwind.energy.ukv_power [--sets era5_surface ukv_surface ...] [--overwrite]
    (after ukwind.energy.ukv_download and ukwind.energy.build; 15-45 min a set on 10 cores)

- **Model.** `quantile_models`' forest over every unit, with its folds (each month from March
  predicted from the months before), its leaf size chosen on the month before and its scores,
  as in `ukwind.energy.input_sets`. Every set also has the hour of the day and the unit's facts
  (`quantile_models.UNIT_FACTS`).
- **Sets** (`INPUT_SETS`), in pairs that differ only in where the wind comes from:
  - `era5_hub`, `ukv_hub`: the hub wind alone. ERA5's is the baseline's (10-100 m power law);
    UKV's is its profile interpolated in ln(height) to the hub (`hub.levels.wind_at_height`).
  - `era5_10m`, `ukv_10m`: the 10 m speed and direction (as sine and cosine).
  - `era5_surface`, `ukv_surface`: the 10 and 100 m speeds and directions, the best ERA5 set
    of `ukwind.energy.input_sets`.
  - `ukv_profile`: UKV's surface set and its speed on every height of `power.ukv_heights`
    (10-300 m): does the profile UKV resolves through the rotor add to the 10 and 100 m wind?
  - `both`: the ERA5 and UKV surface sets together: does UKV add to ERA5, or say the same?
- **UKV wind.** From the height-level files of the operational UKV (`ukv_download`), each hour
  the T+0 field of the run at that hour (the T+1 field of the run before where it is missing),
  bilinear at the unit, then linear in time to the middle of each half hour, as ERA5 is.
- **Same half hours.** Only the scored half hours where UKV has a value (both hours around the
  middle of the half hour) are used, for every set. UKV had every hour of 2025, so these are
  `input_sets`' half hours and its ERA5 scores are reproduced exactly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import files, paths
from ukwind.data.twp import build as twp_build
from ukwind.energy import build, input_sets, ukv_download
from ukwind.energy import quantile_models as models
from ukwind.hub import levels, profiles


CONFIG = paths.config("power")
OUTPUT = paths.resolve(CONFIG["ukv_output"])
FOLDS_OUTPUT = paths.resolve(CONFIG["ukv_folds_output"])
HEIGHTS_M = ukv_download.HEIGHTS_M
MODEL = input_sets.MODEL
CONTEXT = input_sets.CONTEXT
PREFIX = "ukv_"

TEN_METRE = ["speed_10m", "direction_10m_sin", "direction_10m_cos"]
SURFACE = input_sets.SURFACE
UKV_TEN_METRE = [PREFIX + name for name in TEN_METRE]
UKV_SURFACE = [PREFIX + name for name in SURFACE]
# The UKV speeds on the heights other than 10 and 100 m, which the surface set has
UKV_PROFILE = UKV_SURFACE + [
    f"{PREFIX}speed_{height:g}m" for height in HEIGHTS_M if height not in (10.0, 100.0)
]
INPUT_SETS = {
    "era5_hub": ["hub_speed", *CONTEXT],
    "ukv_hub": [f"{PREFIX}hub_speed", *CONTEXT],
    "era5_10m": [*TEN_METRE, *CONTEXT],
    "ukv_10m": [*UKV_TEN_METRE, *CONTEXT],
    "era5_surface": [*SURFACE, *CONTEXT],
    "ukv_surface": [*UKV_SURFACE, *CONTEXT],
    "ukv_profile": [*UKV_PROFILE, *CONTEXT],
    "both": [*SURFACE, *UKV_SURFACE, *CONTEXT],
}
# The weather of each half hour that `load` keeps beyond `quantile_models.join`'s (which has
# ERA5's `hub_speed`), to tell when one source does better
WEATHER = [
    "speed_10m", "speed_100m", "shear", "ground_m", "hub_height_m",
    f"{PREFIX}speed_10m", f"{PREFIX}speed_100m", f"{PREFIX}shear", f"{PREFIX}hub_speed",
    f"{PREFIX}lead_h",
]


def _hourly(ukv: pd.DataFrame, column: str, units: pd.Index, hours: pd.DatetimeIndex
            ) -> xr.DataArray:
    """One column of the UKV table as (time, unit), NaN at the hours the archive lacks."""
    wide = ukv.pivot(index="time", columns="unit", values=column)
    wide = wide.reindex(index=hours, columns=units)
    return xr.DataArray(
        wide.to_numpy(dtype=float), dims=("time", "unit"),
        coords={"time": hours, "unit": units},
    )


def ukv_inputs(units: pd.DataFrame, year: int) -> pd.DataFrame:
    """The UKV inputs of `INPUT_SETS` at each unit and half hour of `year`, with columns
    `unit` and `time`: the surface inputs (`quantile_models.surface_inputs`), the speed on
    every height, the 10-100 m shear exponent, the hub wind and the lead time of the hour
    before the middle of the half hour.
    """
    codes = units.index.astype(str)
    ukv = ukv_download.load(year, units=list(codes))
    ukv["unit"] = ukv.unit.astype(str)
    hours = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left")
    times = build.half_hours(year)
    names = {height: f"{height:g}" for height in HEIGHTS_M}
    u = {
        height: build._to_half_hours(_hourly(ukv, f"u_{name}", codes, hours), times)
        for height, name in names.items()
    }
    v = {
        height: build._to_half_hours(_hourly(ukv, f"v_{name}", codes, hours), times)
        for height, name in names.items()
    }
    columns = models.surface_inputs(u[10.0], v[10.0], u[100.0], v[100.0])
    for height in HEIGHTS_M:
        if height not in (10.0, 100.0):
            columns[f"speed_{height:g}m"] = np.hypot(u[height], v[height])
    shear = profiles.shear_exponent(
        columns["speed_10m"], build.LOWER_HEIGHT_M, columns["speed_100m"], build.UPPER_HEIGHT_M,
    )
    # Calm hours give an infinite or undefined exponent
    columns["shear"] = np.where(np.isfinite(shear), shear, np.nan)
    # (half hour, unit, height) profiles, interpolated to each unit's hub in ln(height)
    u_profile = np.stack([u[height] for height in HEIGHTS_M], axis=-1)
    v_profile = np.stack([v[height] for height in HEIGHTS_M], axis=-1)
    heights = np.broadcast_to(np.asarray(HEIGHTS_M), u_profile.shape)
    hub = np.full(u_profile.shape[:2], np.nan)
    for column, hub_height in enumerate(units.hub_height_m.to_numpy(dtype=float)):
        hub[:, column] = levels.wind_at_height(
            u_profile[:, column], v_profile[:, column], heights[:, column], hub_height,
        )
    columns["hub_speed"] = hub
    lead = _hourly(ukv, "lead_h", codes, hours)
    # The lead of the hour that starts the half hour
    lead_at = lead.reindex(time=times.floor("h")).to_numpy()
    columns["lead_h"] = lead_at
    return pd.DataFrame({
        "unit": np.tile(codes.to_numpy(), len(times)),
        "time": np.repeat(times.to_numpy(), len(units)),
        **{PREFIX + name: values.ravel().astype("float32") for name, values in columns.items()},
    })


def training_table(year: int = CONFIG["year"]) -> pd.DataFrame:
    """`quantile_models.training_table` with the UKV inputs, on the half hours where UKV
    has every input.
    """
    units = build.modelled_units(twp_build.load())
    table = models.training_table(year)
    table = table.merge(ukv_inputs(units, year), on=["unit", "time"], how="left")
    needed = [*UKV_PROFILE, f"{PREFIX}hub_speed"]
    has_ukv = table[needed].notna().all(axis=1)
    return table[has_ukv].reset_index(drop=True)


def join(table: pd.DataFrame, parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """`quantile_models.join` with the weather of each half hour (`WEATHER`)."""
    out = models.join(table, parts)
    weather = table[["unit", "time", *WEATHER]]
    return out.merge(weather, on=["unit", "time"], how="left")


def ukv_files(year: int = CONFIG["year"]) -> list[Path]:
    """The UKV files of `year` (`ukv_download`), which the results are out of date without."""
    return sorted(ukv_download.RAW_DIR.glob(f"{year}????.parquet"))


def part_paths(input_set: str) -> tuple[Path, Path]:
    """Where `main` keeps one set's quantiles and folds until every set has run."""
    folder = OUTPUT.with_suffix(".parts")
    return folder / f"{input_set}.parquet", folder / f"{input_set}_folds.parquet"


def load(columns: list[str] | None = None) -> pd.DataFrame:
    """The table `python -m ukwind.energy.ukv_power` wrote: the columns of
    `quantile_models.load` other than its models', the weather of each half hour from ERA5
    (`speed_10m`, `speed_100m`, `shear`, `hub_speed`) and UKV (the same with `ukv_`, and
    `ukv_lead_h`), the unit's `ground_m` and `hub_height_m`, and each set's quantiles
    `<set>_q01`.. [MW]; only `columns` if given.
    """
    if not OUTPUT.exists():
        raise FileNotFoundError(f"{OUTPUT} not found: run python -m ukwind.energy.ukv_power")
    return pd.read_parquet(OUTPUT, columns=columns)


def load_folds() -> pd.DataFrame:
    """Per set (`model`) and test month: the leaf size chosen, the half hours trained on and
    the importance of each input [%].
    """
    return pd.read_parquet(FOLDS_OUTPUT)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sets", nargs="+", default=list(INPUT_SETS), choices=list(INPUT_SETS),
    )
    parser.add_argument(
        "--threads", type=int, default=models.CPUS,
        help="CPU threads (default: the CPUs this process may use)",
    )
    parser.add_argument("--overwrite", action="store_true", help="refit sets already run")
    args = parser.parse_args()
    # A set's results are out of date once the baseline or a UKV file has been written again
    inputs = [build.OUTPUT, *ukv_files()]
    todo = [
        name for name in args.sets
        if args.overwrite or not files.is_current(part_paths(name)[0], inputs)
    ]
    for name in sorted(set(args.sets) - set(todo)):
        print(f"{name}: already run since the baseline and UKV files ({part_paths(name)[0]})")
    if todo:
        table = training_table()
        print(f"{len(table)} scored half hours with UKV, {table.unit.nunique()} units", flush=True)
    for input_set in todo:
        quantiles, folds = models.run_model(
            table, MODEL, args.threads, inputs=INPUT_SETS[input_set], name=input_set,
        )
        quantiles_path, folds_path = part_paths(input_set)
        files.write_parquet(quantiles, quantiles_path)
        files.write_parquet(folds, folds_path)
    # The whole table once every set has run on these inputs (other jobs may run the others)
    waiting = [name for name in INPUT_SETS if not files.is_current(part_paths(name)[0], inputs)]
    if waiting:
        print(f"{OUTPUT.name} not written: {', '.join(waiting)} not run on these inputs")
        return
    if not todo:
        if files.is_current(OUTPUT, [part_paths(name)[0] for name in INPUT_SETS]):
            print(f"{OUTPUT.name} is up to date (delete it to join the parts again)")
            return
        table = training_table()
    parts = {name: pd.read_parquet(part_paths(name)[0]) for name in INPUT_SETS}
    folds = pd.concat([pd.read_parquet(part_paths(name)[1]) for name in INPUT_SETS])
    files.write_parquet(join(table, parts), OUTPUT)
    files.write_parquet(folds, FOLDS_OUTPUT)
    print(f"wrote {OUTPUT} and {FOLDS_OUTPUT}")


if __name__ == "__main__":
    main()
