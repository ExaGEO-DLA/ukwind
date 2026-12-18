"""Which ERA5 inputs a weather-to-power model needs: the quantile regression forest of
`ukwind.energy.quantile_models` on nested sets of inputs, from the hub wind alone to the whole
wind profile and the stability of the air, every set a field AIFS also gives.

Reads: `data/raw/power/era5_<year>.grib`, `era5_levels_<year><month>.grib` and
    `era5_inputs_<year>.grib` (`python -m ukwind.energy.download --inputs`), and what
    `quantile_models.training_table` reads
Writes: `data/processed/power_input_sets.parquet` (`power.input_sets_output`) and the setting
    and input importances of every fold in `data/processed/power_input_sets_folds.parquet`
    (`power.input_sets_folds_output`). Each set's results wait in `power_input_sets.parts/`
    until every set has run, so the sets can run as separate jobs; a rerun skips the sets
    already run since the baseline was last built.
Run: python -m ukwind.energy.input_sets [--sets hub surface ...] [--overwrite]   (after
    ukwind.energy.download --inputs and ukwind.energy.build; 15-45 min a set on 12 cores)

- **Model.** `quantile_models`' forest over every unit, with its folds (each month from March
  predicted from the months before), its leaf size chosen on the month before and its scores,
  so a set's gain over another is the inputs' alone. Every set also has the hour of the day
  and the unit's facts (`quantile_models.UNIT_FACTS`).
- **Sets** (`INPUT_SETS`), each answering one question:
  - `hub`: the hub wind of the curves (the 10-100 m power law). The baseline.
  - `surface`: the 10 and 100 m wind (speed, and direction as sine and cosine) and no hub
    wind: does the model need the hub-height extrapolation, or learn it?
  - `levels`: the 10 m wind and the wind on the pressure levels `power.input_levels`, with
    each level's height above the ground, and no 100 m wind: the route straight from the
    pressure levels, which the 100 m wind of NWP is a diagnostic of.
  - `profile`: both, the whole wind profile.
  - `stability`: the profile, the 2 m temperature, the dew-point depression, the skin over the
    2 m temperature (heating from below or cooling), the potential temperature at 925 hPa over
    2 m and at 850 over 925 hPa (how stable the lowest kilometre or so is), and the air
    density at the hub: does the stability of the air change the output at a given wind?
  - `everything`: the stability set with the hub wind and the 10-100 m shear exponent added:
    do the derived inputs still help on top?
  - `quantile_models`: the inputs of `quantile_models`' forest, to tie the two together.
- **Levels.** Bilinear at each unit and linear in time to the middle of each half hour, as the
  baseline samples ERA5. A level can lie below the ground, where ERA5 extrapolates it; its
  height above the ground is then negative, which the forest sees.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import files, paths, wind
from ukwind.data.era5 import _grib  # noqa: F401  (ecCodes setup before cfgrib opens a file)
from ukwind.data.twp import build as twp_build
from ukwind.energy import build, download, forecast
from ukwind.energy import quantile_models as models
from ukwind.hub import profiles


CONFIG = paths.config("power")
OUTPUT = paths.resolve(CONFIG["input_sets_output"])
FOLDS_OUTPUT = paths.resolve(CONFIG["input_sets_folds_output"])
LEVELS_HPA = [int(level) for level in CONFIG["input_levels"]]
# The forest every set is run with (`quantile_models.MODELS`)
MODEL = "forest"
# Potential temperature: R / cp of dry air, and the reference pressure [hPa]
KAPPA = 0.2857
REFERENCE_HPA = 1000.0
PASCALS_PER_HPA = 100.0
SCREEN_HEIGHT_M = 2.0

SURFACE = [
    "speed_10m", "direction_10m_sin", "direction_10m_cos",
    "speed_100m", "direction_sin", "direction_cos",
]
LEVELS = ["speed_10m", "direction_10m_sin", "direction_10m_cos"] + [
    f"{name}_{level}" for level in LEVELS_HPA
    for name in ("speed", "direction_sin", "direction_cos", "height")
]
PROFILE = list(dict.fromkeys(SURFACE + LEVELS))
STABILITY = PROFILE + [
    "t2m", "dew_depression", "skin_over_2m", "theta_925_over_2m", "theta_850_over_925",
    "density",
]
CONTEXT = ["hour", *models.UNIT_FACTS]
INPUT_SETS = {
    "hub": ["hub_speed", *CONTEXT],
    "surface": [*SURFACE, *CONTEXT],
    "levels": [*LEVELS, *CONTEXT],
    "profile": [*PROFILE, *CONTEXT],
    "stability": [*STABILITY, *CONTEXT],
    "everything": [*STABILITY, "hub_speed", "shear", *CONTEXT],
    "quantile_models": models.MODELS[MODEL][1],
}


def _at_units(ds: xr.Dataset, units: pd.DataFrame) -> xr.Dataset:
    """Every field of `ds` at each unit's position, bilinear, as (time, ..., unit)."""
    latitudes = build._on_grid(units.lat, ds.latitude.values)
    longitudes = build._on_grid(units.lon, ds.longitude.values)
    sampled = ds.load().interp(latitude=latitudes, longitude=longitudes)
    return sampled.drop_vars(["latitude", "longitude"])


def level_fields(units: pd.DataFrame, year: int) -> xr.Dataset:
    """Wind, temperature and geopotential on `LEVELS_HPA` at each unit, every hour of `year`,
    as (time, isobaricInhPa, unit); one month's file at a time keeps memory small.
    """
    months = []
    for month in range(1, 13):
        ds = build.open_era5(download.levels_output(year, month))[["u", "v", "t", "z"]]
        months.append(_at_units(ds.sel(isobaricInhPa=LEVELS_HPA), units))
    return xr.concat(months, dim="time")


def extra_inputs(units: pd.DataFrame, year: int) -> pd.DataFrame:
    """The inputs of `INPUT_SETS` that `quantile_models.training_table` lacks, at each unit
    and half hour of `year`, with columns `unit` and `time`.
    """
    times = build.half_hours(year)
    surface = build.era5_at_units(units, year)
    levels = level_fields(units, year)
    skin = _at_units(build.open_era5(download.inputs_output(year))[["skt"]], units).skt
    ground = forecast.orography_at(units).values

    def half_hourly(hourly: xr.DataArray) -> np.ndarray:
        return build._to_half_hours(hourly, times)

    columns = {}
    for level in LEVELS_HPA:
        at_level = levels.sel(isobaricInhPa=level)
        u, v = half_hourly(at_level.u), half_hourly(at_level.v)
        direction = np.radians(wind.direction(u, v))
        columns[f"speed_{level}"] = wind.speed(u, v)
        columns[f"direction_sin_{level}"] = np.sin(direction)
        columns[f"direction_cos_{level}"] = np.cos(direction)
        columns[f"height_{level}"] = half_hourly(at_level.z) / profiles.G - ground[None, :]
    t2m = half_hourly(surface.t2m)
    surface_hpa = half_hourly(surface.sp) / PASCALS_PER_HPA
    theta_2m = t2m * (REFERENCE_HPA / surface_hpa) ** KAPPA
    theta = {
        level: half_hourly(levels.t.sel(isobaricInhPa=level)) * (REFERENCE_HPA / level) ** KAPPA
        for level in (925, 850)
    }
    columns["t2m"] = t2m
    columns["dew_depression"] = t2m - half_hourly(surface.d2m)
    columns["skin_over_2m"] = half_hourly(skin) - t2m
    columns["theta_925_over_2m"] = theta[925] - theta_2m
    columns["theta_850_over_925"] = theta[850] - theta[925]
    frame = pd.DataFrame({
        "unit": np.tile(units.index.astype(str).to_numpy(), len(times)),
        "time": np.repeat(times.to_numpy(), len(units)),
        **{name: values.ravel().astype("float32") for name, values in columns.items()},
    })
    return frame


def training_table(year: int = CONFIG["year"]) -> pd.DataFrame:
    """`quantile_models.training_table` with the inputs of `extra_inputs`."""
    units = build.modelled_units(twp_build.load())
    table = models.training_table(year)
    return table.merge(extra_inputs(units, year), on=["unit", "time"], how="left")


def part_paths(input_set: str) -> tuple[Path, Path]:
    """Where `main` keeps one set's quantiles and folds until every set has run."""
    folder = OUTPUT.with_suffix(".parts")
    return folder / f"{input_set}.parquet", folder / f"{input_set}_folds.parquet"


def load(columns: list[str] | None = None) -> pd.DataFrame:
    """The table `python -m ukwind.energy.input_sets` wrote: the columns of
    `quantile_models.load` other than its models', and each set's quantiles `<set>_q01`.. [MW];
    only `columns` if given.
    """
    if not OUTPUT.exists():
        raise FileNotFoundError(f"{OUTPUT} not found: run python -m ukwind.energy.input_sets")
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
    table = training_table()
    # A set's results are out of date once the baseline has been built again
    inputs = [build.OUTPUT]
    for input_set in args.sets:
        quantiles_path, folds_path = part_paths(input_set)
        if files.is_current(quantiles_path, inputs) and not args.overwrite:
            print(f"{input_set}: already run since the baseline was built ({quantiles_path})")
            continue
        quantiles, folds = models.run_model(
            table, MODEL, args.threads, inputs=INPUT_SETS[input_set], name=input_set,
        )
        files.write_parquet(quantiles, quantiles_path)
        files.write_parquet(folds, folds_path)
    # The whole table once every set has run on this baseline (other jobs may run the others)
    waiting = [name for name in INPUT_SETS if not files.is_current(part_paths(name)[0], inputs)]
    if waiting:
        print(f"{OUTPUT.name} not written: {', '.join(waiting)} not run since the baseline")
        return
    parts = {name: pd.read_parquet(part_paths(name)[0]) for name in INPUT_SETS}
    folds = pd.concat([pd.read_parquet(part_paths(name)[1]) for name in INPUT_SETS])
    files.write_parquet(models.join(table, parts), OUTPUT)
    files.write_parquet(folds, FOLDS_OUTPUT)
    print(f"wrote {OUTPUT} and {FOLDS_OUTPUT}")


if __name__ == "__main__":
    main()
