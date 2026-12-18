"""AIFS ENS power forecasts end to end with the weather-to-power uncertainty: the quantile
forest of the input comparison driven by each member's 10 and 100 m wind.

Reads: the AIFS ENS forecast stores (as `ukwind.energy.forecast`), the scored cases of
    `power.forecast_output`, `data/raw/power/era5_<year>.grib` and what
    `quantile_models.training_table` reads
Writes: `data/processed/power_forecast_quantiles.parquet` (`power.forecast_quantiles_output`),
    each held-out month cached in `power_forecast_quantiles.parquet.parts/` (redone when the
    baseline or `power.forecast_output` is newer, or with --rebuild)
Run: python -m ukwind.energy.forecast_quantiles [--rebuild]   (after ukwind.energy.forecast;
    about 10 min on 12 cores)

Jethro's split of the uncertainty: the ensemble covers the weather, quantile regression covers
weather-to-power. Each member's weather goes through a model of the spread of output at that
weather, and the members' distributions are pooled.

- **Model.** `quantile_models`' forest over every unit on the `surface` set of
  `ukwind.energy.input_sets` (the 10 and 100 m wind speed and direction, the hour of the day
  and the unit's facts), the best set on ERA5 (`power_input_sets.ipynb`), with leaves of at
  least `LEAF` half hours, the size that set chose on most ERA5 folds.
- **Training.** Every scored ERA5 half hour of the year but those of the valid time's month,
  as the fitted curves of `ukwind.energy.forecast` hold the month out: one forest per month.
  ERA5 is the weather that happened, so the forest learns the spread of output given the
  weather, not the forecast error.
- **Members.** Each member's 10 and 100 m wind, bilinear at the unit (`forecast.fields_at_units`),
  at the valid time T, through the forest: 20 quantiles of capacity factor
  (`quantile_models.QUANTILES`), sorted and kept under MELS over capacity, in MW. The hour
  of the day is T's. Only the systems with a 100 m wind (`SYSTEMS`): IFS ENS open data has none
  for 2025.
- **ERA5.** The same forest on ERA5 at T (hourly, so no interpolation): the floor, the score
  with the weather known.
- **Cases.** The scored (unit, valid time) of `power.forecast_output` (the `power law` rows):
  the hour around T without curtailment or outages, its metered output the mean of two half
  hours. The forest was trained on single half hours.

One row per system, start date, lead time, unit and member, with the quantiles `q01`, ...
[MW]; ERA5's rows (`system` "era5", member 1) have no start date or lead time (NaT, NaN) and
serve every case at their unit and valid time.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import xarray as xr

from ukwind import files, paths
from ukwind.data.twp import build as twp_build
from ukwind.energy import build, forecast, input_sets
from ukwind.energy import quantile_models as models


CONFIG = paths.config("power")
OUTPUT = paths.resolve(CONFIG["forecast_quantiles_output"])
PARTS = OUTPUT.with_name(OUTPUT.name + ".parts")
SYSTEMS = ["aifs-ens", "aifs-ens-v2"]
REFERENCE = "era5"
INPUT_SET = "surface"
INPUTS = input_sets.INPUT_SETS[INPUT_SET]
MODEL = input_sets.MODEL
LEAF = 10
FIELDS = ["10u", "10v", "100u", "100v"]
# The rows of `forecast.load()` whose cases are scored here
METHOD = "power law"


def scored_cases() -> pd.DataFrame:
    """The scored cases of `SYSTEMS` in `forecast.load()`: system, start date, lead time, unit,
    valid time and the limit (`limit_cf`, MELS over capacity).
    """
    table = forecast.load()
    rows = table[(table.method == METHOD) & table.system.isin(SYSTEMS)]
    cases = pd.DataFrame({
        "system": rows.system.astype(str).to_numpy(),
        "init_time": rows.init_time.to_numpy(),
        "lead_h": rows.lead_h.to_numpy(),
        "unit": rows.unit.astype(str).to_numpy(),
        "time": rows.time.to_numpy(),
        "limit_cf": (rows.mels_mw / rows.capacity).to_numpy(dtype=float),
    })
    return cases


def _frame(columns: dict[str, np.ndarray], keys: dict[str, np.ndarray]) -> pd.DataFrame:
    """A frame of the keys and of `columns` flattened alike, inputs in float32."""
    inputs = {name: values.ravel().astype("float32") for name, values in columns.items()}
    return pd.DataFrame({**keys, **inputs})


def member_inputs(system: str, cases: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Each member's inputs at the scored cases of one system, a row per case and member."""
    frames = []
    for date, of_date in cases.groupby("init_time"):
        at_units = forecast.fields_at_units(system, date.to_pydatetime(), units, FIELDS)
        # (member, time, unit) order throughout
        at_units = at_units.transpose("member", "time", "unit")
        columns = models.surface_inputs(
            at_units["10u"].values, at_units["10v"].values,
            at_units["100u"].values, at_units["100v"].values,
        )
        shape = at_units["10u"].shape
        members, times, unit_codes = (at_units[name].values for name in ("member", "time", "unit"))
        keys = {
            "member": np.broadcast_to(members[:, None, None], shape).ravel(),
            "time": np.broadcast_to(times[None, :, None], shape).ravel(),
            "unit": np.broadcast_to(unit_codes.astype(str)[None, None, :], shape).ravel(),
        }
        frame = _frame(columns, keys)
        frames.append(of_date.merge(frame, on=["time", "unit"], how="inner"))
    return pd.concat(frames, ignore_index=True)


def era5_inputs(cases: pd.DataFrame, hourly: xr.Dataset) -> pd.DataFrame:
    """ERA5's inputs at each scored (unit, valid time), from its hourly fields at the units
    (`build.era5_at_units`), a row each.
    """
    at_units = hourly.transpose("time", "unit")
    columns = models.surface_inputs(
        at_units.u10.values, at_units.v10.values, at_units.u100.values, at_units.v100.values,
    )
    shape = at_units.u10.shape
    times, unit_codes = at_units.time.values, at_units.unit.values.astype(str)
    keys = {
        "time": np.broadcast_to(times[:, None], shape).ravel(),
        "unit": np.broadcast_to(unit_codes[None, :], shape).ravel(),
    }
    frame = _frame(columns, keys)
    wanted = cases.drop_duplicates(["unit", "time"])[["unit", "time", "limit_cf"]]
    out = wanted.merge(frame, on=["unit", "time"], how="inner")
    return out.assign(system=REFERENCE, member=1, init_time=pd.NaT, lead_h=np.nan)


def month_part(month: int):
    return PARTS / f"month_{month:02d}.parquet"


def predict_month(train: pd.DataFrame, test: pd.DataFrame, threads: int) -> pd.DataFrame:
    """`test` (every system's rows of one valid month) with the quantiles [MW] of the forest
    trained on `train`.
    """
    quantiles, _ = models.fit_predict(MODEL, train, test, LEAF, threads, INPUTS)
    megawatts = quantiles * test.capacity.to_numpy()[:, None]
    keys = test[["system", "init_time", "lead_h", "unit", "time", "member"]].reset_index(drop=True)
    values = pd.DataFrame(megawatts.astype("float32"), columns=models.QUANTILE_COLUMNS)
    return keys.join(values)


def build_all(threads: int, rebuild: bool = False) -> pd.DataFrame:
    """Every month's part (cached unless out of date or `rebuild`), concatenated and written
    to `OUTPUT`.
    """
    year = int(CONFIG["year"])
    units = build.modelled_units(twp_build.load())
    facts = models.unit_facts(units)
    cases = scored_cases()
    months = sorted(cases.time.dt.month.unique())
    # A month is out of date once the baseline or the forecast cases have been built again
    inputs = [build.OUTPUT, forecast.OUTPUT]
    todo = [
        month for month in months
        if rebuild or not files.is_current(month_part(month), inputs)
    ]
    if todo:
        started = time.time()
        rows = [member_inputs(system, cases[cases.system == system], units)
                for system in SYSTEMS]
        hourly = build.era5_at_units(units, year)
        rows.append(era5_inputs(cases, hourly))
        rows = pd.concat(rows, ignore_index=True)
        rows["hour"] = rows.time.dt.hour.astype("float32")
        rows = rows.join(facts, on="unit")
        print(f"{len(rows):,} rows of inputs: {time.time() - started:.0f} s", flush=True)
        del hourly
        table = models.training_table(year)
        print(f"{len(table):,} ERA5 half hours: {time.time() - started:.0f} s", flush=True)
        for month in todo:
            train = table[table.month != month]
            test = rows[rows.time.dt.month == month]
            part = predict_month(train, test, threads)
            files.write_parquet(part, month_part(month))
            print(f"month {month}: {len(test):,} rows, {time.time() - started:.0f} s", flush=True)
    out = pd.concat([pd.read_parquet(month_part(month)) for month in months], ignore_index=True)
    for column in ("system", "unit"):
        out[column] = out[column].astype("category")
    files.write_parquet(out, OUTPUT)
    return out


def load() -> pd.DataFrame:
    """The table `python -m ukwind.energy.forecast_quantiles` wrote (see the module docstring)."""
    if not OUTPUT.exists():
        raise FileNotFoundError(
            f"{OUTPUT} not found: run python -m ukwind.energy.forecast_quantiles",
        )
    return pd.read_parquet(OUTPUT)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--threads", type=int, default=models.CPUS,
        help="CPU threads (default: the CPUs this process may use)",
    )
    parser.add_argument("--rebuild", action="store_true", help="refit every month")
    args = parser.parse_args()
    table = build_all(args.threads, args.rebuild)
    print(f"{len(table):,} rows -> {OUTPUT}")


if __name__ == "__main__":
    main()
