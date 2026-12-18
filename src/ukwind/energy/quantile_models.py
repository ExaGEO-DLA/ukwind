"""Probabilistic weather-to-power models: from ERA5 weather at each unit to quantiles of its
metered output, compared with each other and with the power curves on the same half hours.

Reads: `data/raw/power/era5_<year>.grib` (`power.raw_dir`), the baseline table of
    `ukwind.energy.build`, the per-unit table of `ukwind.data.twp.build` and the ERA5
    orography of `ukwind.energy.download`
Writes: `data/processed/power_quantiles.parquet` (`power.quantiles_output`), and the setting
    chosen and the input importances of every fold in
    `data/processed/power_quantiles_folds.parquet` (`power.quantiles_folds_output`). Each
    model's results wait in `power_quantiles.parts/` until every model has run, so the models
    can run as separate jobs and a rerun skips the models already run since the baseline
    was last built.
Run: python -m ukwind.energy.quantile_models [--models idr forest ...] [--overwrite]   (after
    ukwind.energy.build; on 20 cores CatBoost takes hours, the others less)

- **Target.** A unit's metered capacity factor in its scored half hours (`ukwind.energy.build`):
  the half hours the curves are fitted and scored on, without curtailment or outages.
- **Inputs.** ERA5 at the unit, sampled as the baseline samples it: the hub wind the curves
  use (power law), the 10 and 100 m speeds, the 10-100 m shear exponent, the 100 m wind
  direction as its sine and cosine, the air density at the hub and the hour of the day
  (`WEATHER_INPUTS`); the AIFS forecasts have all of them. A model over every unit also has
  the unit's facts (`UNIT_FACTS`: capacity, hub height, turbine rating, rotor, position,
  offshore flag, ERA5 ground height), so that it can tell the units apart.
- **Models** (`MODELS`). Each predicts the capacity factor at the levels `QUANTILES`:
  - `binned`: per farm, the quantiles of the output in each bin of hub wind (the bins and
    minimum counts of `ukwind.energy.fitted`), linear between bin centres. The fitted curve
    with an uncertainty.
  - `idr`: per farm, isotonic distributional regression on the hub wind (Henzi, Ziegel and
    Gneiting 2021): at each of `IDR_THRESHOLDS` thresholds, the probability that the output
    is at most the threshold, falling as the wind rises (an antitonic regression), with no
    other assumption and no setting.
  - `forest_hub` and `forest`: one quantile regression forest (Meinshausen 2006) over every
    unit, on the hub wind and the unit's facts, or on every input. The two tell the method
    from the inputs.
  - `catboost_global` and `catboost_unit`: CatBoost multi-quantile regression, one model over
    every unit (with the unit's code as a category) or one per unit on the weather alone.
- **Quantiles.** Sorted where they cross and kept under the unit's declared limit (MELS) over
  its capacity, as the curves are; not kept above 0, since an idle farm draws power and its
  metered output is then a little below 0.
- **Time order.** Month m, from `FIRST_TEST_MONTH` on, is predicted by models trained on the
  months before it, so no later data is used. A model with a setting to tune (`SETTINGS`: the
  forests' leaf size, CatBoost's learning rate; defaults otherwise) takes the value whose
  model, trained on the months before m - 1, has the lowest CRPS on month m - 1. The fitted
  curves are refitted in the same order (`fitted_ordered_mw`); the baseline's `fitted_mw`
  holds out only the month itself, so it also learns from later months.
- **CRPS.** The levels are the midpoints of `QUANTILE_COUNT` equal bins of probability, so
  twice their mean quantile score approximates the CRPS (`quantile_crps`). For a curve, a
  single value, the CRPS is the absolute error.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from joblib import Parallel, delayed
from quantile_forest import RandomForestQuantileRegressor
from sklearn.isotonic import IsotonicRegression

from ukwind import files, paths, wind
from ukwind.data.twp import build as twp_build
from ukwind.energy import build, fitted, forecast
from ukwind.hub import profiles


CONFIG = paths.config("power")
OUTPUT = paths.resolve(CONFIG["quantiles_output"])
FOLDS_OUTPUT = paths.resolve(CONFIG["quantiles_folds_output"])

QUANTILE_COUNT = 20
QUANTILES = (np.arange(QUANTILE_COUNT) + 0.5) / QUANTILE_COUNT
QUANTILE_COLUMNS = [f"q{index + 1:02d}" for index in range(QUANTILE_COUNT)]
FIRST_TEST_MONTH = 3
# A model needs this many scored half hours to train on (as a fitted curve's farm), and a
# setting this many in the month it is chosen on
MIN_TRAIN_HALF_HOURS = fitted.MIN_FARM_HALF_HOURS
MIN_CHECK_HALF_HOURS = 100

WEATHER_INPUTS = [
    "hub_speed", "speed_10m", "speed_100m", "shear", "direction_sin", "direction_cos",
    "density", "hour",
]
UNIT_FACTS = [
    "capacity", "hub_height_m", "turbine_kw", "rotor_m", "lat", "lon", "offshore", "ground_m",
]
# Per model: what one model is fitted to (a farm, a unit, or every unit: None) and its inputs
MODELS = {
    "binned": ("farm", ["hub_speed"]),
    "idr": ("farm", ["hub_speed"]),
    "forest_hub": (None, ["hub_speed", *UNIT_FACTS]),
    "forest": (None, [*WEATHER_INPUTS, *UNIT_FACTS]),
    "catboost_global": (None, [*WEATHER_INPUTS, "unit", *UNIT_FACTS]),
    "catboost_unit": ("unit", WEATHER_INPUTS),
}
# The one setting tuned per model, its choices, and the value used where the month before has
# too few half hours to choose by
SETTINGS = {
    "forest_hub": ("min_samples_leaf", (3, 10, 30, 100), 30),
    "forest": ("min_samples_leaf", (3, 10, 30, 100), 30),
    "catboost_global": ("learning_rate", (0.03, 0.1, 0.3), 0.1),
    "catboost_unit": ("learning_rate", (0.03, 0.1, 0.3), 0.1),
}
IDR_THRESHOLDS = 200
FOREST_TREES = 100
# Each tree of a forest sees this share of the half hours (and a third of the inputs at each
# split, as in Breiman's regression forests), which keeps a forest over 2 million half hours
# to a few GB
FOREST_SAMPLE_SHARE = 0.25
FOREST_INPUT_SHARE = 1 / 3
CATBOOST_ITERATIONS = 1000
CATBOOST_LOSS = "MultiQuantile:alpha=" + ",".join(f"{level:.3f}" for level in QUANTILES)
# The CPUs this process may use: a Slurm job's share on Linux, every CPU elsewhere
CPUS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def surface_inputs(
    u10: np.ndarray, v10: np.ndarray, u100: np.ndarray, v100: np.ndarray,
) -> dict[str, np.ndarray]:
    """The 10 and 100 m wind speed and direction (as its sine and cosine) from the wind
    components (arrays of any shape): the one definition for ERA5 and the forecasts
    (`ukwind.energy.forecast_quantiles`).
    """
    direction_10m = np.radians(wind.direction(u10, v10))
    direction_100m = np.radians(wind.direction(u100, v100))
    return {
        "speed_10m": wind.speed(u10, v10),
        "direction_10m_sin": np.sin(direction_10m),
        "direction_10m_cos": np.cos(direction_10m),
        "speed_100m": wind.speed(u100, v100),
        "direction_sin": np.sin(direction_100m),
        "direction_cos": np.cos(direction_100m),
    }


def weather_inputs(units: pd.DataFrame, year: int) -> pd.DataFrame:
    """The ERA5 inputs other than the hub wind and air density (which the baseline has) at each
    unit and half hour of `year`: `surface_inputs` and the 10-100 m shear exponent, with
    columns `unit` and `time`.
    """
    at_units = build.era5_at_units(units, year)
    times = build.half_hours(year)
    components = {
        name: build._to_half_hours(at_units[name], times)
        for name in ("u10", "v10", "u100", "v100")
    }
    columns = surface_inputs(
        components["u10"], components["v10"], components["u100"], components["v100"],
    )
    shear = profiles.shear_exponent(
        columns["speed_10m"], build.LOWER_HEIGHT_M, columns["speed_100m"], build.UPPER_HEIGHT_M,
    )
    # Calm hours give an infinite or undefined exponent
    columns["shear"] = np.where(np.isfinite(shear), shear, np.nan)
    return pd.DataFrame({
        "unit": np.tile(units.index.astype(str).to_numpy(), len(times)),
        "time": np.repeat(times.to_numpy(), len(units)),
        **{name: values.ravel().astype("float32") for name, values in columns.items()},
    })


def unit_facts(units: pd.DataFrame) -> pd.DataFrame:
    """The inputs that describe each unit, indexed by its code."""
    ground = forecast.orography_at(units).to_numpy()
    frame = pd.DataFrame({
        "capacity": units.capacity.to_numpy(dtype=float),
        "hub_height_m": units.hub_height_m.to_numpy(dtype=float),
        "turbine_kw": units.turbine_kw.to_numpy(dtype=float),
        "rotor_m": units.rotor_m.to_numpy(dtype=float),
        "lat": units.lat.to_numpy(dtype=float),
        "lon": units.lon.to_numpy(dtype=float),
        "offshore": units.offshore.fillna(False).to_numpy(dtype=float),
        "ground_m": ground,
    }, index=units.index.astype(str))
    return frame.rename_axis("unit")


def training_table(year: int = CONFIG["year"]) -> pd.DataFrame:
    """The scored half hours of the baseline with every input, the farm code, the metered
    capacity factor, the limit the quantiles are kept under (`limit_cf`, MELS over capacity),
    the calendar month and the curve fitted on the months before (`fitted_ordered_mw`).
    """
    units = build.modelled_units(twp_build.load())
    baseline = build.load()
    bins = fitted.training_bins(baseline, units)
    scored = baseline[baseline.scored].reset_index(drop=True)
    scored["unit"] = scored.unit.astype(str)
    on_curve = fitted.capacity_factor(
        bins, scored.unit.map(units.farm), scored.time.dt.month, scored.hub_speed,
        ordered=True,
    )
    capacity = scored.unit.map(units.capacity).to_numpy()
    ordered_mw = pd.Series(on_curve.capacity_factor.to_numpy() * capacity)
    scored["fitted_ordered_mw"] = ordered_mw.clip(upper=scored.mels_mw).astype("float32")
    table = scored.merge(weather_inputs(units, year), on=["unit", "time"], how="left")
    table = table.join(unit_facts(units), on="unit")
    table["hour"] = (table.time.dt.hour + table.time.dt.minute / 60).astype("float32")
    table["month"] = table.time.dt.month
    table["farm"] = table.unit.map(units.farm)
    table["metered_cf"] = table.metered_mw / table.capacity
    table["limit_cf"] = table.mels_mw / table.capacity
    return table


def quantile_crps(quantiles: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """CRPS of each row of (rows, `QUANTILE_COUNT`) quantiles at `QUANTILES`: twice the mean
    quantile score over the levels, the midpoint rule for CRPS = 2 * integral of the quantile
    score over the levels.
    """
    error = np.asarray(observed, dtype=float)[:, None] - quantiles
    score = np.maximum(QUANTILES * error, (QUANTILES - 1) * error)
    return 2 * score.mean(axis=1)


def _binned(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """(test rows, levels) capacity factors: the quantiles of the output in each bin of hub
    wind with enough half hours, linear between bin centres.
    """
    bins = fitted.speed_bin(train.hub_speed)
    counts = bins.value_counts()
    kept = counts.index[counts >= fitted.MIN_BIN_HALF_HOURS]
    in_kept = bins.isin(kept)
    by_bin = train.metered_cf[in_kept].groupby(bins[in_kept])
    levels = by_bin.quantile(QUANTILES).unstack().sort_index()
    centres = levels.index.to_numpy() * fitted.SPEED_BIN_M_S
    speeds = test.hub_speed.to_numpy(dtype=float)
    columns = [np.interp(speeds, centres, levels[level].to_numpy()) for level in levels.columns]
    return np.stack(columns, axis=1)


def _idr(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """(test rows, levels) capacity factors from isotonic distributional regression on the hub
    wind: the conditional CDF at thresholds spread over the training output (its quantiles),
    each an antitonic regression on the wind, linear between training winds and flat beyond
    them; the quantiles are its generalised inverse.
    """
    speeds = train.hub_speed.to_numpy(dtype=float)
    output = train.metered_cf.to_numpy(dtype=float)
    thresholds = np.unique(np.quantile(output, np.linspace(0, 1, IDR_THRESHOLDS + 1)))
    test_speeds = test.hub_speed.to_numpy(dtype=float)
    cdf = np.empty((len(test_speeds), len(thresholds)))
    for index, threshold in enumerate(thresholds):
        regression = IsotonicRegression(
            increasing=False, y_min=0.0, y_max=1.0, out_of_bounds="clip",
        )
        regression.fit(speeds, (output <= threshold).astype(float))
        cdf[:, index] = regression.predict(test_speeds)
    # A CDF does not fall as the threshold rises
    cdf = np.maximum.accumulate(cdf, axis=1)
    below = (cdf[:, :, None] < QUANTILES[None, None, :]).sum(axis=1)
    return thresholds[np.minimum(below, len(thresholds) - 1)]


def _forest(train: pd.DataFrame, test: pd.DataFrame, inputs: list[str], leaf: int,
            threads: int) -> tuple[np.ndarray, np.ndarray]:
    """(test rows, levels) capacity factors of a quantile regression forest with leaves of at
    least `leaf` half hours, and its input importances [%].
    """
    forest = RandomForestQuantileRegressor(
        n_estimators=FOREST_TREES, min_samples_leaf=leaf, max_features=FOREST_INPUT_SHARE,
        max_samples=FOREST_SAMPLE_SHARE, n_jobs=threads, random_state=0,
    )
    # Forests take no missing inputs: the rotor of the few units without one is the median's
    filled = train[inputs].fillna(train[inputs].median())
    forest.fit(filled, train.metered_cf)
    quantiles = forest.predict(test[inputs].fillna(train[inputs].median()),
                               quantiles=list(QUANTILES))
    return quantiles, 100 * forest.feature_importances_


def _catboost(train: pd.DataFrame, test: pd.DataFrame, inputs: list[str], rate: float,
              threads: int) -> tuple[np.ndarray, np.ndarray]:
    """(test rows, levels) capacity factors of CatBoost multi-quantile regression, and its
    input importances [%].
    """
    regressor = CatBoostRegressor(
        loss_function=CATBOOST_LOSS, learning_rate=rate, iterations=CATBOOST_ITERATIONS,
        thread_count=threads, random_seed=0, verbose=False, allow_writing_files=False,
    )
    categorical = [name for name in inputs if name == "unit"]
    regressor.fit(train[inputs], train.metered_cf, cat_features=categorical)
    return regressor.predict(test[inputs]), regressor.get_feature_importance()


def fit_predict(model: str, train: pd.DataFrame, test: pd.DataFrame, setting: float | None,
                 threads: int, inputs: list[str] | None = None) -> tuple[np.ndarray, dict]:
    """(test rows, levels) capacity factors of `model` trained on `train` (on `inputs`, its
    own by default), sorted and kept under `limit_cf`, and its input importances.
    """
    inputs = inputs or MODELS[model][1]
    importances = None
    if model == "binned":
        quantiles = _binned(train, test)
    elif model == "idr":
        quantiles = _idr(train, test)
    elif model.startswith("forest"):
        quantiles, importances = _forest(train, test, inputs, int(setting), threads)
    else:
        quantiles, importances = _catboost(train, test, inputs, setting, threads)
    quantiles = np.minimum(np.sort(quantiles, axis=1), test.limit_cf.to_numpy()[:, None])
    named = {} if importances is None else {
        f"importance_{name}": value for name, value in zip(inputs, importances)
    }
    return quantiles, named


def _varies(train: pd.DataFrame) -> bool:
    """Whether the metered output trained on takes more than one value: a model cannot learn
    from a unit that metered 0 throughout, as 2__PENEC001/2 did from January to June 2025 while
    declaring full availability.
    """
    return train.metered_cf.nunique() > 1


def _choose_setting(rows: pd.DataFrame, month: int, model: str, threads: int,
                    inputs: list[str] | None = None) -> float:
    """The value of the model's setting (`SETTINGS`) whose model, trained on the months before
    `month` - 1, has the lowest mean CRPS on `month` - 1; the default where either has too few
    half hours.
    """
    _, choices, default = SETTINGS[model]
    train = rows[rows.month < month - 1]
    check = rows[rows.month == month - 1]
    too_few = len(train) < MIN_TRAIN_HALF_HOURS or len(check) < MIN_CHECK_HALF_HOURS
    if too_few or not _varies(train):
        return default
    scores = {}
    for value in choices:
        quantiles, _ = fit_predict(model, train, check, value, threads, inputs)
        scores[value] = quantile_crps(quantiles, check.metered_cf.to_numpy()).mean()
    return min(scores, key=scores.get)


def _fold(
    rows: pd.DataFrame, month: int, model: str, threads: int, inputs: list[str] | None = None,
) -> tuple[pd.DataFrame, dict] | None:
    """Quantiles [MW] of `month` from `model` trained on the months before it, indexed as
    `rows`, and the fold's setting and input importances; None where the months before have
    too few half hours or a single value of output, or `month` has none.
    """
    train = rows[rows.month < month]
    test = rows[rows.month == month]
    if len(train) < MIN_TRAIN_HALF_HOURS or test.empty or not _varies(train):
        return None
    setting = _choose_setting(rows, month, model, threads, inputs) if model in SETTINGS else None
    quantiles, importances = fit_predict(model, train, test, setting, threads, inputs)
    megawatts = quantiles * test.capacity.to_numpy()[:, None]
    frame = pd.DataFrame(
        megawatts.astype("float32"), index=test.index, columns=QUANTILE_COLUMNS,
    )
    return frame, {"month": month, "setting": setting, "train_half_hours": len(train),
                   **importances}


def _group_folds(
    rows: pd.DataFrame, months: list[int], model: str,
) -> list[tuple[pd.DataFrame, dict]]:
    """Every fold of one farm's or unit's own model, one thread."""
    done = []
    for month in months:
        result = _fold(rows, month, model, threads=1)
        if result is not None:
            done.append(result)
    return done


def run_model(
    table: pd.DataFrame, model: str, threads: int, months: list[int] | None = None,
    inputs: list[str] | None = None, name: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-sample quantiles [MW] of `model` for the half hours of `table` (`training_table`)
    in the test months (columns `unit`, `time`, `<name>_q01`..), and a table of its folds
    (the farm or unit, or empty for a model over every unit). A model over every unit can take
    other `inputs` than its own, under another `name` (`ukwind.energy.input_sets`).
    """
    months = months or list(range(FIRST_TEST_MONTH, 13))
    group = MODELS[model][0]
    if inputs is not None and group is not None:
        raise ValueError(f"{model} is fitted per {group}: it takes only its own inputs")
    name = name or model
    started = time.time()
    if group is None:
        results = []
        for month in months:
            result = _fold(table, month, model, threads, inputs)
            if result is not None:
                results.append((result[0], {"group": "", **result[1]}))
            print(f"{name}, month {month}: {time.time() - started:.0f} s", flush=True)
    else:
        groups = list(table.groupby(group))
        per_group = Parallel(n_jobs=threads)(
            delayed(_group_folds)(rows, months, model) for _, rows in groups
        )
        results = [
            (frame, {"group": name, **fold})
            for (name, _), done in zip(groups, per_group) for frame, fold in done
        ]
        print(f"{model}: {time.time() - started:.0f} s", flush=True)
    quantiles = pd.concat([frame for frame, _ in results]).add_prefix(f"{name}_")
    quantiles = table.loc[quantiles.index, ["unit", "time"]].join(quantiles)
    folds = pd.DataFrame([{"model": name, **fold} for _, fold in results])
    return quantiles.reset_index(drop=True), folds


def join(table: pd.DataFrame, parts: dict[str, pd.DataFrame],
         months: list[int] | None = None) -> pd.DataFrame:
    """The test half hours of `table` with the curves and every model's quantiles (`parts`, the
    first frame of `run_model` per model), NaN where a model has no fold.
    """
    months = months or list(range(FIRST_TEST_MONTH, 13))
    keep = ["unit", "farm", "time", "month", "metered_mw", "mels_mw", "capacity", "offshore",
            "hub_speed", "model_mw", "fitted_mw", "fitted_ordered_mw"]
    out = table.loc[table.month.isin(months), keep].reset_index(drop=True)
    for quantiles in parts.values():
        out = out.merge(quantiles, on=["unit", "time"], how="left")
    return out


def part_paths(model: str) -> tuple[Path, Path]:
    """Where `main` keeps one model's quantiles and folds until every model has run."""
    folder = OUTPUT.with_suffix(".parts")
    return folder / f"{model}.parquet", folder / f"{model}_folds.parquet"


def load() -> pd.DataFrame:
    """The table `python -m ukwind.energy.quantile_models` wrote: one row per scored half hour
    of the test months, with `unit`, `farm`, `time`, `month`, `metered_mw`, `mels_mw`,
    `capacity`, `offshore`, `hub_speed`, the curves' output `model_mw` (TWP), `fitted_mw`
    (month held out) and `fitted_ordered_mw` (months before), and each model's quantiles
    `<model>_q01`.. [MW].
    """
    if not OUTPUT.exists():
        raise FileNotFoundError(
            f"{OUTPUT} not found: run python -m ukwind.energy.quantile_models",
        )
    return pd.read_parquet(OUTPUT)


def load_folds() -> pd.DataFrame:
    """Per model, farm or unit (empty for a model over every unit) and test month: the setting
    chosen, the half hours trained on and the importance of each input [%].
    """
    return pd.read_parquet(FOLDS_OUTPUT)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument(
        "--threads", type=int, default=CPUS,
        help="CPU threads (default: the CPUs this process may use)",
    )
    parser.add_argument("--overwrite", action="store_true", help="refit models already run")
    args = parser.parse_args()
    table = training_table()
    # A model's results are out of date once the baseline has been built again
    inputs = [build.OUTPUT]
    for model in args.models:
        quantiles_path, folds_path = part_paths(model)
        if files.is_current(quantiles_path, inputs) and not args.overwrite:
            print(f"{model}: already run since the baseline was built ({quantiles_path})")
            continue
        quantiles, folds = run_model(table, model, args.threads)
        files.write_parquet(quantiles, quantiles_path)
        files.write_parquet(folds, folds_path)
    # The whole table once every model has run on this baseline (other jobs may run the others)
    waiting = [model for model in MODELS if not files.is_current(part_paths(model)[0], inputs)]
    if waiting:
        print(f"{OUTPUT.name} not written: {', '.join(waiting)} not run since the baseline")
        return
    parts = {model: pd.read_parquet(part_paths(model)[0]) for model in MODELS}
    folds = pd.concat([pd.read_parquet(part_paths(model)[1]) for model in MODELS])
    files.write_parquet(join(table, parts), OUTPUT)
    files.write_parquet(folds, FOLDS_OUTPUT)
    print(f"wrote {OUTPUT} and {FOLDS_OUTPUT}")


if __name__ == "__main__":
    main()
