"""Power curves fitted to Elexon's metered output: for the units without a usable
thewindpower.net (TWP) curve, and as a check on the TWP curves where there is one.

For each farm code (`wind_sites.farm`), the mean metered capacity factor of its scored half hours
(`ukwind.energy.build`) in each bin of ERA5 hub-height wind, the bins 0.5 m/s wide and centred on
multiples of 0.5 m/s: the method of bins of IEC 61400-12-1, on a farm's metered output instead of
one test turbine's. The curve is linear between bin centres and keeps its end values beyond them.
Fitted against ERA5 wind, it takes in what a TWP curve leaves out (wakes, electrical losses, the
curve of a turbine TWP does not have) and the error of ERA5's hub wind at the farm: it is the
farm's output as ERA5 sees it, not the turbine's curve.

Leave one month out: the curve a half hour is modelled with is fitted on the farm's scored half
hours of the other eleven months of the year, so no half hour is scored against a curve fitted
to it. With `ordered`, only the months before it, as a forecaster would have had them
(`ukwind.energy.quantile_models` compares its models with the curves this way).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


SPEED_BIN_M_S = 0.5
# A bin enters a curve with at least this many scored half hours
MIN_BIN_HALF_HOURS = 20
# A farm gets a curve with at least this many scored half hours in the months it is fitted on
MIN_FARM_HALF_HOURS = 1000


def speed_bin(speed: pd.Series) -> pd.Series:
    """The bin of each hub wind speed [m/s]: the nearest multiple of `SPEED_BIN_M_S`, as its
    number (NaN where the speed is).
    """
    return np.round(speed / SPEED_BIN_M_S)


def training_bins(baseline: pd.DataFrame, turbines: pd.DataFrame) -> pd.DataFrame:
    """The sum and count of the metered capacity factor over the scored half hours of
    `baseline`, per farm code, calendar month and speed bin (index `farm`, `month`, `speed_bin`;
    columns `cf_sum`, `half_hours`). `turbines` gives each unit's capacity and farm code.
    """
    scored = baseline[baseline.scored]
    unit_ids = scored.unit.astype(str)
    metered_cf = scored.metered_mw / unit_ids.map(turbines.capacity)
    keys = [
        unit_ids.map(turbines.farm).rename("farm"),
        scored.time.dt.month.rename("month"),
        speed_bin(scored.hub_speed).rename("speed_bin"),
    ]
    grouped = metered_cf.groupby(keys)
    return pd.DataFrame({"cf_sum": grouped.sum(), "half_hours": grouped.size()})


def curve(
    farm_bins: pd.DataFrame, held_out: int | None = None, ordered: bool = False,
) -> pd.Series:
    """One farm's fitted curve: the mean metered capacity factor at each bin centre (index
    `hub_speed` [m/s]) over its months other than `held_out` (all of them when None), or with
    `ordered` the months before it, from the bins with at least `MIN_BIN_HALF_HOURS`.
    `farm_bins` is `training_bins` of one farm (index `month`, `speed_bin`). Empty where those
    months have fewer than `MIN_FARM_HALF_HOURS`.
    """
    months = farm_bins.index.get_level_values("month")
    training = farm_bins[months < held_out] if ordered else farm_bins[months != held_out]
    totals = training.groupby(level="speed_bin").sum()
    if totals.half_hours.sum() < MIN_FARM_HALF_HOURS:
        return pd.Series(dtype=float, name="capacity_factor")
    kept = totals[totals.half_hours >= MIN_BIN_HALF_HOURS]
    centres = pd.Index(kept.index.to_numpy() * SPEED_BIN_M_S, name="hub_speed")
    mean_cf = (kept.cf_sum / kept.half_hours).to_numpy()
    return pd.Series(mean_cf, index=centres, name="capacity_factor")


def capacity_factor(
    bins: pd.DataFrame, farm: pd.Series, month: pd.Series, speed: pd.Series,
    ordered: bool = False,
) -> pd.DataFrame:
    """Each half hour's capacity factor on its farm's curve fitted without its month, or with
    `ordered` on the months before it (`curve` with `held_out`), for half hours given by farm
    code, calendar month and hub speed [m/s] (`bins` is `training_bins`). Columns:
    `capacity_factor`, NaN where the farm has no curve for that month or the speed is NaN;
    `extrapolated`, True where the speed lies beyond the curve's bins, so the curve keeps its
    end value.
    """
    speeds = speed.to_numpy(dtype=float)
    shares = np.full(len(speeds), np.nan)
    extrapolated = np.zeros(len(speeds), dtype=bool)
    keys = pd.DataFrame({"farm": farm.to_numpy(), "month": month.to_numpy()})
    fitted_farms = set(bins.index.get_level_values("farm"))
    for (farm_code, held_out), positions in keys.groupby(["farm", "month"]).indices.items():
        if farm_code not in fitted_farms:
            continue
        fitted = curve(bins.xs(farm_code, level="farm"), held_out, ordered)
        if fitted.empty:
            continue
        centres = fitted.index.to_numpy()
        speeds_of = speeds[positions]
        shares[positions] = np.interp(speeds_of, centres, fitted.to_numpy())
        extrapolated[positions] = (speeds_of < centres.min()) | (speeds_of > centres.max())
    shares = np.where(np.isfinite(speeds), shares, np.nan)
    return pd.DataFrame({"capacity_factor": shares, "extrapolated": extrapolated})
