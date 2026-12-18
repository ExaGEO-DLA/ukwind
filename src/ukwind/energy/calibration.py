"""Member-by-member calibration of the fleet power ensembles, to tell what calibration can fix
from what it cannot.

Each member m of a case becomes a + b·mean + c·(m − mean), with `mean` the ensemble mean
(Van Schaeybroeck and Vannitsem 2015, member-by-member post-processing): a and b correct the
bias and the response of the mean, c the spread, and the result is still an ensemble, so the
fair CRPS, the bootstrap and the PIT of `ukwind.validation.ensemble` score it unchanged.
Calibrated capacity factors are clipped to [0, 1].

Parameters are fitted per system and forecast day (leads +6 to +24 h, +30 to +48 h, ...) by
minimising the mean fair CRPS. Start dates 2 days apart share weather (a 5-day forecast
overlaps the next two), so they are held out in blocks of consecutive dates: the parameters
for a block are fitted on the other blocks only, and no case is calibrated with its own
weather or its neighbours'.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ukwind.validation import ensemble


FOLDS = 8
HOURS_PER_DAY = 24
# a, b, c of the identity: the raw ensemble, where the fit starts
IDENTITY = np.array([0.0, 1.0, 1.0])


def member_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith("m") and c[1:].isdigit()]


def forecast_day(lead_h: pd.Series) -> np.ndarray:
    """1 for leads +6 to +24 h, 2 for +30 to +48 h, ..."""
    return np.ceil(lead_h.to_numpy() / HOURS_PER_DAY).astype(int)


def apply(params: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Calibrated (cases, members) capacity factors, NaN members kept NaN."""
    a, b, c = params
    mean = np.nanmean(values, axis=1, keepdims=True)
    return np.clip(a + b * mean + c * (values - mean), 0.0, 1.0)


def _mean_crps(params: np.ndarray, values: np.ndarray, observed: np.ndarray) -> float:
    return float(ensemble.fair_crps(apply(params, values), observed).mean())


def fit(values: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """a, b, c that minimise the mean fair CRPS of `values` (cases, members) against `observed`."""
    result = minimize(
        _mean_crps, IDENTITY, args=(values, observed), method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 2000},
    )
    return result.x


def date_blocks(init_times: pd.Series, folds: int = FOLDS) -> np.ndarray:
    """The fold of each row: the start dates in time order, cut into `folds` contiguous blocks."""
    dates = np.sort(init_times.unique())
    block_of_date = pd.Series(np.arange(len(dates)) * folds // len(dates), index=dates)
    return init_times.map(block_of_date).to_numpy()


def calibrated(members: pd.DataFrame, folds: int = FOLDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`members` (`forecast_summary.fleet_members`) with every ensemble calibrated out of block,
    and the fitted parameters (one row per system, forecast day and fold). The one-member
    reference is left as it is.
    """
    columns = member_columns(members)
    out = members.copy()
    # The members are float32; calibrated values are written back as float64
    out[columns] = out[columns].astype("float64")
    days = forecast_day(members.lead_h)
    blocks = date_blocks(members.init_time, folds)
    rows = []
    for system in members.system.unique():
        is_system = (members.system == system).to_numpy()
        values_all = members[columns].to_numpy()
        if np.isfinite(values_all[is_system]).sum(axis=1).max() < 2:
            continue
        for day in np.unique(days):
            for block in range(folds):
                train = is_system & (days == day) & (blocks != block)
                test = is_system & (days == day) & (blocks == block)
                if not test.any():
                    continue
                train_values = values_all[train][:, np.isfinite(values_all[train]).any(axis=0)]
                params = fit(train_values, members.obs_speed_m_s.to_numpy()[train])
                out.loc[test, columns] = apply(params, values_all[test])
                rows.append({"system": system, "day": day, "block": block, "a": params[0],
                             "b": params[1], "c": params[2]})
    return out, pd.DataFrame(rows)
