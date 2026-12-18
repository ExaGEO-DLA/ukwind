"""Checks of the logic the power-model scores rest on: the fitted curves never learn from the
month they are scored on, and the CRPS formulas agree with each other.

Run: python tests/test_energy.py   (or python -m pytest tests, where pytest is installed)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ukwind.energy import fitted, quantile_models
from ukwind.energy.forecast_quantiles_summary import mixture_crps
from ukwind.validation import ensemble


MONTHS = range(1, 7)
SPEED_BINS = range(41)
HALF_HOURS_PER_BIN = 30
SCORED_MONTH = 4
# Between two bin centres, so the curve is interpolated
SPEED_M_S = 7.3


def _bins(changed: tuple[int, ...] = ()) -> pd.DataFrame:
    """`fitted.training_bins` of one farm with the same curve every month, but half the output
    in the months `changed`.
    """
    index = pd.MultiIndex.from_product(
        [["farm"], MONTHS, SPEED_BINS], names=["farm", "month", "speed_bin"],
    )
    speed = index.get_level_values("speed_bin").to_numpy() * fitted.SPEED_BIN_M_S
    month = index.get_level_values("month").to_numpy()
    capacity_factor = np.clip((speed / 12) ** 3, 0, 1)
    capacity_factor = np.where(np.isin(month, changed), capacity_factor / 2, capacity_factor)
    return pd.DataFrame(
        {"cf_sum": capacity_factor * HALF_HOURS_PER_BIN, "half_hours": HALF_HOURS_PER_BIN},
        index=index,
    )


def _scored(bins: pd.DataFrame, ordered: bool) -> float:
    """The capacity factor of one half hour of `SCORED_MONTH` on the farm's fitted curve."""
    on_curve = fitted.capacity_factor(
        bins, pd.Series(["farm"]), pd.Series([SCORED_MONTH]), pd.Series([SPEED_M_S]),
        ordered=ordered,
    )
    return on_curve.capacity_factor.iloc[0]


def test_fitted_curves_do_not_learn_from_the_scored_month() -> None:
    unchanged = _bins()
    # Months before: the scored month and later ones are not seen, the month before is
    later = _bins(changed=(SCORED_MONTH, SCORED_MONTH + 1))
    assert _scored(later, ordered=True) == _scored(unchanged, ordered=True)
    earlier = _bins(changed=(SCORED_MONTH - 1,))
    assert _scored(earlier, ordered=True) != _scored(unchanged, ordered=True)
    # Month held out: the scored month is not seen, any other is
    same_month = _bins(changed=(SCORED_MONTH,))
    assert _scored(same_month, ordered=False) == _scored(unchanged, ordered=False)
    next_month = _bins(changed=(SCORED_MONTH + 1,))
    assert _scored(next_month, ordered=False) != _scored(unchanged, ordered=False)


def test_crps_formulas_agree() -> None:
    rng = np.random.default_rng(0)
    cases, members, levels = 50, 10, quantile_models.QUANTILE_COUNT
    observed = rng.random(cases)
    quantiles = np.sort(rng.random((cases, levels)), axis=1)
    # Every quantile at one value: the CRPS is the absolute error
    point = np.repeat(observed[:, None] + 0.1, levels, axis=1)
    assert np.allclose(quantile_models.quantile_crps(point, observed), 0.1)
    # 20 equally likely values: the quantile scores and the pairwise formula agree
    pairwise = mixture_crps(quantiles[:, None, :], observed)
    assert np.allclose(quantile_models.quantile_crps(quantiles, observed), pairwise)
    # Members of one value each: the mixture's fair CRPS is the ensemble's
    values = rng.random((cases, members))
    mixture = mixture_crps(values[:, :, None], observed)
    assert np.allclose(mixture, ensemble.fair_crps(values, observed))


if __name__ == "__main__":
    test_fitted_curves_do_not_learn_from_the_scored_month()
    test_crps_formulas_agree()
    print("ok")
