"""Demand recovery: exact under a known H, and well defined at the edges."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pricing_sim.survival import SurvivalForest, surrogate_reward


class KnownSurvival:
    """Supplies H(t) = P(1 + Poisson(lam) > t) directly, no fitting."""

    def __init__(self, lam, demand_max=400, tail="truncate"):
        self.lam, self.demand_max, self.tail = lam, demand_max, tail
        self.observed_max = demand_max          # 曲线在整段上都可识别
        t = np.arange(demand_max + 1)
        self.curve = poisson.sf(t - 1, lam)

    def survival(self, features):
        return np.tile(self.curve, (len(features), 1))


def _recovered(forest, lam, y, price=0.5):
    rows = pd.DataFrame({"x1": [0.4], "x2": [0.5], "price": [price],
                         "sales": [y], "delta": [0]})
    reward, _ = surrogate_reward(rows, forest, cost=1.0)
    return y + (price * y - reward[0])


def _truth(lam, y):
    """E[D | D > y] by direct enumeration."""
    z = np.arange(0, 60000)
    pz = poisson.pmf(z, lam)
    D = 1 + z
    m = D > y
    return float((D[m] * pz[m]).sum() / pz[m].sum())


def test_recovery_matches_the_strict_conditional():
    # 论文口径下 Δ=0 ⇔ D > Y，所以恢复值必须等于 E[D|D>Y] = 3.3922，
    # 而不是弱条件 E[D|D≥Y] = 2.5820。
    value = _recovered(KnownSurvival(1.0), 1.0, 2)
    assert np.isclose(value, 3.3922111912, rtol=1e-9)
    assert not np.isclose(value, 2.5819767069, rtol=1e-4)


def test_recovery_matches_enumeration_across_parameters():
    for lam in (1.5, 3.0, 5.0):
        forest = KnownSurvival(lam)
        for y in (1, 3, 5, 8):
            assert np.isclose(_recovered(forest, lam, y), _truth(lam, y), rtol=1e-9)


def test_no_collapse_and_monotone_recovery_near_the_top():
    forest = KnownSurvival(3.0)
    values = [_recovered(forest, 3.0, s) for s in (7, 8, 9, 12)]
    assert all(v > 0 for v in values)
    assert np.all(np.diff(values) > 0), values
    assert np.allclose(values, [_truth(3.0, s) for s in (7, 8, 9, 12)], rtol=1e-9)


def test_records_beyond_demand_max_raise_instead_of_returning_zero():
    forest = KnownSurvival(3.0, demand_max=10)
    rows = pd.DataFrame({"x1": [0.4], "x2": [0.5], "price": [0.5],
                         "sales": [10], "delta": [0]})
    with pytest.raises(ValueError, match="demand_max"):
        surrogate_reward(rows, forest, cost=1.0)


def test_fallback_tails_are_finite_and_ordered():
    """truncate ≤ geometric ≤ hold on the estimated excess."""
    def excess(tail):
        forest = SurvivalForest(n_trees=12, min_leaf=30, seed=1,
                                demand_max=40, tail=tail)
        rng = np.random.default_rng(0)
        n = 600
        x = rng.random((n, 2))
        price = rng.normal(0.5, 0.5, n)
        price = np.clip(price, 0.01, 0.99)
        lam = 5 + x[:, 0] ** 2 + x[:, 1] ** 2 - 5 * price
        d = 1 + rng.poisson(lam)
        y = np.maximum(np.floor(rng.normal(6, np.sqrt(2), n)), 0)
        observed = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "price": price,
                                 "inventory": y, "sales": np.minimum(d, y),
                                 "delta": (d <= y).astype(int)})
        forest.fit(observed)
        _, info = surrogate_reward(observed, forest, 1.0)
        return info["mean_estimated_excess"], np.isfinite(info["mean_estimated_excess"])

    truncate, f1 = excess("truncate")
    geometric, f2 = excess("geometric")
    hold, f3 = excess("hold")
    assert all([f1, f2, f3])
    assert truncate <= geometric <= hold, (truncate, geometric, hold)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
