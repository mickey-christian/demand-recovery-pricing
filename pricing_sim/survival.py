"""Demand recovery under the paper's censoring convention.

Estimator (Lemma 4, discrete form):

    E[D | X,P,S,Δ=0] = S + Σ_{t=S}^{Dmax-1} H(t | X,P) / H(S | X,P)

with H(t) = P(D > t).  Under Δ = 1(D ≤ Y) the censored event is D > Y,
so H(S) = P(D > S) is the correct denominator here — no index shift.

Two things the original E0 got wrong and this module fixes:

1. **Integration upper bound.**  The bound is a configured ``demand_max``,
   not ``max(observed sales)``.  Using the observed maximum made the sum
   empty for any test record with S ≥ max(observed), which silently
   returned ``extra = 0`` ("no unmet demand").
2. **Boundary term.**  The sum runs to ``demand_max - 1`` inclusive, so
   the last knot is never dropped and the estimator has no discontinuity
   at the top of the observed range.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

TAILS = ("geometric", "truncate", "hold")


class SurvivalForest:
    """Extremely-randomized survival forest with Nelson–Aalen leaf curves.

    The tree splitter minimises squared error on the observed time
    (``sales``), not a censoring-aware criterion.  That is a documented
    deviation from ``ranger``'s random survival forest — see FIXES.md.
    """

    def __init__(self, n_trees=500, min_leaf=15, seed=0, demand_max=50,
                 tail="truncate"):
        if tail not in TAILS:
            raise ValueError(f"tail must be one of {TAILS}")
        if demand_max < 2:
            raise ValueError("demand_max must be at least 2")
        self.demand_max = int(demand_max)
        self.tail = tail
        self.model = ExtraTreesRegressor(n_estimators=n_trees, min_samples_leaf=min_leaf,
                                         bootstrap=True, max_features=1.0,
                                         random_state=seed, n_jobs=-1)

    def fit(self, observed):
        self.features = observed[["x1", "x2", "price"]].to_numpy(float)
        self.times = observed.sales.to_numpy(int)
        self.events = observed.delta.to_numpy(int)
        self.observed_max = int(self.times.max())
        if self.demand_max <= self.observed_max:
            raise ValueError(
                f"demand_max={self.demand_max} must exceed the largest observed "
                f"sale ({self.observed_max})")
        self.model.fit(self.features, self.times)
        return self

    def _extend(self, curve):
        """Pad a length-(observed_max+1) curve out to demand_max+1."""
        out = np.zeros(self.demand_max + 1, float)
        out[:len(curve)] = curve
        last = curve[-1]
        if self.tail == "truncate" or last <= 0:
            return out
        if self.tail == "hold":
            out[len(curve):] = last
            return out
        # geometric: keep the last estimated one-step survival ratio.
        # 注意：若删失发生在最高格，最后一步风险集极小、hazard=0，r 会等于 1，
        # 几何尾部就退化成 hold（这正是不能用它当默认值的原因）。这里封顶到 0.95。
        prev = curve[-2] if len(curve) > 1 else 0.0
        ratio = float(np.clip(last / prev, 0.0, 0.95)) if prev > 0 else 0.0
        if ratio <= 0:
            return out
        steps = np.arange(0, self.demand_max - len(curve) + 2)
        out[len(curve) - 1:] = last * ratio ** steps
        return out

    def survival(self, features):
        features = np.asarray(features, float)
        output = np.zeros((len(features), self.demand_max + 1), float)
        for tree in self.model.estimators_:
            train_leaf = tree.apply(self.features)
            query_leaf = tree.apply(features)
            unique, inverse = np.unique(train_leaf, return_inverse=True)
            curves = np.empty((len(unique), self.demand_max + 1), float)
            for j in range(len(unique)):
                ix = inverse == j
                counts = np.bincount(self.times[ix], minlength=self.observed_max + 1)
                events = np.bincount(self.times[ix], weights=self.events[ix],
                                     minlength=self.observed_max + 1)
                risk = np.cumsum(counts[::-1])[::-1]
                hazard = np.divide(events, risk, out=np.zeros_like(events), where=risk > 0)
                base = np.exp(-np.cumsum(hazard))
                curves[j] = self._extend(base)
            pos = np.searchsorted(unique, query_leaf)
            output += curves[pos]
        return output / len(self.model.estimators_)


def surrogate_reward(observed, forest, cost, mode="paper"):
    """R = P·S − c·1(Δ=0)·(E[D | D > S] − S)."""
    if mode != "paper":
        raise ValueError("Only the paper convention (Δ = 1(D ≤ Y)) is implemented")
    price = observed.price.to_numpy(float)
    sales = observed.sales.to_numpy(int)
    censored = observed.delta.to_numpy(int) == 0
    reward = price * sales
    if not censored.any():
        return reward, {"censored": 0, "small_denominators": 0,
                        "demand_max": forest.demand_max,
                        "tail": forest.tail, "beyond_support": 0,
                        "mean_estimated_excess": 0.0}

    sf = forest.survival(observed.loc[censored, ["x1", "x2", "price"]].to_numpy())
    s = sales[censored]
    if np.any(s >= forest.demand_max):
        raise ValueError(
            f"{int(np.sum(s >= forest.demand_max))} censored record(s) have sales ≥ "
            f"demand_max={forest.demand_max}; raise demand_max instead of letting the "
            f"recovery collapse to zero")
    rows = np.arange(len(s))
    # tail[i, t] = Σ_{u >= t} H_i(u)，于是 Σ_{t=S}^{Dmax-1} = tail[i, S] − H_i(Dmax)
    tail = np.cumsum(sf[:, ::-1], axis=1)[:, ::-1]
    numer = tail[rows, s] - sf[:, forest.demand_max]
    denom = sf[rows, s]                                  # H(S)
    small = denom < 1e-12
    extra = numer / np.maximum(denom, 1e-6)
    # 超出观测支撑的记录，H(S) 由尾部约定外推、不可识别：给 NaN 而不是 0
    in_support = s <= forest.observed_max
    extra = np.where(in_support, np.maximum(extra, 0.0), np.nan)
    beyond = int((~in_support).sum())
    reward = reward.astype(float)
    reward[censored] -= cost * extra
    return reward, {"censored": int(censored.sum()),
                    "small_denominators": int(small.sum()),
                    "demand_max": forest.demand_max,
                    "tail": forest.tail,
                    "observed_max": forest.observed_max,
                    "beyond_support": beyond,
                    "mean_estimated_excess": float(np.nanmean(extra))}
