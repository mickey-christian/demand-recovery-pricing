from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson, truncnorm

OBSERVED_COLUMNS = ["sample_id", "x1", "x2", "price", "inventory", "sales", "delta"]


def demand_rate(x1, x2, price, config):
    c = config["simulation"]
    return np.maximum(2.5 + np.asarray(x1)**2 + np.asarray(x2)**2
                      - c["price_sensitivity"] * (np.asarray(price) - 0.5), 0.0)



def _inventory(n, mean, std, rng):
    result = np.floor(rng.normal(mean, std, size=n)).astype(int)
    bad = result < 0
    while bad.any():
        result[bad] = np.floor(rng.normal(mean, std, size=bad.sum())).astype(int)
        bad = result < 0
    return result


def generate_dataset(config, seed, n=None):
    c = config["simulation"]
    n = int(n if n is not None else c["n_train"])
    streams = np.random.SeedSequence(seed).spawn(4)
    rx, rp, rd, ry = [np.random.default_rng(s) for s in streams]
    x = rx.uniform(0, 1, size=(n, 2))
    low = (c["price_min"] - c["historical_price_mean"]) / c["historical_price_std"]
    high = (c["price_max"] - c["historical_price_mean"]) / c["historical_price_std"]
    p = truncnorm.rvs(low, high, loc=c["historical_price_mean"],
                      scale=c["historical_price_std"], size=n, random_state=rp)
    rate = demand_rate(x[:, 0], x[:, 1], p, config)
    d = rd.poisson(rate) + 1
    y = _inventory(n, c["inventory_mean"], np.sqrt(c["inventory_variance"]), ry)
    s = np.minimum(d, y)
    # 论文 §3.1.2 口径：Δ = 1(D ≤ Y)。
    # 同值 D = Y 记为「需求已完整观测」，因此 Δ = 0 ⇔ D > Y。
    # 注意：这条口径需要知道同值记录的真实 D，见 diagnostics.py 的审计。
    delta = (d <= y).astype(int)
    observed = pd.DataFrame({"sample_id": np.arange(n), "x1": x[:, 0], "x2": x[:, 1],
                             "price": p, "inventory": y, "sales": s, "delta": delta})
    truth = observed.copy()
    truth["true_demand"] = d
    truth["demand_rate"] = rate
    truth["unmet_demand"] = np.maximum(d-y, 0)
    truth["true_profit"] = p*s-c["stockout_cost"]*truth["unmet_demand"]
    return observed, truth


def expected_profit(x1, x2, inventory, price, config):
    x1, x2, y, p = np.broadcast_arrays(x1, x2, inventory, price)
    lam = demand_rate(x1, x2, p, config)
    sold = np.zeros_like(lam, dtype=float)
    for k in range(1, int(np.max(y)) + 1):
        sold += (y >= k) * poisson.sf(k-2, lam)
    excess = lam + 1 - sold
    return p*sold - config["simulation"]["stockout_cost"]*excess


def conditional_censored_demand(x1, x2, inventory, price, config):
    """True E[D | X,P,D > Y] — the recovery target under Δ = 1(D ≤ Y).

    D = 1 + Z with Z ~ Poisson(λ);  D > Y  ⇔  Z ≥ Y.
    """
    lam = demand_rate(np.asarray(x1, float), np.asarray(x2, float),
                      np.asarray(price, float), config)
    y = np.asarray(inventory, float)
    # P(Z ≥ Y) = P(Z > Y-1)
    tail = poisson.sf(y - 1, lam)
    # E[Z·1(Z ≥ Y)] = λ·P(W ≥ Y-1) = λ·P(W > Y-2)
    first = lam * poisson.sf(y - 2, lam)
    if np.any(tail <= 0):
        raise ValueError("The censored event has zero probability at this input")
    return 1 + first / tail


def data_statistics(truth):
    fields = ["x1", "x2", "price", "inventory", "true_demand", "sales"]
    return {"n": len(truth), "distributions": {
        key: {"mean": float(truth[key].mean()), "std": float(truth[key].std()),
              "min": float(truth[key].min()), "max": float(truth[key].max())}
        for key in fields}, "stockout_rate": float((truth.true_demand >= truth.inventory).mean()),
        "censoring_indicator_rate": float((truth.delta == 0).mean()),
        "tie_rate": float((truth.true_demand == truth.inventory).mean()),
        "unmet_demand_rate": float((truth.unmet_demand > 0).mean()),
        "mean_unmet_demand": float(truth.unmet_demand.mean())}
