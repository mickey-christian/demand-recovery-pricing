"""One-round orchestration for the E0 baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .diagnostics import audit, convention_gap
from .evaluation import evaluate_prices, per_run_metrics, summarize
from .learning import OraclePricing, PricingPipeline
from .simulation import conditional_censored_demand, generate_dataset


def paired_seeds(master_seed: int, n_rounds: int) -> list[dict]:
    root = np.random.SeedSequence(master_seed)
    out = []
    for pair in root.spawn(n_rounds):
        train_seed, test_seed, fit_seed = (int(s.generate_state(1)[0]) for s in pair.spawn(3))
        out.append({"train_seed": train_seed, "test_seed": test_seed, "fit_seed": fit_seed})
    return out


def run_round(config: dict, seeds: dict, round_id: int):
    """Fit naïve + censoring-aware on one train set, score both on one test set."""
    sim = config["simulation"]
    train, _ = generate_dataset(config, seeds["train_seed"], sim["n_train"])
    test, _ = generate_dataset(config, seeds["test_seed"], sim["n_test"])

    oracle = OraclePricing(config).fit(train)
    naive = PricingPipeline(config, "naive", seeds["fit_seed"]).fit(train)
    aware = PricingPipeline(config, "censoring_aware", seeds["fit_seed"]).fit(
        train, density_cache=naive.density_cache)

    x1, x2, inventory = (test[k].to_numpy() for k in ("x1", "x2", "inventory"))
    pred = evaluate_prices(test, {
        "oracle": oracle.predict_price(x1, x2, inventory),
        "naive": naive.predict_price(x1, x2, inventory),
        "censoring_aware": aware.predict_price(x1, x2, inventory),
    }, config, round_id)

    rows = per_run_metrics(pred, round_id)

    # 需求恢复诊断：把学习侧的估计与真实的 E[D|D>S] 对比
    censored = test.delta.to_numpy() == 0
    truth_c = conditional_censored_demand(
        test.x1.to_numpy()[censored], test.x2.to_numpy()[censored],
        test.inventory.to_numpy()[censored], test.price.to_numpy()[censored], config)
    recovery = {}
    for name, model in (("naive", naive), ("censoring_aware", aware)):
        est = np.asarray(model.predict_censored_demand(test), float)
        err = est - truth_c
        finite = np.isfinite(err)
        recovery[name] = {"n": int(censored.sum()),
                          "n_identified": int(finite.sum()),
                          "mae": float(np.abs(err[finite]).mean()),
                          "bias": float(err[finite].mean())}

    diag = {
        "round_id": round_id,
        "seeds": seeds,
        "convention": audit(train),
        "convention_gap": convention_gap(train),
        "demand_recovery": recovery,
        "naive": naive.diagnostics,
        "censoring_aware": aware.diagnostics,
    }
    return pred, rows, diag


def collect(config: dict, rounds: int, progress=None):
    seeds = paired_seeds(config["run"]["seed"], rounds)
    predictions, metrics, diagnostics = [], [], []
    for i, s in enumerate(seeds, start=1):
        pred, rows, diag = run_round(config, s, i)
        predictions.append(pred)
        metrics.extend(rows)
        diagnostics.append(diag)
        if progress:
            progress(i, rounds, rows)
    return (pd.concat(predictions, ignore_index=True),
            pd.DataFrame(metrics), diagnostics, seeds)


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    return summarize(metrics)
