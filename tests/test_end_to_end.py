"""One shrunken round end to end: three methods, finite metrics, sane ratios."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pricing_sim.pipeline import paired_seeds, run_round

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1]
                         / "config" / "paper.yaml").read_text(encoding="utf-8"))


def tiny_config():
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in CONFIG.items()}
    cfg["simulation"] = dict(cfg["simulation"])
    cfg["algorithm"] = dict(cfg["algorithm"])
    cfg["simulation"].update(n_train=300, n_test=300)
    cfg["algorithm"].update(
        survival_forest_trees=40, survival_min_leaf=20, q_max_iter=40,
        density_epochs=12, policy_epochs=5, q_hidden=[16, 16],
        density_hidden=[16, 16], policy_hidden=[8, 8], density_batch_size=64)
    return cfg


def test_one_round_produces_three_finite_methods():
    cfg = tiny_config()
    seeds = paired_seeds(cfg["run"]["seed"], 2)[0]
    pred, rows, diag = run_round(cfg, seeds, 1)

    assert set(pred.columns) >= {"price_oracle", "price_naive", "price_censoring_aware"}
    assert np.isfinite(pred[[c for c in pred if c.startswith("profit_")]].to_numpy()).all()

    methods = {r["method"] for r in rows}
    assert methods == {"oracle", "naive", "censoring_aware"}
    for r in rows:
        assert np.isfinite(r["performance_ratio"])
        assert 0.5 < r["performance_ratio"] <= 1.0 + 1e-9

    # 价格必须落在 [0, 1]
    for c in ("price_naive", "price_censoring_aware"):
        assert pred[c].between(0, 1).all()

    assert diag["convention"]["n"] == 300
    assert diag["convention_gap"]["n_flipped"] >= 0
    assert "recovery" in diag["censoring_aware"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
