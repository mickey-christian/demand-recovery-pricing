"""The censoring convention is Δ = 1(D ≤ Y), and that has a measurable price."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pricing_sim.diagnostics import audit, convention_gap, honest_delta
from pricing_sim.simulation import generate_dataset

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1]
                         / "config" / "paper.yaml").read_text(encoding="utf-8"))


def test_delta_is_one_when_demand_is_at_most_inventory():
    observed, truth = generate_dataset(CONFIG, 11, 2000)
    assert np.array_equal(observed.delta.to_numpy(),
                          (truth.true_demand <= truth.inventory).to_numpy().astype(int))
    # sales 仍然必须是 min(D, Y)
    assert np.array_equal(observed.sales.to_numpy(),
                          np.minimum(truth.true_demand, truth.inventory))


def test_ties_are_labelled_observed_and_that_needs_oracle_knowledge():
    observed, truth = generate_dataset(CONFIG, 12, 4000)
    info = audit(observed)
    true_ties = int((truth.true_demand == truth.inventory).sum())
    assert true_ties > 0
    # 每一条真实同值都被标成「已观测」——真实企业无法区分同值与缺货
    assert info["n_ties_revealed"] == true_ties
    assert 0.0 < info["share_of_sold_out_revealed"] < 1.0


def test_the_two_conventions_differ_on_a_measurable_share():
    observed, _ = generate_dataset(CONFIG, 13, 4000)
    gap = convention_gap(observed)
    assert gap["n_flipped"] > 0
    assert gap["paper_censoring_rate"] < gap["honest_censoring_rate"]
    assert np.all(honest_delta(observed) <= observed.delta.to_numpy())


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
