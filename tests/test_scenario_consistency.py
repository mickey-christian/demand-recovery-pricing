"""场景数据层与 E0 的 DGP 必须一致。

E0 走 `simulation.generate_dataset`（读 config），E1–E5 走 `scenarios.build_round`
（DGP 系数写死在代码里）。如果 config 里的系数被改而 scenarios 没跟上，
两条线的数据就会悄悄分叉——这个测试就是防止那件事。

另外校验库存校准是否命中目标截断率。
"""
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pricing_sim.scenarios import SCENARIOS, calibrate, group_of, hit_rate  # noqa: E402
from pricing_sim.simulation import demand_rate as e0_demand_rate  # noqa: E402
from pricing_sim import scenarios as sc  # noqa: E402

CONFIG = yaml.safe_load((ROOT / "config" / "paper.yaml").read_text(encoding="utf-8"))


def test_demand_rate_matches_e0():
    rng = np.random.default_rng(0)
    x1, x2 = rng.random(500), rng.random(500)
    price = rng.random(500)
    expected = e0_demand_rate(x1, x2, price, CONFIG)
    actual = sc.demand_rate(x1, x2, price)
    assert np.allclose(actual, expected, atol=1e-9), (
        "scenarios.demand_rate 与 simulation.demand_rate 不一致："
        "config 的 DGP 系数被改过，但 scenarios.py 里还是写死的旧值")


def test_group_split_is_balanced():
    x = np.random.default_rng(1).random((2000, 2))
    groups = group_of(x[:, 0], x[:, 1])
    counts = {g: int((groups == g).sum()) for g in ("Low", "High")}
    share = counts["Low"] / len(groups)
    assert 0.35 < share < 0.65, f"组别人数失衡: {counts}"


def test_calibration_hits_target():
    for sid in ("S01", "S03", "S05"):
        scenario = SCENARIOS[sid]
        for label, target in (("Low", scenario.low), ("High", scenario.high)):
            mu = calibrate(scenario.market, label, target / 100)
            achieved = 100 * hit_rate(mu, scenario.market, label)
            assert abs(achieved - target) < 1.0, (
                f"{sid}/{label}: 目标 {target}%，模型命中 {achieved:.2f}%")


def test_scenario_table_covers_all_experiments():
    from pricing_sim.scenarios import EXPERIMENTS
    for name, scenarios in EXPERIMENTS.items():
        for sid in scenarios:
            assert sid in SCENARIOS, f"{name} 引用了不存在的场景 {sid}"


if __name__ == "__main__":
    test_demand_rate_matches_e0()
    print("PASS test_demand_rate_matches_e0")
    test_group_split_is_balanced()
    print("PASS test_group_split_is_balanced")
    test_calibration_hits_target()
    print("PASS test_calibration_hits_target")
    test_scenario_table_covers_all_experiments()
    print("PASS test_scenario_table_covers_all_experiments")
