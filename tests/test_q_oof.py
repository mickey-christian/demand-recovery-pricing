"""Q 的折外（out-of-fold）性质必须成立。

曾经的 bug：用「除本折以外的模型」做平均，而那些模型全都训练过这一折的行，
等于样本内预测，把结果系统性抬高。这个测试防止它回来。

判据：折外预测与「全部模型平均」（含见过该行的模型）应当明显不同；
若两者几乎相同，说明又退回样本内了。
"""
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_loader import load_train  # noqa: E402
from pricing_sim.learning import PricingPipeline  # noqa: E402

CONFIG = yaml.safe_load((ROOT / "config" / "paper.yaml").read_text(encoding="utf-8"))


def _tiny_config():
    import copy
    cfg = copy.deepcopy(CONFIG)
    cfg["algorithm"] = dict(cfg["algorithm"])
    cfg["algorithm"].update(q_hidden=[16, 16], q_max_iter=60, density_epochs=8,
                            density_hidden=[16, 16], policy_epochs=2,
                            policy_hidden=[4, 4], policy_restarts=1,
                            survival_forest_trees=40)
    return cfg


def test_q_is_out_of_fold():
    cfg = _tiny_config()
    train = load_train("S03", 1).iloc[:400].reset_index(drop=True)
    model = PricingPipeline(cfg, "censoring_aware", seed=3).fit(train)

    oof = model.q_logged                      # 折外
    full = model.predict_q(train)             # 全部模型平均（含见过该行的）
    gap = float(np.abs(oof - full).mean())
    scale = float(np.abs(model.reward).mean())

    assert gap > 1e-3 * max(scale, 1e-6), (
        f"折外预测与样本内预测几乎相同（差异 {gap:.6g}），"
        "Q 很可能又退回了「用其它折模型平均」的错误做法")
    assert model.diagnostics.get("q_repeats", 0) >= 1


def test_repeats_average_out():
    cfg = _tiny_config()
    cfg["algorithm"]["q_repeats"] = 1
    train = load_train("S03", 1).iloc[:400].reset_index(drop=True)
    one = PricingPipeline(cfg, "censoring_aware", seed=3).fit(train)
    assert one.diagnostics["q_repeats"] == 1


if __name__ == "__main__":
    test_q_is_out_of_fold()
    print("PASS test_q_is_out_of_fold")
    test_repeats_average_out()
    print("PASS test_repeats_average_out")
