"""统一的读取入口。组员只通过这里拿数据。

    from data_loader import load_train, load_round, load_groups, load_truth, scenario_ids

    train = load_train("S07", 1)      # 7 列观测，2000 行
    test  = load_round(1)             # sample_id, x1, x2, inventory
    g     = load_groups(1)            # "Low"/"High"，只给评价用

数据由 `pricing_sim/scenarios.py` 按种子确定性生成——同代码、同种子、同结果。
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from pricing_sim.scenarios import (EXPERIMENTS, N_ROUNDS, SCENARIOS, build_round,
                                   group_of)

#: 训练集与测试集允许出现的观测列
OBSERVED_COLUMNS = ("sample_id", "x1", "x2", "price", "inventory", "sales", "delta")
TEST_COLUMNS = ("sample_id", "x1", "x2", "inventory")


@lru_cache(maxsize=32)
def _round(round_id: int):
    if not 1 <= int(round_id) <= N_ROUNDS:
        raise ValueError(f"round_id 必须在 1..{N_ROUNDS}")
    return build_round(int(round_id))


def scenario_ids(experiment: str | None = None) -> list[str]:
    """给实验名返回场景列表；不给就返回全部 18 个。"""
    if experiment is None:
        return list(SCENARIOS)
    if experiment not in EXPERIMENTS:
        raise KeyError(f"未知实验 {experiment}，可选 {list(EXPERIMENTS)}")
    return list(EXPERIMENTS[experiment])


def load_train(scenario_id: str, round_id: int) -> pd.DataFrame:
    """返回该场景该轮的训练集：7 列观测，2000 行。"""
    if scenario_id not in SCENARIOS:
        raise KeyError(f"未知场景 {scenario_id}")
    obs = _round(round_id)[2][scenario_id]["observed"]
    return pd.DataFrame(obs)[list(OBSERVED_COLUMNS)]


def load_round(round_id: int) -> pd.DataFrame:
    """返回该轮的共享测试集：4 列，2000 行。所有场景共用。"""
    test = _round(round_id)[1]
    return pd.DataFrame({k: test[k] for k in TEST_COLUMNS})


def load_groups(round_id: int) -> np.ndarray:
    """该轮测试集的组别（Low / High）。只给评价用，不要喂给模型。"""
    return np.asarray(_round(round_id)[1]["group"])


def load_train_groups(scenario_id: str, round_id: int) -> np.ndarray:
    obs = _round(round_id)[2][scenario_id]["observed"]
    return group_of(obs["x1"], obs["x2"])


def load_truth(scenario_id: str, round_id: int) -> pd.DataFrame:
    """真值表。只给评价与诊断用，**不得进入模型**。"""
    tr = _round(round_id)[2][scenario_id]["truth"]
    return pd.DataFrame(tr)


def scenario_config(scenario_id: str) -> dict:
    sc = SCENARIOS[scenario_id]
    return {"market": sc.market, "target_low": sc.low, "target_high": sc.high}
