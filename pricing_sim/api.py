"""组内统一的模型接口。

每个人写自己的方法时，只需要实现这一个类。评价、数据读取、口径检查都由共享层负责。

    from pricing_sim.api import PricingMethod

    class MyMethod(PricingMethod):
        name = "my_method"

        def fit(self, train, config, seed):
            ...
            return self

        def predict_price(self, test):
            return np.full(len(test), 0.5)

然后把类交给 `pricing_sim.api.run_method`，或者直接交 predictions CSV。
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

#: 训练集必须有且只能有的列
TRAIN_COLUMNS = ("sample_id", "x1", "x2", "price", "inventory", "sales", "delta")
#: 测试集必须有的列（可以有别的观测列，例如 E0 测试集带历史价格）
TEST_REQUIRED = ("sample_id", "x1", "x2", "inventory")
#: 任何一侧出现这些列都直接拒绝：它们是真值，只能在评价阶段用
TRUTH_COLUMNS = ("true_demand", "demand_rate", "unmet_demand", "true_profit", "group")

#: 结果 CSV 的列（顺序固定）
SUBMISSION_COLUMNS = ("scenario_id", "round_id", "method", "sample_id", "price")


@runtime_checkable
class PricingMethod(Protocol):
    """定价方法的统一接口。

    fit 只能读 `TRAIN_COLUMNS` 这 7 列。读到 `true_demand` 等真值列，
    `check_inputs` 会直接抛错——这是训练红线，不是建议。
    """

    name: str

    def fit(self, train: pd.DataFrame, config: dict, seed: int) -> "PricingMethod":
        ...

    def predict_price(self, test: pd.DataFrame) -> np.ndarray:
        ...


def check_inputs(train: pd.DataFrame | None = None,
                 test: pd.DataFrame | None = None) -> None:
    """在调用你的方法之前由共享层执行。任何越界直接抛错。"""
    for name, frame in (("训练集", train), ("测试集", test)):
        if frame is None:
            continue
        leaked = [c for c in TRUTH_COLUMNS if c in frame.columns]
        if leaked:
            raise ValueError(
                f"{name}出现真值列 {leaked}。真值只能在评价阶段使用，"
                "进入模型即为泄漏。")

    if train is not None:
        missing = set(TRAIN_COLUMNS) - set(train.columns)
        extra = set(train.columns) - set(TRAIN_COLUMNS)
        if missing:
            raise ValueError(f"训练集缺少列: {sorted(missing)}")
        if extra:
            raise ValueError(
                f"训练集出现多余列 {sorted(extra)}。训练只允许读 7 列观测。")

    if test is not None:
        missing = set(TEST_REQUIRED) - set(test.columns)
        if missing:
            raise ValueError(f"测试集缺少列: {sorted(missing)}")


def check_prices(prices, n: int) -> np.ndarray:
    """价格必须是一维、长度 n、有限、落在 [0,1]。"""
    p = np.asarray(prices, dtype=float).ravel()
    if p.shape != (n,):
        raise ValueError(f"价格长度应为 {n}，实际 {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("价格里出现 NaN 或 inf")
    if p.min() < 0 or p.max() > 1:
        raise ValueError(f"价格越界: min={p.min():.4f} max={p.max():.4f}，应在 [0,1]")
    return p


def run_method(method: PricingMethod, train: pd.DataFrame, test: pd.DataFrame,
               config: dict, seed: int) -> np.ndarray:
    """共享层调用你的方法的唯一入口：检查输入 → fit → 检查输出。"""
    check_inputs(train=train, test=test)
    method.fit(train, config, seed)
    return check_prices(method.predict_price(test), len(test))


def to_submission(scenario_id: str, round_id: int, method: str,
                  sample_id, price) -> pd.DataFrame:
    """把一批预测转成统一的结果格式。"""
    return pd.DataFrame({
        "scenario_id": scenario_id,
        "round_id": int(round_id),
        "method": method,
        "sample_id": np.asarray(sample_id),
        "price": np.asarray(price, dtype=float),
    })[list(SUBMISSION_COLUMNS)]
