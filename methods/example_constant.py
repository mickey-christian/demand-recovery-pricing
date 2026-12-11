"""模板：照着这个写你自己的方法。

复制本文件，改类名、改 name、改 fit 与 predict_price 的逻辑，就完成了。
不需要动共享层的任何文件。

跑起来（用 E0 的数据验证你的方法能跑通）：

    from data import load_round          # 共享层提供，见 docs/协作契约.md
    from pricing_sim.api import run_method, to_submission
    from methods.my_method import MyMethod

    train, test = load_round(1)
    price = run_method(MyMethod(), train, test, config, seed=0)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pricing_sim.api import PricingMethod


class ConstantPrice(PricingMethod):
    """最简单的合法方法：所有商品定同一个价。

    它的用途不是拿分，是**验证你的提交链路是通的**：
    如果你的 ConstantPrice 能跑出合法结果，说明数据读取、接口、结果格式都没问题，
    接下来只要替换成你自己的逻辑即可。
    """

    name = "constant_0p7"

    def __init__(self, price: float = 0.7):
        self.price = float(price)

    def fit(self, train: pd.DataFrame, config: dict, seed: int) -> "ConstantPrice":
        # 这里只能读 train 的 7 列。想学东西就学在这里。
        return self

    def predict_price(self, test: pd.DataFrame) -> np.ndarray:
        return np.full(len(test), self.price)
