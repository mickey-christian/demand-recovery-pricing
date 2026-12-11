"""方法 D：Censored Poisson（截断泊松回归）。

思路
----
1. **恢复**：假设 `D = 1 + Poisson(λ)`，且
       λ = a + b₁·X₁² + b₂·X₂² + b₃·P
   用**截断似然**拟合：
       Δ=1（观测到 D=S） → log P(Z = S−1)
       Δ=0（只知 D>Y）    → log P(Z ≥ Y)   = log sf(Y−1)
2. **定价**：用拟合出的 λ 直接算模型隐含的期望利润
       Q(x,y,p) = p·E[min(D,y)] − c·E[(D−y)⁺]
   在 [0,1] 的网格上取 argmax。

它在 Poisson 数据上是**正确设定**的（λ 恰好是线性的），
在负二项数据上是**错误设定**的——这正是 E4.2 要检验的东西。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from pricing_sim.api import PricingMethod

GRID = np.round(np.linspace(0.0, 1.0, 1001), 3)


class CensoredPoisson(PricingMethod):
    name = "censored_poisson"

    def __init__(self, stockout_cost: float | None = None, grid: np.ndarray | None = None):
        # None 表示使用 fit 时传入的 config 里的 stockout_cost——必须与评价口径一致
        self.cost = None if stockout_cost is None else float(stockout_cost)
        self.grid = GRID if grid is None else np.asarray(grid, float)
        self.theta = np.array([2.0, 0.5, 0.5, -2.0])

    # ---------- 内部 ----------
    @staticmethod
    def _design(x1, x2, price) -> np.ndarray:
        return np.column_stack([np.ones_like(x1), np.asarray(x1) ** 2,
                                np.asarray(x2) ** 2, np.asarray(price)])

    def _lam(self, X: np.ndarray) -> np.ndarray:
        return np.maximum(X @ self.theta, 1e-9)

    # ---------- 接口 ----------
    def fit(self, train: pd.DataFrame, config: dict, seed: int) -> "CensoredPoisson":
        if self.cost is None:
            self.cost = float(config["simulation"]["stockout_cost"])
        x1 = train.x1.to_numpy(float)
        x2 = train.x2.to_numpy(float)
        price = train.price.to_numpy(float)
        sales = train.sales.to_numpy(float)
        inventory = train.inventory.to_numpy(float)
        delta = train.delta.to_numpy(float)
        X = self._design(x1, x2, price)

        def negative_log_likelihood(theta: np.ndarray) -> float:
            lam = X @ theta
            if lam.min() <= 1e-8:
                return 1e10
            z = sales - 1.0
            ll = np.where(delta > 0.5,
                          poisson.logpmf(z, lam),
                          poisson.logsf(inventory - 1.0, lam))
            value = -float(ll.sum())
            return value if np.isfinite(value) else 1e10

        result = minimize(
            negative_log_likelihood, self.theta, method="L-BFGS-B",
            bounds=[(0.5, 20.0), (-5.0, 5.0), (-5.0, 5.0), (-20.0, -0.05)],
            options={"maxiter": 400})
        if np.isfinite(result.fun):
            self.theta = result.x
        return self

    def predict_price(self, test: pd.DataFrame) -> np.ndarray:
        x1 = test.x1.to_numpy(float)
        x2 = test.x2.to_numpy(float)
        inventory = test.inventory.to_numpy(int)
        n = len(test)
        # λ 随价格变化：(n, G)
        lam = np.maximum(
            self.theta[0] + self.theta[1] * x1[:, None] ** 2
            + self.theta[2] * x2[:, None] ** 2 + self.theta[3] * self.grid[None, :],
            1e-9)

        # E[min(D, y)] = Σ_{j=0}^{y-1} P(Z ≥ j)
        expected_min = np.zeros_like(lam)
        for j in range(int(inventory.max())):
            expected_min += np.where(inventory[:, None] > j, poisson.sf(j, lam), 0.0)

        expected_short = (lam + 1.0) - expected_min
        profit = self.grid[None, :] * expected_min - self.cost * expected_short
        best = profit.argmax(axis=1)
        return self.grid[best]
