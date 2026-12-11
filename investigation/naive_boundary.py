"""决定性实验 B：naive 目标的最优价在库存上是不连续的。

Q_naive(x,y,p) = p·E[min(D,y)]，不含缺货惩罚。
对库存很小的商品，它几乎线性递增 → 最优价落在边界 p=1；
对库存大的商品，它有内部最优。
真实的 Q 到处都有内部最优（因为惩罚项惩罚 p→1）。

如果成立，naive 的最优策略就是一个"阶跃函数"，平滑的策略网络很难拟合，
优化过程更容易塌到某个常数价 —— 这正是逐轮波动的来源。
"""
import sys
from pathlib import Path
import numpy as np
import yaml
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pricing_sim.simulation import demand_rate

CFG = yaml.safe_load(open(ROOT / 'config' / 'dev' / 'baseline.yaml',
                          encoding='utf-8'))
C = CFG['simulation']['stockout_cost']
GRID = np.linspace(0, 0.999, 1000)


def sold_and_excess(lam, y, p):
    sold = np.zeros_like(lam, dtype=float)
    for k in range(1, int(np.max(y)) + 1):
        sold += (y >= k) * poisson.sf(k - 2, lam)
    return sold, lam + 1 - sold


def opt_prices(x1, x2):
    rows = []
    for y in range(1, 15):
        lam = demand_rate(x1, x2, GRID, CFG)
        sold, excess = sold_and_excess(lam, np.full_like(lam, y), GRID)
        q_naive = GRID * sold
        q_true = GRID * sold - C * excess
        rows.append({
            'y': y,
            'E[D|y 边上]': float(1 + demand_rate(x1, x2, 0.5, CFG)),
            'p_naive': float(GRID[q_naive.argmax()]),
            'p_true': float(GRID[q_true.argmax()]),
            'V_naive_at_opt': float(q_naive.max() / q_true.max()),
            '线性度': float(q_naive[-1] / q_naive.max()),
        })
    return rows


def main():
    print('固定特征，看最优价怎么随库存变化（λ 在中位价格下约为常数）')
    print()
    print(f"{'x1=x2':>7}{'y':>4}{'p_naive*':>10}{'p_true*':>9}{'差距':>8}{'Q_naive(1)/max':>16}")
    print('-' * 62)
    for (x1, x2) in ((0.5, 0.5), (0.85, 0.9), (0.1, 0.15)):
        for r in opt_prices(x1, x2):
            print(f'{x1:>4.2f}/{x2:<4.2f}{r["y"]:>5}{r["p_naive"]:>10.3f}{r["p_true"]:>9.3f}'
                  f'{r["p_naive"] - r["p_true"]:>+8.3f}{r["线性度"]:>16.3f}')
        print()

    print('解读：')
    print('  p_naive* = 1.000 表示最优价落在边界（越大越好）')
    print('  Q_naive(1)/max ≈ 1 表示这条 Q 在价格上几乎是单调的，没有内部最优')


if __name__ == '__main__':
    main()
