"""决定性实验 A：理想 naive 值多少？

naive 的定义是「把销量当需求」，即 Q_naive(x,y,p) = E[P·min(D,y)]，
不含缺货惩罚（因为它以为没有未满足需求）。

如果把这个 Q 算到**完全正确**（无估计误差），它的最优策略值多少？
    - 若 ≈ 92.5%  → 论文的 naive 就是理想 naive，我们的 95.96% 是被估计误差"救"了
    - 若 ≈ 96%    → 论文 naive 另有原因，定义本身解释不了缺口
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pricing_sim.simulation import generate_dataset, demand_rate
from pricing_sim.pipeline import paired_seeds

CFG = yaml.safe_load(open(ROOT / 'config' / 'dev' / 'baseline.yaml',
                          encoding='utf-8'))
C = CFG['simulation']['stockout_cost']
GRID = np.linspace(0, 1, 1001)


def parts(x1, x2, y, p):
    """返回 (P·min(D,Y), 真实利润) 的期望。x1/x2/y/p 需已广播。"""
    lam = demand_rate(x1, x2, p, CFG)
    sold = np.zeros_like(lam, dtype=float)
    for k in range(1, int(np.max(y)) + 1):
        sold += (y >= k) * poisson.sf(k - 2, lam)
    excess = lam + 1 - sold
    return p * sold, p * sold - C * excess


def policy_values(x1, x2, y, kind):
    """在价格网格上求每行的最优价，并返回其真实利润。"""
    q = np.empty((len(x1), len(GRID)))
    true = np.empty((len(x1), len(GRID)))
    for start in range(0, len(x1), 128):
        sl = slice(start, start + 128)
        surrogate, profit = parts(x1[sl, None], x2[sl, None], y[sl, None], GRID[None, :])
        q[sl] = surrogate if kind == 'naive' else profit
        true[sl] = profit
    best = q.argmax(axis=1)
    rows = np.arange(len(best))
    return GRID[best], true[rows, best], true.max(axis=1)


def main():
    seeds = paired_seeds(CFG['run']['seed'], 20)
    accum = {'oracle': [], 'naive': [], 'profit_naive': []}
    prices = {'naive': [], 'oracle': []}
    for s in seeds:
        test, _ = generate_dataset(CFG, s['test_seed'], CFG['simulation']['n_test'])
        x1, x2, y = (test[k].to_numpy() for k in ('x1', 'x2', 'inventory'))

        p_or, prof_or, _ = policy_values(x1, x2, y, 'profit')
        p_na, prof_na, _ = policy_values(x1, x2, y, 'naive')

        accum['oracle'].append(prof_or.mean())
        accum['naive'].append(prof_na.mean())
        prices['naive'].append(p_na.mean())
        prices['oracle'].append(p_or.mean())

    orc = float(np.mean(accum['oracle']))
    na = float(np.mean(accum['naive']))
    print('=' * 68)
    print('理想策略（Q 精确已知、无估计误差、无有限样本误差）')
    print('=' * 68)
    print(f'  Oracle 策略   利润 {orc:.4f}   均价 {np.mean(prices["oracle"]):.4f}')
    print(f'  理想 naive    利润 {na:.4f}   均价 {np.mean(prices["naive"]):.4f}')
    print(f'  理想 naive 的利润比 = {na / orc * 100:.2f}%')
    print()
    print(f'  对照：论文 naive            92.46%')
    print(f'        我们的 naive（实测）   95.96%')
    print(f'        论文 aware             96.18%')
    print(f'        我们的 aware（实测）   96.57%')
    print()
    print(f'  → 定义本身能解释的缺口 = 100% − {na / orc * 100:.2f}% = {(1 - na / orc) * 100:.2f} pp')
    print(f'    论文的缺口 = 3.72 pp')


if __name__ == '__main__':
    main()
