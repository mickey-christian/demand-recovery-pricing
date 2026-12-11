"""决定性实验 C：Q 估计误差本身，对定价造成多大损失？

绕开策略网络（它是噪声大户），直接看：
    用 naive 目标（P·S）拟合出的 Q，它的 argmax 价格值多少？
    用 aware 目标（R̂） 拟合出的 Q，它的 argmax 价格值多少？

这隔离出"估计 Q"这一步的系统性损失，不掺策略优化的运气。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pricing_sim.simulation import demand_rate, generate_dataset
from pricing_sim.survival import SurvivalForest, surrogate_reward
from pricing_sim.pipeline import paired_seeds

from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold

CFG = yaml.safe_load((ROOT / 'config' / 'dev' / 'baseline.yaml').read_text(encoding='utf-8'))
A = CFG['algorithm']
C = CFG['simulation']['stockout_cost']
GRID = np.linspace(0, 1, 201)
OUT = Path(__file__).resolve().parent / 'results'


def state(df):
    return np.column_stack([df.x1, df.x2, df.inventory / 10.])


def q_features(df):
    return np.column_stack([state(df), df.price])


def fit_q(train, target, seed):
    """3 折，返回每折模型（用于对测试集取平均预测）。"""
    x = q_features(train)
    y = target
    models = []
    for tr, _ in KFold(3, shuffle=True, random_state=seed + 23).split(x):
        m = MLPRegressor(hidden_layer_sizes=tuple(A['q_hidden']), solver='adam',
                         max_iter=A['q_max_iter'], random_state=seed + 47,
                         learning_rate_init=.003, early_stopping=False)
        m.fit(x[tr], y[tr])
        models.append(m)
    return models


def q_price(models, test, chunk=200, single=False):
    """在价格网格上对 Q̂ 取 argmax。single=True 时只用第一折（不集成）。"""
    s = state(test)
    out = np.empty(len(test))
    use = models[:1] if single else models
    for start in range(0, len(test), chunk):
        sl = slice(start, start + chunk)
        k = len(s[sl])
        xx = np.column_stack([np.repeat(s[sl], len(GRID), axis=0), np.tile(GRID, k)])
        pred = np.mean([m.predict(xx) for m in use], axis=0).reshape(k, len(GRID))
        out[sl] = GRID[pred.argmax(axis=1)]
    return out


def true_profit(x1, x2, y, p):
    lam = demand_rate(np.asarray(x1, float), np.asarray(x2, float), np.asarray(p, float), CFG)
    y = np.asarray(y, float)
    sold = np.zeros_like(lam, dtype=float)
    for k in range(1, int(np.max(y)) + 1):
        sold += (y >= k) * (1 - _pois_cdf(k - 2, lam))
    excess = lam + 1 - sold
    return p * sold - C * excess


def _pois_cdf(k, lam):
    from scipy.stats import poisson
    return poisson.cdf(k, lam)


def oracle_profit(x1, x2, y):
    q = np.empty((len(x1), len(GRID)))
    for start in range(0, len(x1), 200):
        sl = slice(start, start + 200)
        q[sl] = true_profit(x1[sl, None], x2[sl, None], y[sl, None], GRID[None, :])
    best = q.argmax(axis=1)
    return q[np.arange(len(best)), best], GRID[best]


def one_round(seed_pair, round_id):
    train, _ = generate_dataset(CFG, seed_pair['train_seed'], CFG['simulation']['n_train'])
    test, _ = generate_dataset(CFG, seed_pair['test_seed'], CFG['simulation']['n_test'])
    fit_seed = seed_pair['fit_seed']

    # naive 目标：把销量当需求
    models_naive = fit_q(train, train.price.to_numpy() * train.sales.to_numpy(), fit_seed)

    # aware 目标：生存森林 → 代理利润
    forest = SurvivalForest(A['survival_forest_trees'], A['survival_min_leaf'],
                            fit_seed + 7, A['demand_max'], A['survival_tail'])
    forest.fit(train)
    reward, _ = surrogate_reward(train, forest, C, A['survival_mode'])
    models_aware = fit_q(train, reward, fit_seed)

    x1, x2, y = (test[k].to_numpy() for k in ('x1', 'x2', 'inventory'))
    prof_or, price_or = oracle_profit(x1, x2, y)
    out = {"round": round_id, "oracle_profit": float(prof_or.mean())}
    for name, models in (("naive", models_naive), ("aware", models_aware)):
        for tag, single in (("", False), ("1", True)):
            p = q_price(models, test, single=single)
            prof = true_profit(x1, x2, y, p)
            out[f"{name}_ratio{tag}"] = float(prof.mean() / prof_or.mean() * 100)
            out[f"{name}_price{tag}"] = float(p.mean())
            out[f"{name}_mae{tag}"] = float(np.abs(p - price_or).mean())
    return out


def main(rounds=30):
    seeds = paired_seeds(CFG['run']['seed'], rounds)
    rows = []
    t0 = time.time()
    for i, s in enumerate(seeds, 1):
        rows.append(one_round(s, i))
        if i % 5 == 0:
            print(f"  {i}/{rounds}  ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'q_quality.csv', index=False)
    summary = {"rounds": rounds}
    for tag in ("", "1"):
        d = df[f"aware_ratio{tag}"] - df[f"naive_ratio{tag}"]
        summary[f"naive_ratio{tag}"] = float(df[f"naive_ratio{tag}"].mean())
        summary[f"aware_ratio{tag}"] = float(df[f"aware_ratio{tag}"].mean())
        summary[f"gap{tag}"] = float(d.mean())
        summary[f"gap_se{tag}"] = float(d.std(ddof=1) / np.sqrt(len(d)))
        summary[f"gap_sd{tag}"] = float(d.std(ddof=1))
        summary[f"naive_price{tag}"] = float(df[f"naive_price{tag}"].mean())
        summary[f"aware_price{tag}"] = float(df[f"aware_price{tag}"].mean())
        summary[f"corr{tag}"] = float(np.corrcoef(df[f"naive_ratio{tag}"], df[f"aware_ratio{tag}"])[0, 1])
    (OUT / 'q_quality.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
