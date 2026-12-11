"""决定性实验 D：c 有多大时，"忽略缺货惩罚"才会真的亏钱？

论文用 c=0.1。如果在这个 c 下理想 naive 已经接近 100%，
那 3.72pp 就不可能是"忽略截断"这个定义造成的。
"""
import sys
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pricing_sim.simulation import demand_rate, generate_dataset
from pricing_sim.pipeline import paired_seeds
from scipy.stats import poisson

CFG = yaml.safe_load(open(ROOT / 'config' / 'dev' / 'baseline.yaml',
                          encoding='utf-8'))
GRID = np.linspace(0, 1, 1001)


def parts(x1, x2, y, p):
    lam = demand_rate(x1, x2, p, CFG)
    sold = np.zeros_like(lam, dtype=float)
    for k in range(1, int(np.max(y)) + 1):
        sold += (y >= k) * poisson.sf(k - 2, lam)
    return p * sold, lam + 1 - sold


def values(x1, x2, y, c):
    q = np.empty((len(x1), len(GRID)))
    true = np.empty((len(x1), len(GRID)))
    for s in range(0, len(x1), 128):
        sl = slice(s, s + 128)
        rev, ex = parts(x1[sl, None], x2[sl, None], y[sl, None], GRID[None, :])
        q[sl] = rev
        true[sl] = rev - c * ex
    b_naive = q.argmax(axis=1)
    b_true = true.argmax(axis=1)
    r = np.arange(len(x1))
    return true[r, b_naive].mean(), true[r, b_true].mean(), GRID[b_naive].mean()


def main():
    seeds = paired_seeds(CFG['run']['seed'], 10)
    data = []
    for s in seeds:
        t, _ = generate_dataset(CFG, s['test_seed'], CFG['simulation']['n_test'])
        data.append((t.x1.to_numpy(), t.x2.to_numpy(), t.inventory.to_numpy()))

    print(f"{'c':>6}{'理想 naive':>12}{'Oracle':>10}{'差(pp)':>9}{'naive 均价':>12}")
    print('-' * 52)
    for c in (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0):
        acc_n, acc_o, acc_p = [], [], []
        for x1, x2, y in data:
            vn, vo, pn = values(x1, x2, y, c)
            acc_n.append(vn); acc_o.append(vo); acc_p.append(pn)
        n, o, p = np.mean(acc_n), np.mean(acc_o), np.mean(acc_p)
        print(f'{c:>6.1f}{n / o * 100:>11.2f}%{100.0:>9.2f}%{(1 - n / o) * 100:>9.2f}{p:>12.3f}')
    print()
    print('论文用 c = 0.1')


if __name__ == '__main__':
    main()
