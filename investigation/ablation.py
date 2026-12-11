"""参数消融：哪个环节把 naive 的偏差放大/衰减了。

所有配置用**同一批种子**，因此两两之间可以做配对比较，噪声远小于绝对值。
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

from pricing_sim.pipeline import paired_seeds, run_round

BASE = yaml.safe_load((ROOT / 'config' / 'dev' / 'baseline.yaml').read_text(encoding='utf-8'))
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)

CONFIGS = {
    # 名字: 对 algorithm 段的覆盖
    'base': {},
    'bagging': {'q_bagging': True},
    'bagNoDR': {'q_bagging': True, 'dr_scale': 0.0},
    'dr010': {'q_bagging': True, 'dr_scale': 0.10},
    'dr025': {'q_bagging': True, 'dr_scale': 0.25},
    'dr050': {'q_bagging': True, 'dr_scale': 0.50},
    'h05': {'q_bagging': True, 'bandwidth': 0.05},
    'h05dr025': {'q_bagging': True, 'bandwidth': 0.05, 'dr_scale': 0.25},
    'h02dr025': {'q_bagging': True, 'bandwidth': 0.02, 'dr_scale': 0.25},
    'bagDR2': {'q_bagging': True, 'dr_scale': 2.0},
    'bagDR4': {'q_bagging': True, 'dr_scale': 4.0},
    'bagNoCap': {'q_bagging': True, 'max_inverse_density': 1e6, 'density_floor': 1e-6},
    'bagDensity': {'q_bagging': True, 'density_epochs': 400,
                   'density_hidden': [128, 128, 128]},
    'bagPolicy': {'q_bagging': True, 'policy_hidden': [64, 64], 'policy_epochs': 200},
    'smallPolicy': {'q_bagging': True, 'policy_hidden': [8, 8], 'policy_epochs': 15},
    'tinyPolicy': {'q_bagging': True, 'policy_hidden': [4], 'policy_epochs': 5},
    'bagQ': {'q_bagging': True, 'q_hidden': [256, 256], 'q_max_iter': 800},
    'bigQ': {'q_hidden': [256, 256], 'q_max_iter': 800},
    'bigPolicy': {'policy_hidden': [64, 64], 'policy_epochs': 200},
    'bigBoth': {'q_hidden': [256, 256], 'q_max_iter': 800,
                'policy_hidden': [64, 64], 'policy_epochs': 200},
    'noDensityCap': {'max_inverse_density': 1e6, 'density_floor': 1e-4},
    'bigForest': {'survival_forest_trees': 1500, 'survival_min_leaf': 8},
}


def make_config(name: str) -> dict:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE.items()}
    cfg['algorithm'] = dict(cfg['algorithm'])
    cfg['algorithm'].update(CONFIGS[name])
    return cfg


def run(name: str, rounds: int = 20) -> dict:
    cfg = make_config(name)
    seeds = paired_seeds(cfg['run']['seed'], rounds)
    rows = []
    t0 = time.time()
    for i, s in enumerate(seeds, 1):
        pred, metrics, diag = run_round(cfg, s, i)
        m = {r['method']: r for r in metrics}
        rows.append({
            'round': i,
            'naive': m['naive']['performance_ratio'],
            'aware': m['censoring_aware']['performance_ratio'],
            'oracle': m['oracle']['performance_ratio'],
            'price_naive': float(pred.price_naive.mean()),
            'price_aware': float(pred.price_censoring_aware.mean()),
            'price_oracle': float(pred.price_oracle.mean()),
            'mae_price_naive': float((pred.price_naive - pred.price_oracle).abs().mean()),
            'mae_price_aware': float((pred.price_censoring_aware - pred.price_oracle).abs().mean()),
            'sd_price_naive': float(pred.price_naive.std()),
            'sd_price_aware': float(pred.price_censoring_aware.std()),
            'rec_mae_naive': diag['demand_recovery']['naive']['mae'],
            'rec_mae_aware': diag['demand_recovery']['censoring_aware']['mae'],
        })
    df = pd.DataFrame(rows)
    summary = {
        'name': name, 'rounds': rounds, 'seconds': round(time.time() - t0, 1),
        'config': CONFIGS[name],
        'naive': float(df.naive.mean() * 100),
        'aware': float(df.aware.mean() * 100),
        'gap': float((df.aware - df.naive).mean() * 100),
        'gap_se': float((df.aware - df.naive).std(ddof=1) / np.sqrt(len(df)) * 100),
        'price_naive': float(df.price_naive.mean()),
        'price_aware': float(df.price_aware.mean()),
        'mae_price_naive': float(df.mae_price_naive.mean()),
        'mae_price_aware': float(df.mae_price_aware.mean()),
        'rec_mae_naive': float(df.rec_mae_naive.mean()),
        'rec_mae_aware': float(df.rec_mae_aware.mean()),
    }
    df.to_csv(OUT / f'{name}.csv', index=False)
    (OUT / f'{name}.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    names = sys.argv[1:] or list(CONFIGS)
    for n in names:
        print(f'=== {n} ===', flush=True)
        run(n)
