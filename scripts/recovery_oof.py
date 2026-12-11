"""交叉拟合的需求恢复误差（E1–E3 的主指标）。

`run_scenario.py` 里的 recovery 是**样本内**的（森林在同一份训练集上评估），
会偏乐观，也不适合跨场景比较。这个脚本用 3 折交叉拟合给一个诚实的数字：
在 2/3 上拟合森林，在剩下的 1/3 上评估截断记录的 E[D | D > Y]。

    python scripts/recovery_oof.py --experiment E1 --rounds 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_loader import load_train  # noqa: E402
from pricing_sim.scenarios import EXPERIMENTS  # noqa: E402
from pricing_sim.simulation import conditional_censored_demand  # noqa: E402
from pricing_sim.survival import SurvivalForest, surrogate_reward  # noqa: E402


def _estimate(model, frame, config):
    censored = frame.loc[frame.delta == 0]
    if censored.empty:
        return np.empty(0), np.empty(0)
    reward, _ = surrogate_reward(censored, model, 1.0,
                                 config["algorithm"]["survival_mode"])
    price = censored.price.to_numpy(float)
    sales = censored.sales.to_numpy(float)
    estimate = sales + (price * sales - reward)
    truth = conditional_censored_demand(
        censored.x1.to_numpy(), censored.x2.to_numpy(),
        censored.inventory.to_numpy(), price, config)
    return estimate, truth


def oof_recovery(scenario_id: str, round_id: int, config: dict, folds: int = 3) -> dict:
    train = load_train(scenario_id, round_id)
    a = config["algorithm"]
    kfold = KFold(folds, shuffle=True, random_state=20261127)
    errors, weights = 0.0, 0
    for fit_idx, test_idx in kfold.split(train):
        model = SurvivalForest(a["survival_forest_trees"], a["survival_min_leaf"],
                               20261127, demand_max=a["demand_max"],
                               tail=a["survival_tail"])
        model.fit(train.iloc[fit_idx])
        estimate, truth = _estimate(model, train.iloc[test_idx], config)
        if len(estimate) == 0:
            continue
        errors += float(np.abs(estimate - truth).sum())
        weights += len(estimate)
    return {"scenario": scenario_id, "round": round_id,
            "n_censored": weights,
            "recovery_mae": errors / weights if weights else np.nan}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "paper.yaml")
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    scenarios = EXPERIMENTS[args.experiment]
    rows = []
    for sid in scenarios:
        for r in range(1, args.rounds + 1):
            row = oof_recovery(sid, r, config)
            rows.append(row)
            print(f"  {sid} 第 {r} 轮：截断记录 {row['n_censored']}，"
                  f"恢复 MAE {row['recovery_mae']:.3f}")
    table = pd.DataFrame(rows)
    summary = table.groupby("scenario").agg(
        rounds=("round", "count"),
        censored=("n_censored", "mean"),
        recovery_mae=("recovery_mae", "mean"),
        recovery_se=("recovery_mae", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
    ).reset_index()
    print()
    print(summary.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    if args.csv:
        table.to_csv(args.csv, index=False)
        print(f"\n已写入 {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
