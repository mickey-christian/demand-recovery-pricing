"""尾部假设的敏感性检验：观测上限之外的生存曲线怎么延，会不会改变 E1 的结论。

对每个场景、每个轮次：
  · Oracle 与 naive 与尾部无关，只算一次
  · aware 在三种尾部下各算一次（truncate / hold / geometric）

    python scripts/tail_sensitivity.py --scenarios S01 S03 S05 --rounds 5
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_loader import load_round, load_train  # noqa: E402
from pricing_sim.evaluation import evaluate_any  # noqa: E402
from pricing_sim.learning import OraclePricing, PricingPipeline  # noqa: E402
from pricing_sim.scenarios import MASTER_SEED, SCENARIOS  # noqa: E402

TAILS = ("truncate", "hold", "geometric")


def seed_for(scenario_id: str, round_id: int) -> int:
    index = list(SCENARIOS).index(scenario_id)
    return int(np.random.SeedSequence([MASTER_SEED, round_id, index, 7]).generate_state(1)[0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", nargs="+", default=["S01", "S03", "S05"])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "paper.yaml")
    ap.add_argument("--output", type=Path,
                    default=ROOT / "results" / "E1" / "tail_sensitivity.csv")
    args = ap.parse_args()

    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rows = []
    started = time.time()

    for sid in args.scenarios:
        for r in range(1, args.rounds + 1):
            train = load_train(sid, r)
            test = load_round(r)
            seed = seed_for(sid, r)
            x1 = test.x1.to_numpy()
            x2 = test.x2.to_numpy()
            y = test.inventory.to_numpy()

            oracle_price = OraclePricing(base).fit().predict_price(x1, x2, y)
            naive_price = PricingPipeline(base, "naive", seed=seed).fit(train).predict_price(x1, x2, y)

            record = {"scenario": sid, "round": r, "seed": seed,
                      "observed_max_sale": int(train.sales.max()),
                      "inventory_max": int(train.inventory.max()),
                      "censoring_rate": float((train.delta == 0).mean())}

            for tail in TAILS:
                cfg = copy.deepcopy(base)
                cfg["algorithm"] = dict(cfg["algorithm"])
                cfg["algorithm"]["survival_tail"] = tail
                aware = PricingPipeline(cfg, "censoring_aware", seed=seed).fit(train)
                aware_price = aware.predict_price(x1, x2, y)
                pred = evaluate_any(test, {"oracle": oracle_price, "naive": naive_price,
                                           "censoring_aware": aware_price}, base)
                oracle_profit = float(pred.profit_oracle.mean())
                rows.append({**record, "tail": tail,
                             "naive": float(pred.profit_naive.mean()) / oracle_profit * 100,
                             "aware": float(pred.profit_censoring_aware.mean()) / oracle_profit * 100})
            print(f"  {sid} 第 {r} 轮完成（观测最大销量 {record['observed_max_sale']}，"
                  f"截断率 {record['censoring_rate']:.1%}，已用 {time.time() - started:.0f}s）")

    table = pd.DataFrame(rows)
    table["gap"] = table.aware - table.naive
    table.to_csv(args.output, index=False)

    summary = (table.groupby(["scenario", "tail"])
               .agg(rounds=("round", "count"),
                    observed_max=("observed_max_sale", "mean"),
                    censoring=("censoring_rate", "mean"),
                    naive=("naive", "mean"), aware=("aware", "mean"),
                    gap=("gap", "mean"),
                    gap_sd=("gap", lambda s: s.std(ddof=1)))
               .reset_index())
    summary["gap_se"] = summary.gap_sd / np.sqrt(summary.rounds)

    print()
    print(summary[["scenario", "tail", "observed_max", "censoring",
                   "naive", "aware", "gap", "gap_se"]]
          .to_string(index=False, float_format=lambda v: f"{v:8.3f}"))

    print()
    print("每个场景内三种尾部的差距：")
    for sid, group in summary.groupby("scenario"):
        span = group.gap.max() - group.gap.min()
        print(f"  {sid}: C−B 在 {group.gap.min():+.3f} ~ {group.gap.max():+.3f} 之间，"
              f"跨度 {span:.3f} pp")
    print(f"\n已写入 {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
