"""把一个实验下各场景的结果汇总成一张表。

    python scripts/summarize_experiment.py --results results/E1 --experiment E1
    python scripts/summarize_experiment.py --results results/E1 --csv out.csv

读取每个场景目录下的 metrics_per_run.csv / metrics_summary.csv / recovery.csv，
输出：目标截断率、实测截断率、naive / aware 的利润实现率、配对的 C−B 及其标准误、
以及需求恢复误差。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pricing_sim.scenarios import EXPERIMENTS, SCENARIOS  # noqa: E402


def summarize_scenario(directory: Path) -> dict:
    run = pd.read_csv(directory / "metrics_per_run.csv")
    ratio = run.pivot_table(index="run", columns="method", values="performance_ratio") * 100
    row = {"scenario": directory.name, "rounds": int(ratio.shape[0])}
    row["naive"] = float(ratio["naive"].mean())
    row["aware"] = float(ratio["censoring_aware"].mean())
    gap = ratio["censoring_aware"] - ratio["naive"]
    row["gap"] = float(gap.mean())
    row["gap_se"] = float(gap.std(ddof=1) / np.sqrt(len(gap))) if len(gap) > 1 else np.nan
    if len(gap) > 1:
        row["gap_t"] = float(st.ttest_rel(ratio["censoring_aware"], ratio["naive"]).statistic)
    else:
        row["gap_t"] = np.nan
    recovery = directory / "recovery.csv"
    if recovery.is_file():
        rec = pd.read_csv(recovery)
        aware = rec.loc[rec.method == "censoring_aware", "recovery_mae"]
        row["recovery_mae"] = float(aware.mean()) if len(aware) else np.nan
    else:
        row["recovery_mae"] = np.nan
    fingerprint = directory / "fingerprint.json"
    if fingerprint.is_file():
        cell = json.loads(fingerprint.read_text(encoding="utf-8"))["cells"][0]
        row["fingerprint"] = cell["price_sha256"]
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--experiment", default=None, help="用来补上目标截断率（E1…E4.2）")
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()

    directories = sorted(p for p in args.results.iterdir()
                         if p.is_dir() and (p / "metrics_per_run.csv").is_file())
    if not directories:
        print(f"[x] {args.results} 下没有找到结果目录")
        return 1

    rows = [summarize_scenario(d) for d in directories]
    table = pd.DataFrame(rows)

    if args.experiment and args.experiment in EXPERIMENTS:
        order = {sid: i for i, sid in enumerate(EXPERIMENTS[args.experiment])}
        table = table[table.scenario.isin(order)].copy()
        table["_o"] = table.scenario.map(order)
        table = table.sort_values("_o").drop(columns="_o")
        table["target_low"] = table.scenario.map(lambda s: SCENARIOS[s].low)
        table["target_high"] = table.scenario.map(lambda s: SCENARIOS[s].high)

    columns = [c for c in ("scenario", "target_low", "target_high", "rounds",
                           "naive", "aware", "gap", "gap_se", "gap_t", "recovery_mae")
               if c in table.columns]
    shown = table[columns]
    print(shown.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))

    if args.csv:
        table.to_csv(args.csv, index=False)
        print(f"\n已写入 {args.csv}")

    if len(table) > 1:
        print()
        print("跨场景：差距的符号是否一致 ->",
              "是" if (table.gap > 0).all() or (table.gap < 0).all() else "否（有正有负）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
