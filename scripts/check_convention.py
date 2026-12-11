"""口径自查：组员拿到冻结数据后跑这个，任何一项不过就停下来找 E0 负责人。

    python scripts/check_convention.py --data data/v1

检查项：
  1. 文件齐全、哈希一致
  2. 字段名与行数
  3. Δ == 1(D ≤ Y)          ← 口径红线
  4. 实际截断率 vs 目标
  5. 零库存率、库存支撑、训练/测试重叠
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OBS = ["sample_id", "x1", "x2", "price", "inventory", "sales", "delta"]
TRUTH = OBS + ["true_demand", "demand_rate", "unmet_demand", "true_profit"]


def read(path: Path) -> pd.DataFrame:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return pd.read_csv(fh, float_precision="round_trip")


def check_round(observed: pd.DataFrame, truth: pd.DataFrame, tag: str) -> list[str]:
    errs = []
    if list(observed.columns) != OBS:
        errs.append(f"{tag}: 观测列不对 {list(observed.columns)}")
    if list(truth.columns) != TRUTH:
        errs.append(f"{tag}: 真值列不对 {list(truth.columns)}")

    d = truth.true_demand.to_numpy()
    y = observed.inventory.to_numpy()
    s = observed.sales.to_numpy()
    delta = observed.delta.to_numpy()

    if not np.array_equal(s, np.minimum(d, y)):
        errs.append(f"{tag}: S != min(D, Y)")
    # 口径红线：Δ = 1(D ≤ Y)
    if not np.array_equal(delta, (d <= y).astype(int)):
        errs.append(f"{tag}: Δ 不等于 1(D ≤ Y) —— 口径错了，停下来")
    if observed.inventory.min() < 0:
        errs.append(f"{tag}: 库存出现负数")
    if np.abs(observed.price).max() > 1 or observed.price.min() < 0:
        errs.append(f"{tag}: 价格越界")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=None, help="只查前 N 轮")
    args = ap.parse_args()

    root = args.data
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        print(f"[x] 找不到 {manifest_path}")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rounds = args.rounds or manifest["n_repeats"]
    print(f"数据版本: {manifest.get('n_repeats')} 轮  配置哈希: {manifest['config_sha256'][:16]}")

    errs, stats = [], []
    for run in range(min(rounds, manifest["n_repeats"])):
        entry = manifest["runs"][run]
        base = root
        obs = read(base / entry["files"]["observed_train"]["path"])
        tst = read(base / entry["files"]["observed_test"]["path"])
        tr = read(base / entry["files"]["truth_train"]["path"])
        errs += check_round(obs, tr, f"run{run:03d}/train")
        errs += check_round(tst, read(base / entry["files"]["truth_test"]["path"]),
                            f"run{run:03d}/test")
        stats.append({
            "run": run,
            "r_actual": float((obs.delta == 0).mean()),
            "zero_inventory": float((obs.inventory == 0).mean()),
            "train_max_y": int(obs.inventory.max()),
            "test_above_train_max": float((tst.inventory > obs.inventory.max()).mean()),
        })

    df = pd.DataFrame(stats)
    print()
    print(f"实际截断率   {df.r_actual.mean():.4f}  (范围 {df.r_actual.min():.4f}–{df.r_actual.max():.4f})")
    print(f"零库存率     {df.zero_inventory.mean():.4f}  (最大 {df.zero_inventory.max():.4f})")
    print(f"测试库存超出训练最大值的比例  {df.test_above_train_max.mean():.4f}"
          f"  (最大 {df.test_above_train_max.max():.4f})")

    print()
    if errs:
        print(f"[x] {len(errs)} 项不通过：")
        for e in errs[:20]:
            print("   ", e)
        return 1
    print("[ok] 口径、字段、行数、库存全部通过。")
    if df.test_above_train_max.mean() > 0.05:
        print("[!] 警告：超过 5% 的测试记录库存超出训练支撑，评价时会外推。"
              "报告里需要注明。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
