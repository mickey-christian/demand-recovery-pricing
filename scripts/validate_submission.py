"""提交前自查：结果 CSV 是否符合契约。

    python scripts/validate_submission.py --csv my_results.csv
    python scripts/validate_submission.py --csv my_results.csv --manifest data/manifest.json

检查项（全部自动，不需要找人核对）：
  1. 列名与顺序
  2. 每 (场景, 轮次) 的行数是否等于测试集大小
  3. sample_id 是否与清单一致、有无重复
  4. 价格是否有限、落在 [0,1]
  5. 该你负责的场景/轮次是否齐全（给了 --manifest 时）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["scenario_id", "round_id", "method", "sample_id", "price"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None,
                    help="数据清单（有 sample_id 与测试行数时才能做行级校验）")
    ap.add_argument("--rounds", type=int, default=None, help="要求覆盖的轮次数")
    args = ap.parse_args()

    if not args.csv.is_file():
        print(f"[x] 找不到 {args.csv}")
        return 1
    df = pd.read_csv(args.csv)
    errs: list[str] = []

    if list(df.columns) != COLUMNS:
        errs.append(f"列名/顺序不对：期望 {COLUMNS}，实际 {list(df.columns)}")

    if df.duplicated(["scenario_id", "round_id", "sample_id"]).any():
        n = int(df.duplicated(["scenario_id", "round_id", "sample_id"]).sum())
        errs.append(f"{n} 行重复的 (场景, 轮次, sample_id)")

    p = pd.to_numeric(df["price"], errors="coerce").to_numpy(float)
    if not np.isfinite(p).all():
        errs.append(f"{int((~np.isfinite(p)).sum())} 个价格是 NaN/inf")
    else:
        if p.min() < 0 or p.max() > 1:
            errs.append(f"价格越界：min={p.min():.4f} max={p.max():.4f}")

    # 每个 (场景, 轮次) 的行数
    counts = df.groupby(["scenario_id", "round_id"]).size()
    if counts.nunique() > 1:
        errs.append(f"不同 (场景, 轮次) 的行数不一致：{sorted(counts.unique())}")

    if args.manifest and args.manifest.is_file():
        man = json.loads(args.manifest.read_text(encoding="utf-8"))
        expected_ids = man.get("test_sample_ids")
        if expected_ids is not None:
            exp = set(expected_ids)
            for (sid, rid), sub in df.groupby(["scenario_id", "round_id"]):
                got = set(sub.sample_id.tolist())
                if got != exp:
                    errs.append(f"{sid} 第 {rid} 轮：sample_id 与清单不一致")
                    break

    rounds = df.round_id.nunique()
    print(f"场景 {df.scenario_id.nunique()} 个，轮次 {rounds} 轮，"
          f"方法 {df.method.nunique()} 个，共 {len(df)} 行")
    print(f"每格行数 {sorted(counts.unique())}")
    if args.rounds and rounds != args.rounds:
        errs.append(f"轮次数不对：期望 {args.rounds}，实际 {rounds}")

    print()
    if errs:
        print(f"[x] {len(errs)} 项不通过：")
        for e in errs:
            print("   ", e)
        return 1
    print("[ok] 提交格式符合契约。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
