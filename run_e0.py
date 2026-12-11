"""Run the E0 baseline under the paper's censoring convention.

    python run_e0.py --rounds 5 --output results/smoke
    python run_e0.py --rounds 100 --output results/e0-100
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml

from pricing_sim.pipeline import collect, summarise

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "paper.yaml")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["algorithm"]["survival_mode"] != "paper":
        raise SystemExit("This baseline implements the paper convention only")
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}; pick a new directory")

    def progress(i, n, rows):
        gap = next(r for r in rows if r["method"] == "censoring_aware")["performance_ratio"] \
            - next(r for r in rows if r["method"] == "naive")["performance_ratio"]
        print(f"round {i}/{n}  C−B = {gap * 100:+.3f} pp", flush=True)

    preds, metrics, diagnostics, seeds = collect(config, args.rounds, progress)
    summary = summarise(metrics)

    args.output.mkdir(parents=True)
    preds.to_csv(args.output / "predictions.csv.gz", index=False, compression="gzip")
    metrics.to_csv(args.output / "metrics_per_run.csv", index=False)
    summary.to_csv(args.output / "metrics_summary.csv", index=False)
    (args.output / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output / "run_manifest.json").write_text(json.dumps({
        "config_sha256": sha256(args.config),
        "rounds": args.rounds,
        "seeds": seeds,
        "convention": "delta = 1(D <= Y)",
        "versions": {"python": platform.python_version(),
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
    }, indent=2) + "\n", encoding="utf-8")

    print()
    print(summary[summary.metric.isin(["performance_ratio", "price_mae"])]
          .pivot(index="method", columns="metric", values="value")
          .to_string(float_format=lambda v: f"{v:.6f}"))

    ratio = {r["method"]: r["value"] for _, r in
             summary[summary.metric == "performance_ratio"].iterrows()}
    gap = (ratio["censoring_aware"] - ratio["naive"]) * 100
    err = np.hypot(summary[(summary.metric == "performance_ratio")
                           & (summary.method == "censoring_aware")].standard_error.iloc[0],
                   summary[(summary.metric == "performance_ratio")
                           & (summary.method == "naive")].standard_error.iloc[0]) * 100
    print(f"\nC − B = {gap:+.3f} pp  (独立标准误近似 {err:.3f})")
    print(f"论文报告 +3.72 pp")


if __name__ == "__main__":
    main()
