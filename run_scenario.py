"""跑一个场景的 N 轮，同时给出 naive / aware / 你的方法，并记录指纹。

    # 只跑基线（naive + aware）
    python run_scenario.py --scenario S03 --rounds 100

    # 加上你自己的方法
    python run_scenario.py --scenario S03 --rounds 100 \
        --method methods.my_method:MyMethod

启动时会做三件事：
  1. 共享代码完整性自检（被改过直接拒绝）
  2. 打印依赖版本，与 requirements.lock 不一致会警告
  3. 打印配置哈希，便于事后核对
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data_loader import load_round, load_train  # noqa: E402
from pricing_sim import integrity  # noqa: E402
from pricing_sim.api import check_inputs, check_prices  # noqa: E402
from pricing_sim.evaluation import evaluate_any, per_run_metrics_any, summarize  # noqa: E402
from pricing_sim.learning import OraclePricing, PricingPipeline  # noqa: E402
from pricing_sim.scenarios import MASTER_SEED, N_ROUNDS, SCENARIOS  # noqa: E402
from pricing_sim.simulation import conditional_censored_demand  # noqa: E402

PROTECTED = ("numpy", "pandas", "scipy", "sklearn", "yaml")


def versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in PROTECTED:
        try:
            module = importlib.import_module(name)
            out[name] = getattr(module, "__version__", "?")
        except Exception:  # pragma: no cover
            out[name] = "missing"
    return out


def load_lock() -> dict[str, str]:
    path = ROOT / "requirements.lock"
    locked = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "==" in line and not line.startswith("#"):
                name, version = line.split("==", 1)
                locked[name.strip().lower()] = version.strip()
    return locked


def config_digest(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def price_digest(price: np.ndarray) -> str:
    # round 到 1e-9，容忍跨机器的最后一位浮点差异，但能发现真实的算法/配置差异
    payload = np.round(np.asarray(price, dtype=float), 9).tobytes()
    return hashlib.sha256(payload).hexdigest()[:16]


def seed_for(scenario_id: str, round_id: int) -> int:
    index = list(SCENARIOS).index(scenario_id)
    return int(np.random.SeedSequence([MASTER_SEED, round_id, index, 7]).generate_state(1)[0])


def recovery_stats(model, train, config):
    """截断记录上的需求恢复误差。方法没有实现该接口时返回 None。"""
    if not hasattr(model, "predict_censored_demand"):
        return None
    censored = train.loc[train.delta == 0]
    if len(censored) < 20:
        return None
    estimate = np.asarray(model.predict_censored_demand(train), dtype=float)
    if estimate.shape != (len(censored),):
        return None
    truth = conditional_censored_demand(
        censored.x1.to_numpy(), censored.x2.to_numpy(),
        censored.inventory.to_numpy(), censored.price.to_numpy(), config)
    difference = estimate - truth
    return float(np.abs(difference).mean()), float(difference.mean())


def resolve_method(spec: str):
    if ":" not in spec:
        raise SystemExit(f"--method 格式应为 模块:类名，例如 methods.my_method:MyMethod，收到 {spec!r}")
    module_name, class_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--rounds", type=int, default=N_ROUNDS)
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "paper.yaml")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--method", action="append", default=[],
                    help="额外方法，格式 模块:类名，可重复")
    ap.add_argument("--skip-baseline", action="store_true",
                    help="不跑 naive/aware，只跑 --method")
    ap.add_argument("--allow-modified", action="store_true",
                    help="跳过共享代码完整性检查（结果将不可与他人比较）")
    args = ap.parse_args()

    # 1. 完整性
    if args.allow_modified:
        integrity.require_intact(strict=False)
    else:
        try:
            integrity.require_intact()
        except RuntimeError as exc:
            print(exc)
            return 2

    # 2. 环境
    current = versions()
    locked = load_lock()
    drift = {k: (locked.get(k), v) for k, v in current.items()
             if k in locked and locked[k] != v}
    print("环境：", "  ".join(f"{k}={v}" for k, v in current.items()))
    if drift:
        print("[!] 以下依赖与 requirements.lock 不一致，跨机器结果可能不同：")
        for name, (want, got) in drift.items():
            print(f"      {name}: 锁定 {want}，当前 {got}")

    # 3. 配置
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    scenario_id = args.scenario
    if scenario_id not in SCENARIOS:
        raise SystemExit(f"未知场景 {scenario_id}，可选 {list(SCENARIOS)}")
    sc = SCENARIOS[scenario_id]
    print(f"场景 {scenario_id}：{sc.market}，目标截断率 Low {sc.low}% / High {sc.high}%")
    print(f"配置哈希 {config_digest(config)}   c = {config['simulation']['stockout_cost']}")

    extras = [resolve_method(spec) for spec in args.method]
    methods = ([] if args.skip_baseline else ["naive", "censoring_aware"]) + \
              [cls.name if hasattr(cls, "name") else cls.__name__ for cls in extras]

    out_dir = args.output or (ROOT / "results" / scenario_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows, fingerprints, predictions, recovery_rows = [], [], [], []
    started = time.time()
    for round_id in range(1, args.rounds + 1):
        train = load_train(scenario_id, round_id)
        test = load_round(round_id)
        check_inputs(train=train, test=test)
        seed = seed_for(scenario_id, round_id)

        prices = {"oracle": OraclePricing(config).fit().predict_price(
            test.x1.to_numpy(), test.x2.to_numpy(), test.inventory.to_numpy())}

        extra_models = []
        if not args.skip_baseline:
            for mode, label in (("naive", "naive"), ("censoring_aware", "censoring_aware")):
                model = PricingPipeline(config, mode, seed=seed).fit(train)
                prices[label] = model.predict_price(
                    test.x1.to_numpy(), test.x2.to_numpy(), test.inventory.to_numpy())
                if label == "censoring_aware":
                    stats = recovery_stats(model, train, config)
                    if stats is not None:
                        recovery_rows.append({"round_id": round_id, "method": label,
                                              "recovery_mae": stats[0], "recovery_bias": stats[1]})

        for cls in extras:
            model = cls()
            extra_models.append(model)
            if hasattr(model, "name") and getattr(model, "name") in prices:
                raise SystemExit(f"方法名重复：{model.name}")
            model.fit(train, config, seed)
            prices[model.name] = check_prices(
                model.predict_price(test), len(test))

        for cls, model in zip(extras, extra_models):
            stats = recovery_stats(model, train, config)
            if stats is not None:
                recovery_rows.append({"round_id": round_id, "method": model.name,
                                      "recovery_mae": stats[0], "recovery_bias": stats[1]})

        pred = evaluate_any(test, prices, config)
        metrics_rows += per_run_metrics_any(pred, round_id, list(prices))
        predictions.append(pred)

        for name in prices:
            profit = float(pred[f"profit_{name}"].mean())
            fingerprints.append({
                "scenario_id": scenario_id, "round_id": round_id, "method": name,
                "n": int(len(pred)), "price_mean": round(float(np.mean(prices[name])), 6),
                "price_sha256": price_digest(prices[name]),
                "profit_mean": round(profit, 6),
            })

        if round_id % 10 == 0 or round_id == args.rounds:
            gap = (pred.profit_censoring_aware.mean() / pred.profit_oracle.mean()
                   - pred.profit_naive.mean() / pred.profit_oracle.mean()) * 100 \
                if not args.skip_baseline else float("nan")
            print(f"  {round_id}/{args.rounds}  C-B = {gap:+.2f} pp"
                  if np.isfinite(gap) else f"  {round_id}/{args.rounds}")

    metrics = pd.DataFrame(metrics_rows)
    summary = summarize(metrics)
    metrics.to_csv(out_dir / "metrics_per_run.csv", index=False)
    summary.to_csv(out_dir / "metrics_summary.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        out_dir / "predictions.csv.gz", index=False)
    if recovery_rows:
        rec = pd.DataFrame(recovery_rows)
        rec.to_csv(out_dir / "recovery.csv", index=False)
        mean = rec.groupby("method")[["recovery_mae", "recovery_bias"]].mean()
        print("\n需求恢复误差（训练集，截断记录）：")
        print(mean.round(4).to_string())

    fingerprint = {
        "scenario_id": scenario_id,
        "rounds": args.rounds,
        "package": {"config_sha256": config_digest(config),
                    "integrity_digest": json.loads(
                        (ROOT / integrity.MANIFEST_NAME).read_text(encoding="utf-8")).get("digest")
                    if (ROOT / integrity.MANIFEST_NAME).is_file() else None,
                    "versions": current},
        "methods": methods,
        "cells": fingerprints,
    }
    (out_dir / "fingerprint.json").write_text(
        json.dumps(fingerprint, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"\n完成 {args.rounds} 轮，用时 {time.time() - started:.0f}s -> {out_dir}")
    wide = summary.pivot(index="method", columns="metric", values="value")
    if "performance_ratio" in wide:
        print(wide["performance_ratio"].map(lambda v: f"{100 * v:.3f}%").to_string())
    if not args.skip_baseline:
        ratio = wide["performance_ratio"]
        gap = (ratio["censoring_aware"] - ratio["naive"]) * 100
        print(f"\nC − B = {gap:+.3f} pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
