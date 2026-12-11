"""Run all nine E3 scenarios using the unchanged shared v4 E0 algorithms."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import monotonic
import warnings

from joblib import parallel_backend
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .common import (ROOT, SCENARIOS, METHODS, GROUPS, check_base, json_digest,
                     load_checkpoint, module_hashes, runtime_versions, write_json)
from .data import E3Data

DATA = CONFIG = OUTPUT = SIGNATURE = None


def recovery_errors(train, config):
    """Honest three-fold diagnostic; the fitted models see observed columns only."""
    from pricing_sim.scenarios import MASTER_SEED
    from pricing_sim.survival import SurvivalForest
    from scripts.recovery_oof import _estimate

    a = config["algorithm"]
    errors = {m: np.full(len(train), np.nan) for m in METHODS[1:]}
    for fit, held in KFold(3, shuffle=True, random_state=MASTER_SEED).split(train):
        model = SurvivalForest(a["survival_forest_trees"], a["survival_min_leaf"], MASTER_SEED,
                               demand_max=a["demand_max"], tail=a["survival_tail"])
        model.fit(train.iloc[fit])
        holdout = train.iloc[held]
        estimate, truth = _estimate(model, holdout, config)
        censored = holdout.delta.to_numpy() == 0
        valid = np.isfinite(estimate - truth)
        indices = held[censored][valid]
        errors["censoring_aware"][indices] = np.abs(estimate[valid] - truth[valid])
        errors["naive"][indices] = np.abs(holdout.sales.to_numpy()[censored][valid] - truth[valid])
    return errors


def initialize(data_root, data_source, output, signature):
    global DATA, CONFIG, OUTPUT, SIGNATURE
    from pricing_sim.data_store import load_config
    DATA = E3Data(data_root, data_source)
    CONFIG = load_config(ROOT / "config/paper.yaml")
    OUTPUT, SIGNATURE = Path(output), signature


def checkpoint(sid, round_id):
    return OUTPUT / "rounds" / sid / f"{round_id:03}.npz"


def run_cell(sid, round_id, test, oracle):
    from pricing_sim.api import check_inputs, check_prices
    from pricing_sim.evaluation import evaluate_any, per_run_metrics_any
    from pricing_sim.learning import PricingPipeline
    from pricing_sim.scenarios import group_of
    from run_scenario import seed_for

    start = monotonic()
    train = DATA.train(sid, round_id)
    check_inputs(train=train, test=test)
    state = tuple(test[c].to_numpy() for c in ("x1", "x2", "inventory"))
    seed = seed_for(sid, round_id)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", ConvergenceWarning)
        naive = PricingPipeline(CONFIG, "naive", seed).fit(train)
        aware = PricingPipeline(CONFIG, "censoring_aware", seed).fit(train, density_cache=naive.density_cache)
        prices = {"oracle": oracle,
                  "naive": check_prices(naive.predict_price(*state), len(test)),
                  "censoring_aware": check_prices(aware.predict_price(*state), len(test))}
    predicted = evaluate_any(test, prices, CONFIG)
    fit_seconds = monotonic() - start
    errors = recovery_errors(train, CONFIG)
    test_group, train_group = group_of(test.x1, test.x2), group_of(train.x1, train.x2)
    censored = train.delta.to_numpy() == 0
    zero, one = train.inventory.to_numpy() == 0, train.inventory.to_numpy() <= 1
    rates = {g: float(censored[train_group == g].mean()) for g in GROUPS[1:]}
    rows = []
    for group in GROUPS:
        training = np.ones(len(train), bool) if group == "Overall" else train_group == group
        testing = np.ones(len(test), bool) if group == "Overall" else test_group == group
        group_censored = training & censored
        valid = training & np.isfinite(errors["censoring_aware"])
        if not valid.any() or not group_censored.any():
            raise ValueError(f"{sid}/{round_id}/{group}: no identifiable censored observations")
        for entry in per_run_metrics_any(predicted.loc[testing], round_id, METHODS):
            method = entry["method"]
            price_mean = float(predicted.loc[testing, f"price_{method}"].mean())
            rows.append({"scenario_id": sid, "round_id": round_id, "market": "poisson",
                         "method": method, "group": group, "fit_seed": seed,
                         "profit": entry["average_expected_profit"], "profit_ratio": entry["performance_ratio"],
                         "regret": entry["regret"], "price_mae": entry["price_mae"], "price_bias": entry["price_bias"],
                         "price_mean": price_mean,
                         "price_boundary_flag": bool(group == "Overall" and method != "oracle" and
                                                       (price_mean <= .50 or price_mean >= .95)),
                         "demand_mae": float(errors[method][valid].mean()) if method in errors else None,
                         "n_censored": int(group_censored.sum()), "n_identified": int(valid.sum()),
                         "r_actual": float(censored[training].mean()),
                         "r_low_actual": rates["Low"], "r_high_actual": rates["High"],
                         "zero_inventory_rate": float(zero[training].mean()),
                         "zero_inventory_share_censored": float(zero[group_censored].mean()),
                         "inventory_le_one_share_censored": float(one[group_censored].mean())})
    metadata = {"scenario_id": sid, "round_id": round_id, "run_signature": SIGNATURE,
                "duration_seconds": monotonic() - start, "pricing_seconds": fit_seconds,
                "training_warnings": [str(w.message) for w in recorded]}
    target = checkpoint(sid, round_id)
    if target.exists():
        raise FileExistsError(f"Refusing to replace a completed checkpoint: {target}")
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, prices=np.column_stack([prices[m] for m in METHODS]),
                            recovery_errors=np.stack([errors[m] for m in METHODS[1:]]),
                            metadata=json.dumps(metadata, allow_nan=False), metrics=json.dumps(rows, allow_nan=False))
    temporary.replace(target)
    load_checkpoint(target, SIGNATURE)
    print(f"{sid} round={round_id:03} complete, {metadata['duration_seconds']:.2f}s, "
          f"training_warnings={len(recorded)}", flush=True)


def run_round(round_id):
    from pricing_sim.learning import OraclePricing
    pending = []
    for sid in SCENARIOS:
        path = checkpoint(sid, round_id)
        if path.exists():
            load_checkpoint(path, SIGNATURE)
        else:
            pending.append(sid)
    if pending:
        with parallel_backend("sequential"), threadpool_limits(limits=1):
            test = DATA.test(round_id)
            oracle = OraclePricing(CONFIG).predict_price(test.x1.to_numpy(), test.x2.to_numpy(), test.inventory.to_numpy())
            for sid in pending:
                run_cell(sid, round_id, test, oracle)
    return len(pending)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=100, help="Run rounds 1..N; the fixed formal design is 100")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data", type=Path, help="Frozen CSV root; an explicit path never falls back to generation")
    parser.add_argument("--data-source", choices=("auto", "csv", "generator"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "results/e3")
    args = parser.parse_args(argv)
    if not 1 <= args.rounds <= 100 or args.workers < 1:
        parser.error("rounds must be 1..100 and workers must be positive")
    base = check_base()
    data = E3Data(args.data, args.data_source)
    output = args.output.resolve()
    for protected in (ROOT / "data", ROOT / "config", ROOT / "pricing_sim", ROOT / "experiments"):
        if output == protected or protected in output.parents:
            parser.error("Results cannot be written into shared inputs or code directories")
    if output == ROOT:
        parser.error("Use a separate results directory")
    spec = {"experiment": "E3", "schema_version": 1, "scenarios": list(SCENARIOS),
            "formal_rounds": 100, "recovery_folds": 3, "base_zip_sha256": base["zip_sha256"],
            "base_shared_digest": base["shared_digest"], "config_sha256": base["config_sha256"],
            "data": data.identity, "module_code_sha256": module_hashes(), "runtime": runtime_versions()}
    signature = json_digest(spec)
    manifest = {**spec, "run_signature": signature}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "run_manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Output belongs to another dataset, base, module or runtime. Use a different output directory.")
    elif any(output.iterdir()):
        raise ValueError("Refusing to use a nonempty output directory without an E3 run manifest")
    else:
        write_json(path, manifest)
    for sid in SCENARIOS:
        (output / "rounds" / sid).mkdir(parents=True, exist_ok=True)
    initialize(args.data, args.data_source, output, signature)
    print(f"E3: 9 scenarios, rounds 1..{args.rounds}, data_source={data.source}, signature={signature}", flush=True)
    if manifest["runtime"] != json.loads((Path(__file__).resolve().parent / "reference/base_v4.json").read_text())["tested_runtime"]:
        print("Runtime differs from the reference environment; versions are recorded in run_manifest.json.", flush=True)
    if args.workers == 1:
        for round_id in range(1, args.rounds + 1):
            new = run_round(round_id)
            print(f"ROUND {round_id:03}: all nine present ({new} newly trained)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, args.rounds), initializer=initialize,
                                 initargs=(args.data, args.data_source, output, signature)) as executor:
            jobs = {executor.submit(run_round, i): i for i in range(1, args.rounds + 1)}
            for job in as_completed(jobs):
                print(f"ROUND {jobs[job]:03}: all nine present ({job.result()} newly trained)", flush=True)
    from .summarize import summarize_results
    from .plot import generate_figures
    summarize_results(output, args.rounds)
    generate_figures(output)
    from .check import check_results
    validation = check_results(output, DATA)
    write_json(output / "validation.json", validation)
    print(f"COMPLETE: {9*args.rounds} cells, {81*args.rounds} metric rows. {output}", flush=True)


if __name__ == "__main__":
    main()
