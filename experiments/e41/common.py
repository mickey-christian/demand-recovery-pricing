"""E4.1 identifiers and integration checks. Never writes to shared E0 files."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np

MODULE = Path(__file__).resolve().parent
ROOT = MODULE.parents[1]
SCENARIOS = ("S01", "S03", "S05", "S07", "S09")
TARGETS = ((10, 10), (50, 50), (90, 90), (30, 70), (10, 90))
METHODS = ("oracle", "naive", "censoring_aware", "censored_poisson")
GROUPS = ("Overall", "Low", "High")
PRIMARY_METRICS = ("profit", "profit_ratio", "regret", "price_mae", "price_bias", "demand_mae")
TRAIN_COLUMNS = ("sample_id", "x1", "x2", "price", "inventory", "sales", "delta")
TEST_COLUMNS = ("sample_id", "x1", "x2", "inventory")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def runtime_versions() -> dict:
    result = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "PyYAML", "matplotlib", "joblib", "threadpoolctl"):
        result[package] = importlib.metadata.version(package)
    return result


def check_base() -> dict:
    """Fail before training if the shared E0 differs from the specified v4 ZIP."""
    from pricing_sim.integrity import require_intact
    from pricing_sim.data_store import load_config
    from pricing_sim.scenarios import EXPERIMENTS, MASTER_SEED, SCENARIOS as catalog

    expected = json.loads((MODULE / "reference/base_v4.json").read_text(encoding="utf-8"))
    problems = []
    for name, sha in expected["shared_files"].items():
        path = ROOT / name
        if not path.is_file() or digest(path) != sha:
            problems.append(name)
    if problems:
        raise RuntimeError("E4.1 requires the specified original v4 E0 files. Version differences: " + ", ".join(problems) +
                           ". Do not overwrite shared files or bypass this check; ask the integrator to review the base version.")
    require_intact(ROOT)
    if tuple(EXPERIMENTS["E4.1"]) != SCENARIOS or MASTER_SEED != 20261127:
        raise ValueError("E4.1 grid or fixed master seed differs from v4")
    for sid, (low, high) in zip(SCENARIOS, TARGETS):
        scenario = catalog[sid]
        if (scenario.market, scenario.low, scenario.high) != ("poisson", low, high):
            raise ValueError(f"Wrong E4.1 target rates: {sid}")
    config = load_config(ROOT / "config/paper.yaml")
    return {"zip_sha256": expected["zip_sha256"], "shared_digest": expected["integrity_digest"],
            "config_sha256": digest(ROOT / "config/paper.yaml"), "config": config,
            "shared_files": expected["shared_files"]}


def module_hashes() -> dict:
    # Documentation and reference data are not executable experiment settings.
    return {p.name: digest(p) for p in sorted(MODULE.glob("*.py"))}


def check_frame(frame, *, training: bool) -> None:
    from pricing_sim.api import check_inputs
    from pricing_sim.scenarios import group_of
    required = TRAIN_COLUMNS if training else TEST_COLUMNS
    if tuple(frame.columns) != required or len(frame) != 2000:
        raise ValueError("Expected exactly 2000 records with the shared observed-field schema")
    check_inputs(**({"train": frame} if training else {"test": frame}))
    if not np.array_equal(frame.sample_id.to_numpy(), np.arange(2000)):
        raise ValueError("sample_id must be 0..1999 in shared order")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Observed inputs contain nonfinite numbers")
    if not frame[["x1", "x2"]].ge(0).all().all() or not frame[["x1", "x2"]].le(1).all().all():
        raise ValueError("Features must lie in [0,1]")
    if not ((frame.inventory >= 0) & (frame.inventory == np.floor(frame.inventory))).all():
        raise ValueError("Inventory must be nonnegative integer")
    groups = group_of(frame.x1, frame.x2)
    if [(groups == group).sum() for group in ("Low", "High")] != [1000, 1000]:
        raise ValueError("Low and High must each contain exactly 1000 records")
    if training:
        if not frame.price.between(0, 1).all() or not frame.delta.isin([0, 1]).all():
            raise ValueError("Invalid historical price or censoring indicator")
        if not ((frame.sales >= 0) & (frame.sales <= frame.inventory) & (frame.sales == np.floor(frame.sales))).all():
            raise ValueError("Invalid observed sales")
        if not frame.loc[frame.delta.eq(0), "sales"].equals(frame.loc[frame.delta.eq(0), "inventory"]):
            # Integer/float dtypes can differ while all numerical values agree.
            if not np.array_equal(frame.loc[frame.delta.eq(0), "sales"], frame.loc[frame.delta.eq(0), "inventory"]):
                raise ValueError("Censored records must have sales=inventory")
        if (frame.loc[frame.delta.eq(1), "sales"] < 1).any():
            raise ValueError("Shifted Poisson complete observations must have demand>=1")


def load_checkpoint(path: Path, signature=None):
    with np.load(path, allow_pickle=False) as saved:
        prices, errors = saved["prices"].copy(), saved["errors"].copy()
        rows = json.loads(saved["metrics"].item())
        diagnostics = json.loads(saved["diagnostics"].item())
        metadata = json.loads(saved["metadata"].item())
    if prices.shape != (4,2000) or not np.isfinite(prices).all() or not ((prices>=0)&(prices<=1)).all():
        raise ValueError(f"Invalid E4.1 quote checkpoint: {path}")
    if errors.shape != (3,2000):
        raise ValueError(f"Invalid E4.1 recovery checkpoint: {path}")
    if signature is not None and metadata["run_signature"] != signature:
        raise ValueError(f"Checkpoint belongs to another run: {path}")
    if len(rows)!=12 or {(r["group"],r["method"]) for r in rows}!={(g,m) for g in GROUPS for m in METHODS}:
        raise ValueError(f"Incomplete E4.1 metric checkpoint: {path}")
    for row in rows:
        if (row["scenario_id"],row["round_id"])!=(metadata["scenario_id"],metadata["round_id"]):
            raise ValueError(f"Checkpoint identifiers disagree: {path}")
    for fitted in [diagnostics["cp_full_fit"],*diagnostics["cp_oof_fits"]]:
        if not fitted["success"] or fitted["minimum_domain_rate"] < -1e-6:
            raise ValueError(f"CP failed convergence or positivity: {path}")
    return prices, errors, rows, diagnostics, metadata

