"""E3 identifiers and integration checks. Never writes to shared E0 files."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np

MODULE = Path(__file__).resolve().parent
ROOT = MODULE.parents[1]
GRID = (("S02", "S10", "S11"), ("S03", "S06", "S07"), ("S04", "S12", "S13"))
SCENARIOS = tuple(sid for row in GRID for sid in row)
METHODS = ("oracle", "naive", "censoring_aware")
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
        raise RuntimeError("E3 requires the specified original v4 E0 files. Version differences: " + ", ".join(problems) +
                           ". Do not overwrite shared files or bypass this check; ask the integrator to review the base version.")
    require_intact(ROOT)
    if tuple(EXPERIMENTS["E3"]) != SCENARIOS or MASTER_SEED != 20261127:
        raise ValueError("E3 grid or fixed master seed differs from v4")
    for i, row in enumerate(GRID):
        for j, sid in enumerate(row):
            scenario = catalog[sid]
            r, g = (30, 50, 70)[i], (0, 10, 20)[j]
            if (scenario.market, scenario.low, scenario.high) != ("poisson", r-g, r+g):
                raise ValueError(f"Wrong E3 grid coordinates: {sid}")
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


def load_checkpoint(path: Path, signature: str | None = None):
    with np.load(path, allow_pickle=False) as saved:
        prices = saved["prices"].copy()
        errors = saved["recovery_errors"].copy()
        metadata = json.loads(saved["metadata"].item())
        rows = json.loads(saved["metrics"].item())
    if prices.shape != (2000, 3) or not np.isfinite(prices).all() or not ((prices >= 0) & (prices <= 1)).all():
        raise ValueError(f"Invalid saved prices: {path}")
    if errors.shape != (2, 2000) or not np.array_equal(np.isfinite(errors[0]), np.isfinite(errors[1])):
        raise ValueError(f"Recovery populations differ: {path}")
    if signature is not None and metadata["run_signature"] != signature:
        raise ValueError(f"Checkpoint belongs to another run: {path}")
    keys = {(r["group"], r["method"]) for r in rows}
    if len(rows) != 9 or keys != {(g, m) for g in GROUPS for m in METHODS}:
        raise ValueError(f"Checkpoint is incomplete: {path}")
    for row in rows:
        if (row["scenario_id"], row["round_id"]) != (metadata["scenario_id"], metadata["round_id"]):
            raise ValueError(f"Checkpoint identifiers differ: {path}")
        for metric in PRIMARY_METRICS:
            if metric == "demand_mae" and row["method"] == "oracle":
                continue
            if row[metric] is None or not np.isfinite(row[metric]):
                raise ValueError(f"Checkpoint has missing metric: {path}, {metric}")
    return prices, errors, metadata, rows
