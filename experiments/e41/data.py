"""Read shared frozen CSVs, or call the unchanged original v4 generator API."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from .common import ROOT, SCENARIOS, TRAIN_COLUMNS, TEST_COLUMNS, check_frame, digest, json_digest


class E41Data:
    def __init__(self, root: Path | None = None, source: str = "auto"):
        explicit = root is not None
        self.root = (ROOT / "data" if root is None else Path(root)).resolve()
        manifest_path = self.root / "metadata/manifest.json"
        if source == "auto":
            source = "csv" if manifest_path.is_file() or explicit else "generator"
        if source not in ("csv", "generator"):
            raise ValueError("data source must be auto, csv or generator")
        if source == "generator" and explicit:
            raise ValueError("--data is only applicable to frozen CSV input")
        self.source = source
        if source == "csv":
            payload = manifest_path.read_bytes()
            self.manifest = json.loads(payload)
            m = self.manifest
            if (m["generator_sha256"] != digest(ROOT / "pricing_sim/scenarios.py") or
                m["config_paper_sha256"] != digest(ROOT / "config/paper.yaml") or
                m["censor_indicator"] != "delta = 1(D <= Y)" or
                m["master_seed"] != 20261127 or
                m["n_train_each"] != 2000 or m["n_test_each"] != 2000 or
                m["training_columns"] != list(TRAIN_COLUMNS) or
                m["shared_test_columns"] != list(TEST_COLUMNS)):
                raise ValueError("Frozen data definition differs from the original v4")
            self.files = m["files"]
            catalog = self._read("metadata/scenario_manifest.csv").set_index("scenario_id", verify_integrity=True)
            from pricing_sim.scenarios import SCENARIOS as shared
            for sid in SCENARIOS:
                row, expected = catalog.loc[sid], shared[sid]
                if (row.market, row.target_low_pct, row.target_high_pct, row.n_train, row.n_test, row.rounds) != (
                        "poisson", expected.low, expected.high, 2000, 2000, 100):
                    raise ValueError(f"Wrong frozen scenario definition: {sid}")
            self.catalog = catalog
            self.identity = {"source": "csv", "dataset_version": m["dataset_version"],
                             "dataset_sha256": m["dataset_sha256"],
                             "manifest_sha256": hashlib.sha256(payload).hexdigest()}
        else:
            self.identity = {"source": "generator", "master_seed": 20261127,
                             "generator_sha256": digest(ROOT / "pricing_sim/scenarios.py")}
            self.identity["dataset_signature"] = json_digest(self.identity)

    def _read(self, relative: str):
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or path.as_posix() not in self.files:
            raise ValueError(f"CSV path absent from frozen manifest: {relative}")
        payload = (self.root / path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.files[path.as_posix()]:
            raise ValueError(f"Frozen file hash differs: {relative}")
        return pd.read_csv(io.BytesIO(payload), float_precision="round_trip")

    @staticmethod
    def _round(round_id):
        if type(round_id) is not int or not 1 <= round_id <= 100:
            raise ValueError("round_id must be an integer in 1..100")
        return round_id

    def train(self, sid: str, round_id: int):
        self._round(round_id)
        if sid not in SCENARIOS:
            raise ValueError(f"Not an E4.1 scenario: {sid}")
        if self.source == "csv":
            frame = self._read(f"{self.catalog.loc[sid, 'train_path']}/train_{round_id:03}.csv")
        else:
            from data_loader import load_train
            frame = load_train(sid, round_id).copy()
        check_frame(frame, training=True)
        return frame

    def test(self, round_id: int):
        self._round(round_id)
        if self.source == "csv":
            directories = self.catalog.loc[list(SCENARIOS), "test_path"].unique()
            if len(directories) != 1:
                raise ValueError("E4.1 scenarios do not use one shared test directory")
            frame = self._read(f"{directories[0]}/test_{round_id:03}.csv")
        else:
            from data_loader import load_round
            frame = load_round(round_id).copy()
        check_frame(frame, training=False)
        return frame
