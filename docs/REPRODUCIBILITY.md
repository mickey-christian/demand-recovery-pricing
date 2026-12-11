# Reproducibility notes

## Experiment versions

The shared v4 baseline is byte-for-byte preserved for all 17 files in its original `integrity.json`; both extension modules require 18 matching baseline files. E4.2 retains its independent implementation, fixed seed manifest and notebook code. E0–E4.1 use `delta = 1(D <= Y)`, while E4.2 uses `delta = 1(S < Y)`; the configurations also differ. Interpret cross-market comparisons with these implementation differences in mind. This repository does not harmonize the algorithms or re-estimate the archived results.

Historical E0–E2 results record a Python 3.12 environment; E3/E4.1 record Python 3.11.7 with the exact versions in `requirements-tested.txt`. E4.2 declares its own pins in `requirements.txt`. The local integration checks were executed under Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and PyYAML 6.0.3, not in the historical pinned environments. Do not interpret these checks as exact numerical reproduction.

## Data and output management

The code package intentionally does not include the large frozen datasets, checkpoints or record-level prediction archives. The separate `demand-recovery-pricing-frozen-data.zip` restores both the original E0 frozen archive (`data/e0/`) and E4.2's v2.0.0 release (`experiments/e42/data/`). The E0 CLI and v4 scenario generator use deterministic on-the-fly generation; the E0 frozen dataset is retained as archival evidence. E3/E4.1 support a separate optional frozen scenario release, which is not supplied in this package. Their generator mode is supported and checked.

The independent E4.2 dataset is verified by its loader. Its release manifest SHA-256 is `a896f4bd54d582eb3a55c472fc2cba8597b0979bdc2e47cb7f054d78c2355dd3`. The original notebook checks this release's version, fixed training configuration and fit seeds. Run the notebook in `experiments/e42/`; the root `pricing_sim` package is not interchangeable with the local E4.2 package.

The data ZIP should be distributed as a separate release asset or other approved data download when the repository is published; the public URL does not yet exist. Do not commit the uncompressed data directory or intermediate checkpoints. Results from new runs belong in `results/` or `experiments/e42/results/`; archived results are in `reference_results/` or the original extension `reference/` directories.

## Local integration checks

See [validation report](VALIDATION.md) for the actual checks performed. A source-level check of the E4.1 estimator failed on Python 3.13 because `ast.dump` has a changed serialization format. The original estimator file, original test and expected hash are unchanged. A separate diagnostic using Python 3.11-style serialization (including empty fields and excluding the newer `type_params` field) reproduced the original AST hash exactly. Run the original test in the recommended Python 3.11 environment; no historical hash has been overwritten.

The archived official E0 CSV agrees with the final presentation, but its run manifest records raw configuration SHA-256 `8f733646826feffbd7863666307016e4137d083d0d35d8f555c705d1a702857f`, whereas the supplied v4 `config/paper.yaml` has SHA-256 `e30291ff21059f2e8c4646168dea82003983981b853556b39e9d9fc60dc419c1`. The exact historical E0 configuration bytes were not found in the supplied archives. This difference may reflect a serialization or configuration change; the exact cause is not established. The E1/E2 canonical parsed configuration digest matches `e3c56bf747e61ca2` in the archived fingerprints. The original shared v4 configuration is retained for reproduction; do not rewrite the archived E0 manifest.

## Source provenance and maintenance

`source_manifest.json` documents original imported hashes. `release_changes.json` documents the few local portability and path-redaction edits, including new hashes. The original E3/E4.1 `package_manifest.json` files remain records of their incoming archives and will not match the four deliberately sanitized log files; their original algorithm, reference and shared-baseline hashes remain intact. Older documentation in `baseline_v4/` and module READMEs describes prior layouts and experiments; the root README is the current run guide. Historical files are retained as evidence, not as a new claim of reproducibility.

## Frozen-data archive checksum

`demand-recovery-pricing-frozen-data.zip` (239,851,333 bytes), SHA-256: `3f615050765824238932532b48c3755cd559af449bdae25055cd9f6f79857593`.
