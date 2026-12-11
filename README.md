# When Does Demand Recovery Improve Pricing with Censored Sales?

A Replication and Extension of *Offline Feature-Based Pricing Under Censored Demand: A Causal Inference Approach*

**[Final Report (PDF)](docs/final_report.pdf)**


## Authors

Jianyu Kong<sup>&#42;,†</sup>, Yutong Hou<sup>&#42;</sup>, Qiuyi Peng<sup>&#42;</sup>, Zhihong Wang<sup>&#42;</sup>, Ruotong Xu<sup>&#42;</sup>, Pengfei Zhan<sup>&#42;</sup>, Aiyang Zhou<sup>&#42;</sup>

*School of Data Science, The Chinese University of Hong Kong, Shenzhen*

<sup>&#42;</sup> All authors contributed equally to this work. The team leader is listed first, followed by the remaining authors in alphabetical order by surname.

<sup>†</sup> Corresponding author: [jianyukong@link.cuhk.edu.cn](mailto:jianyukong@link.cuhk.edu.cn).

## Overview

This project investigates when demand recovery improves offline feature-based pricing under inventory-induced censoring. We replicate the numerical framework of Tang et al. (2025), retaining the doubly robust (DR) pricing procedure, and study how censoring intensity, group imbalance and recovery-model specification affect demand estimation and downstream profit. We compare a naive sales-based benchmark, random survival forest (RSF) recovery and censored Poisson (CP) recovery against an oracle policy in simulated markets.

The archived numerical results are provided alongside the implementations. A local integration check exercised one representative training round per experiment. The full 100-round experiments were not rerun during integration; see [reproducibility notes](docs/REPRODUCIBILITY.md) for the validation scope and limitations.

## Experiments

| Experiment | Research question | Entry point | Archived results |
|---|---|---|---|
| E0 | Baseline replication | `run_e0.py` | [`reference_results/e0`](reference_results/e0) |
| E1 | Overall censoring | `run_scenario.py` (S01–S05) | [`reference_results/e1`](reference_results/e1) |
| E2 | Group imbalance | `run_scenario.py` (S06–S09; reuse S03) | [`reference_results/e2`](reference_results/e2) |
| E3 | Joint effects | `experiments.e3.run` (nine scenarios) | [`experiments/e3/reference`](experiments/e3/reference) |
| E4.1 | Alternative demand recovery | `experiments.e41.run` (five scenarios) | [`experiments/e41/reference`](experiments/e41/reference) |
| E4.2 | Negative binomial demand | [`Task5_E42_100rounds.ipynb`](experiments/e42/Task5_E42_100rounds.ipynb) (S14–S18) | [`reference_results/e42`](reference_results/e42) |

## Repository layout

```text
pricing_sim/       Shared v4 data generation, recovery, Q/DR pricing and evaluation
config/            Original v4 experiment configurations
methods/           Example method interface
scripts/           Analysis, validation and plotting utilities
tests/             Baseline tests
investigation/     Historical diagnostics and sensitivity analyses
experiments/e3/    Joint censoring experiments (v4 extension)
experiments/e41/   Censored Poisson comparison (v4 extension)
experiments/e42/   Independent NB implementation and official notebook
reference_results/ Archived E0, E1, E2 and E4.2 results
docs/              Reproducibility, provenance and historical documentation
```

## Installation

Use separate Python environments for the shared v4 experiments and E4.2. Python 3.11 is recommended for the archived E3/E4.1 environment and its Python-version-sensitive AST check. From the repository root:

```bash
python -m venv .venv-v4
# Linux / macOS
source .venv-v4/bin/activate
# Windows PowerShell (instead of source): .\.venv-v4\Scripts\Activate.ps1
python -m pip install -r requirements-reproduction.txt
```

The original `requirements.lock` records the environment used by the archived E0/E1/E2 suite, including its Python version; it is **not** a pip-installable requirements file. The recommended Python 3.11 profile uses the original E3/E4.1 dependency pins and pytest. Numerical results may vary across dependency versions. For the historical presentation-generation script only, optionally install `requirements-visualization.txt` in this environment.

## Data

E0 and E1–E4.1 generate synthetic observations with the original seeds and configuration; E3/E4.1 can explicitly select `--data-source generator`. No real customer data is required. Their optional shared frozen scenario CSV release is not included in the code package; use the generator unless you have the matching release. The separate `demand-recovery-pricing-frozen-data.zip` contains the archived E0 datasets and the independent E4.2 dataset release (v2.0.0). Extract both ZIPs into the same parent directory to restore `data/e0/` and `experiments/e42/data/` under this repository. E4.2 requires its own frozen dataset and must not use the v4 generator as a replacement. See [data instructions](docs/REPRODUCIBILITY.md#data-and-output-management).

## Quick checks

From the repository root, with the v4 environment active:

```bash
python -m pricing_sim.integrity
python -m pytest tests -q
python -m unittest experiments.e3.tests experiments.e41.tests -v
python -m experiments.e3.check --data-source generator
python -m experiments.e41.check --data-source generator
```

Do not regenerate integrity manifests or disable integrity checks to resolve source-version differences. A single-round E0 smoke run is available using `python run_e0.py --rounds 1 --output results/e0-smoke`.

## Reproducing the experiments

The commands below use the original settings and 100 rounds. New output directories are ignored by Git. Use fresh output directories for E0 and when changing runtime or data for the extension modules.

### E0: Baseline replication

```bash
python run_e0.py --rounds 100 --output results/e0
```

### E1: Overall censoring

Linux/macOS shell:

```bash
for s in S01 S02 S03 S04 S05; do
  python run_scenario.py --scenario "$s" --rounds 100 --output "results/E1/$s"
done
python scripts/summarize_experiment.py --results results/E1 --experiment E1 --csv results/E1/summary.csv
python scripts/recovery_oof.py --experiment E1 --rounds 100 --csv results/E1/recovery_oof.csv
python scripts/plot_e1.py
```

On Windows PowerShell, replace the shell loop with:

```powershell
foreach ($s in @('S01','S02','S03','S04','S05')) {
  python run_scenario.py --scenario $s --rounds 100 --output "results/E1/$s"
}
```

### E2: Censoring imbalance

Run S06–S09 using the same entry point and reuse the S03 output from E1 (or run S03 separately if E1 has not been run). For a fresh E2 output directory, the following command includes S03 so the E2 experiment is standalone:

```bash
for s in S03 S06 S07 S08 S09; do
  python run_scenario.py --scenario "$s" --rounds 100 --output "results/E2/$s"
done
python scripts/summarize_experiment.py --results results/E2 --experiment E2 --csv results/E2/summary.csv
python scripts/recovery_oof.py --experiment E2 --rounds 100 --csv results/E2/recovery_oof.csv
```

Windows users can use the same PowerShell loop syntax as E1 with the E2 scenarios and directory. The supplied E2 archive contains results for S06–S09; the S03 reference is in E1.

### E3: Joint effects

```bash
python -m experiments.e3.run --rounds 100 --workers 1 --data-source generator --output results/e3
python -m experiments.e3.check --results results/e3 --compare-reference
```

### E4.1: Alternative recovery

```bash
python -m experiments.e41.run --rounds 100 --workers 1 --data-source generator --output results/e41
python -m experiments.e41.check --results results/e41 --compare-reference
```

For a pilot run, set `--rounds 1` and use a different output directory (E3 runs all nine scenarios; E4.1 runs all five). For E3/E4.1 options, result checks and historical validation, see their module READMEs. Increase workers only as memory and CPU resources permit.

### E4.2: Distributional robustness

After extracting the frozen data, deactivate the v4 environment and start a separate Python 3.11 environment. From the repository root:

```bash
cd experiments/e42
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell (instead of source): .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-notebook.txt
python -m notebook Task5_E42_100rounds.ipynb
```

Use the kernel from this environment and run the notebook cells in order. The first three code cells check the dataset, define the CP model and run a representative smoke test. The next cell runs all 500 scenario-round tasks with resumable checkpoints, followed by result aggregation and paired tests. Keep the original configuration and data manifest. `train.py` alone is not the official three-method E4.2 entry point.

## Results and interpretation

The archived E0 comparison yields profit ratios of approximately 98.8735% (naive) and 99.0806% (censoring-aware), consistent with the final presentation. Archived E1–E4.2 results are separated from newly generated output. Profit ratios in the raw CSVs are fractions where indicated by the source format; multiply by 100 for percentage reporting. Demand recovery accuracy and economic performance need not improve together.

## Original paper and attribution

Tang, J., Qi, Z., Fang, E., & Shi, C. (2025). Offline Feature-Based Pricing Under Censored Demand: A Causal Inference Approach. *Manufacturing & Service Operations Management*, 27(2), 535–553. [https://doi.org/10.1287/msom.2024.1061](https://doi.org/10.1287/msom.2024.1061).

The original v4 documentation attributes portions of the baseline to `RoxyisOrange/offline-pricing-baseline`. The imported source and attribution are preserved; see [provenance](docs/source_manifest.json) and [historical baseline notes](docs/baseline_v4/README.md).

## Acknowledgments

This work was completed as the final project for MDS 5115 (Big Data Modeling and Management) at The Chinese University of Hong Kong, Shenzhen (AY 2026–27, Term 1).

## License

The project-authored software is provided under the [MIT License](LICENSE). Any pre-existing code remains subject to its applicable license or permissions. The original paper and separately distributed data are not covered by the software license.
