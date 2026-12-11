# Local integration validation

Executed on Python 3.13.5 using the original formal settings (not the historical pinned environments). The full 100-round experiments were **not** repeated.

| Check | Result | Scope |
|---|---|---|
| Shared v4 integrity | Pass | 17 original shared hashes |
| E3 / E4.1 baseline and generator checks | Pass | All 18 baseline requirements each; all 9 E3 and 5 E4.1 scenarios at round 1 |
| Baseline pytest suite | 15/15 pass | Includes a reduced end-to-end simulation |
| E3/E4.1 contract tests | 14/15 pass | E3 7/7, E4.1 7/8; one Python-version-sensitive AST check |
| E4.1 AST diagnostic | Match | Original class source is byte-identical to its submitted ZIP; Python 3.11-style serialization reproduces the reference hash |
| E0 | Pass | Full-config round 1, original CLI |
| E1 | Pass | S01, round 1, original CLI |
| E2 | Pass | S06, round 1, original CLI |
| E3 | Pass | S02, round 1, original `run_cell`, checkpoint validated; 9 metric rows |
| E4.1 | Pass | S01, round 1, original `run_cell`, checkpoint validated; 12 metric rows, CP converged |
| E4.2 | Pass | S14, round 1, first three original notebook code cells, 12 metric rows, CP converged |

The E3/E4.1 full-grid CLI (all scenarios, summarization, plots) was not rerun end-to-end during this integration. Their original reference files and historical validation records are preserved. E4.2's 500-task notebook loop was not rerun. No actual training parameters or archived numerical results were changed. Single-round outputs are local smoke-test evidence, not reported final results.

The Python 3.13 AST hash (`3340eba888bbcf80c14447a067a6dca490e9c63454dc6f12305487c357d4e7fe`) differs from the Python 3.11 archive hash (`caefc606e8a8ef1ef6cea5a5be9c7af67902eaad048bea2d098f995ed3227d4b`); a diagnostic reproduces the latter using the older AST serialization conventions. The original test remains intact and should be rerun under Python 3.11.
