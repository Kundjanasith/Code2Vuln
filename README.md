# Code2Vuln: replication package

Dataset, splits, model predictions and scripts for "Can Code Models Describe Vulnerabilities in Unseen Projects? An
Empirical Study of Data Leakage in PyPI Benchmarks".

## Contents
| Path | Content |
|---|---|
| `data/functions.jsonl.gz` | Function pairs extracted from fix commits, before tier filtering and deduplication |
| `data/advisories.jsonl.gz`, `data/commit_log.jsonl.gz` | OSV PyPI advisories with fix commits; extraction log |
| `data/splits/{random,repo_disjoint,temporal}/` | Final train/valid/test splits |
| `predictions/<run>/` | Test predictions, metrics, run configuration and loss history of 31 runs |
| `results/` | RQ1 outputs, baselines, aggregated statistics, additional analyses |
| `scripts/` | Collection, splitting, training, evaluation, statistics, tables and figures |
| `paper/` | Generated tables and figures |

## Reproduce the reported numbers (no GPU)
    pip install -r requirements.txt   # requirements-kaggle.txt: the environment used for training; add matplotlib for figures
    gunzip -k data/*.gz data/splits/*/*.gz
    python scripts/aggregate.py --runs predictions --out results/rq2
    python scripts/make_tables.py --runs predictions --out paper/tables
    python scripts/make_figures.py --data data --runs predictions --out paper/figures
    python scripts/extra_analyses.py   # needs MITRE CWE v5.0 XML as data/cwe/cwec_v5.0.xml (https://cwe.mitre.org/data/downloads.html)

Train again with `SPLITS=data/splits bash scripts/run_v100.sh main` (also `ablation`, `rq5`, `llm`). Model checkpoints are
not included. The `llm` runs and ablation seeds 2-3 were not run. `leakage_check.py` audits the earlier benchmark, whose
CSV is not included; its output is `results/leakage_check.txt`.

## Third-party material
Advisory text comes from OSV (https://osv.dev) and code excerpts from the GitHub repositories named in each row
(`repo`, `fix_commit`). They remain under their original licences. The data contain vulnerable code and example
key strings published in those sources; use for research only.
