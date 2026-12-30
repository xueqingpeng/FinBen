# Checks and extra metrics for the EBISU runs

These scripts read a finished run in `$EBISU_ROOT/results/` and call no model. Source `../env.sh` first: it sets `EBISU_ROOT`, which must contain this repository as `FinBen/`, a `finlm_eval/` checkout and `results/`.

| file | what it does |
|---|---|
| `rescore_stored.sh` | scores the stored answers again with the harness and the current task files -> `results.json`, `samples_*.jsonl` in a new folder |
| `full_metrics.py` | the table `metrics_all.md` with baselines; computes accuracy and Macro-F1 with its own code and stops if `results.json` differs |
| `te_nested_official.py` | JF-TE with the official metric (`term_nested_agg`): checks `results.json`, writes `te_nested.md` and `te_nested_docs/` |
| `te_nested.py`, `te_nested_1to1.py`, `te_trials.py` | earlier trials of nested-term metrics, replaced by the official one |
| `icr_100_129.py` | the duplicate pair 100 / 129 of JF-ICR, from the older 303-row files |
| `merge_176.py` | puts the rerun of JF-ICR id 176 into the run; writes only with `--apply`; done on 2026-12-30, does not apply to the 302-row files |
| `rescore_te_f1.py`, `rescore_ci.sh`, `score.sh`, `check_harness_te.sh` | rescore stored answers without a server |
| `render_prompts.py`, `render/` | text that each chat template puts around the query |
| `audit.py` | recomputes the tables from the stored requests and answers, compares them, and writes `audit_parts/` |
| `audit_build.py` | joins `audit_parts/` and `$EBISU_ROOT/kai/audit_text.md` into `audit_final.md`; `audit_text.md` is not in this repository because it discusses unpublished results |
