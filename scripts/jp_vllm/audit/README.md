# Checks and extra metrics for the EBISU runs

These scripts read a finished run in `$EBISU_ROOT/results/` and call no model. Source `../env.sh` first: it sets `EBISU_ROOT`, which must contain this repository as `FinBen/`, a `finlm_eval/` checkout and `results/`.

| file | what it does |
|---|---|
| `full_metrics.py` | JF-ICR / JF-KAI accuracy, Macro-F1, baselines, and JF-TE scores -> `metrics_all.md` |
| `te_nested_official.py` | JF-TE with the official metric (`term_nested_agg`): writes the scores into `results.json`, `te_nested.md`, `te_nested_docs/` |
| `te_nested.py`, `te_nested_1to1.py`, `te_trials.py` | earlier trials of nested-term metrics, replaced by the official one |
| `icr_100_129.py` | the duplicate pair 100 / 129 of JF-ICR; only for runs on the older 303 rows |
| `merge_176.py` | puts the rerun of JF-ICR id 176 into the run; writes only with `--apply` |
| `rescore_te_f1.py`, `rescore_ci.sh`, `score.sh`, `check_harness_te.sh` | rescore stored answers without a server |
| `render_prompts.py`, `render/` | text that each chat template puts around the query |
| `audit.py` | recomputes the tables from the stored requests and answers, compares them, and writes `audit_parts/` |
| `audit_build.py` | joins `audit_parts/` and `$EBISU_ROOT/kai/audit_text.md` into `audit_final.md`; `audit_text.md` is not in this repository because it discusses unpublished results |
