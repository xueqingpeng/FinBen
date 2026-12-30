#!/bin/bash
# EBISU on vLLM. Nothing is pushed or uploaded.
#   ./submit.sh setup | download                 once
#   RUN_ID=smoke LIMIT=20 ONE_JOB=1 ./submit.sh run   first 20 rows per task, all models in one job
#   TASKS=JFICR_gen ...                          one task only; a later run with the same RUN_ID adds the other
#   RUN_ID=full-1 ./submit.sh run [key ...]      all rows, all models of models.tsv (or the given keys)
#   DECODING=recommended SEED=1 ...              sampling as in the model cards (models.tsv) instead of greedy
#   PARTITION=gpu_devel GPU=h200 ...             GPU type, needed where a partition mixes them: the GPT-OSS-Swallow weights (42 GB) do not fit on a 32 GB card
#   TASKS=JFKAI_gen DIRECT_MAX_GEN_TOKS=1024 ... another output limit for models that answer directly (default: the task YAMLs)
#   AFTER=<job>[:<job>] ...                      start after these jobs (to stay within a number of GPUs)
#   RUN_ID=full-1 ./submit.sh summary            tables from the finished models
# A new RUN_ID takes the dataset revisions pinned in eval_jp.py (TASKS); an existing one keeps its own and resumes.
set -euo pipefail
export HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/env.sh"; mkdir -p "$EBISU_ROOT/logs"
L=$EBISU_ROOT/logs/%x-%j.out
case "${1:-}" in
  setup|download) sbatch --output="$L" --export=ALL "$HERE/$1.sbatch" ;;
  run) shift; : "${RUN_ID:?}"; R=$EBISU_ROOT/results/$RUN_ID; mkdir -p "$R"
    case "$DECODING" in greedy|recommended) ;; *) echo "DECODING is greedy or recommended"; exit 2 ;; esac
    D="$DECODING seed=$SEED"; [ -f "$R/decoding" ] || { [ -f "$R/datasets.json" ] && echo "greedy seed=1234" || echo "$D"; } > "$R/decoding"
    [ "$(cat "$R/decoding")" = "$D" ] || { echo "$RUN_ID was started with: $(cat "$R/decoding"); use a new RUN_ID"; exit 2; }
    "$LMEVAL_ENV/bin/python" "$HERE/eval_jp.py" --resolve-datasets "$R/datasets.json" > /dev/null
    [ $# -gt 0 ] || set -- $(grep -v '^#' "$HERE/models.tsv" | cut -f1)
    [ -z "${ONE_JOB:-}" ] || set -- "$(IFS=+; echo "$*")"
    for k in "$@"; do
      n=$(for m in ${k//+/ }; do awk -F'\t' -v k="$m" '$1==k{print $9}' "$HERE/models.tsv"; done | sort -n | tail -1)
      [ -n "$n" ] || { echo "unknown model $k"; exit 2; }
      MODEL_KEYS=$k sbatch --job-name="ebisu-$RUN_ID" --output="$L" --partition="${PARTITION:-gpu_b200}" --time="${TIME:-02:00:00}" --gpus="${GPU:+$GPU:}$n" ${AFTER:+--dependency=afterany:$AFTER} --mem="$((80 * n))G" --export=ALL "$HERE/run.sbatch"
    done ;;
  summary) "$LMEVAL_ENV/bin/python" "$HERE/summarize.py" "$EBISU_ROOT/results/${RUN_ID:?}" --models "$HERE/models.tsv" ;;
  *) sed -n 2,13p "$0"; exit 2 ;;
esac
