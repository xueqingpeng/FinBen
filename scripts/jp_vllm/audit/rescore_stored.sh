#!/bin/bash
# Scores the stored answers of a run again with the current task files: results.json and samples_*.jsonl of every model, written to OUT.
#   rescore_stored.sh RUN_DIR OUT_DIR [key ...]      no server, no request; datasets at the revisions pinned in eval_jp.py
source "$(dirname "$(readlink -f "$0")")/../env.sh"; H=$(dirname "$(readlink -f "$0")")/..; R=$(readlink -f "$1"); mkdir -p "$2"; O=$(readlink -f "$2"); shift 2
[ $# -gt 0 ] || set -- $(grep -v '^#' "$H/models.tsv" | cut -f1)
export HF_HOME=$(mktemp -d) HF_TOKEN_PATH PYTHONDONTWRITEBYTECODE=1; trap 'rm -rf "$HF_HOME"' EXIT; PY=$LMEVAL_ENV/bin/python
"$PY" "$H/eval_jp.py" --resolve-datasets "$O/datasets.json" > /dev/null || exit 1
one() { local m=$1 repo parser samp len tasks; IFS=$'\t' read -r _ _ _ repo _ parser samp _ _ len _ tasks < <(awk -F'\t' -v k="$m" '$1==k' "$H/models.tsv")
  mkdir -p "$O/$m"; ln -sfn "$R/$m/responses.jsonl" "$O/$m/responses.jsonl"; [ "$tasks" = all ] && tasks=JFICR_gen+JFTE+JFKAI_gen
  go() { "$PY" "$H/eval_jp.py" --stored-only --base-url http://127.0.0.1:9/v1/chat/completions --model "$repo" --out "$O/$m" --datasets "$O/datasets.json" --seed "$SEED" "$@" >> "$O/$m/rescore.log" 2>&1; }
  : > "$O/$m/rescore.log"
  if [ "$parser" != - ]; then go --max-gen-toks "$MAX_GEN_TOKS" --sampling "$samp" --tasks ${tasks//+/ }
  elif [ "$m" = llama4-maverick ]; then go --max-gen-toks 0 --context "$len" --tasks JFICR_gen JFTE && go --max-gen-toks 1024 --context "$len" --tasks JFKAI_gen   # JF-KAI limit 1,024
  else go --max-gen-toks 0 --context "$len" --tasks ${tasks//+/ }; fi && rm "$O/$m/responses.jsonl" && echo "$m OK, $(grep -h 'without a stored' "$O/$m/rescore.log" | cut -d: -f2 | xargs) not stored" || { echo "$m FAILED"; tail -4 "$O/$m/rescore.log"; }; }
one "$1"; shift; for m in "$@"; do one "$m" & while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-4}" ]; do sleep .2; done; done; wait
