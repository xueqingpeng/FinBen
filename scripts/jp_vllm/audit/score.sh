#!/bin/bash
# Score finished responses of a run without a server: port 9 is dead, so a request that was not already answered fails.
source "$(dirname "$(readlink -f "$0")")/../env.sh"; H=$EBISU_ROOT/FinBen/scripts/jp_vllm; R=$EBISU_ROOT/results/$1; shift
"$LMEVAL_ENV/bin/python" "$H/eval_jp.py" --resolve-datasets "$R/datasets.json" > /dev/null
export HF_HOME=$(mktemp -d); rc=0
one() { "$LMEVAL_ENV/bin/python" "$H/eval_jp.py" --base-url http://127.0.0.1:9/ --model "$2" --out "$R/$1" --datasets "$R/datasets.json" --limit 20 > "$R/$1/score.log" 2>&1 && echo "$1 $(grep -E '^JFKAI' "$R/$1/score.log")" || { echo "$1 FAILED"; tail -3 "$R/$1/score.log"; }; }
for k in "$@"; do one "$k" "$(awk -F'\t' -v k="$k" '$1==k{print $4}' "$H/models.tsv")"; done
