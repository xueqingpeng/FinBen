#!/bin/bash
# KAI scores from the finished answers; port 9 is dead, so nothing can be generated
source "$(dirname "$(readlink -f "$0")")/../env.sh"; H=$EBISU_ROOT/FinBen/scripts/jp_vllm; R=$EBISU_ROOT/results/full-rec-1
export HF_HOME=$(mktemp -d) HF_TOKEN_PATH
one() { m=$1; IFS=$'\t' read -r _ _ _ repo _ parser samp _ < <(awk -F'\t' -v k=$m '$1==k' $H/models.tsv)
  g=0; if [ "$parser" != - ]; then g=16384; else samp=; [ $m = llama4-maverick ] && g=1024; fi
  "$LMEVAL_ENV/bin/python" $H/eval_jp.py --base-url http://127.0.0.1:9/v1/chat/completions --model "$repo" --out $R/$m --datasets $R/datasets.json --max-gen-toks $g --seed 1234 --sampling "$samp" --tasks JFKAI_gen > $R/$m/score_kai.log 2>&1 && echo "$m $(grep ^JFKAI $R/$m/score_kai.log)" || { echo "$m FAILED"; tail -3 $R/$m/score_kai.log; }; }
one "$1"; shift; for m in "$@"; do one $m & while [ $(jobs -rp | wc -l) -ge 7 ]; do sleep .3; done; done; wait
