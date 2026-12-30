#!/bin/bash
# The harness itself on stored answers (port 9 is dead: nothing can be generated), in a scratch copy
source "$(dirname "$(readlink -f "$0")")/../env.sh"; H=$EBISU_ROOT/FinBen/scripts/jp_vllm; R=$EBISU_ROOT/results/full-rec-1; W=$(mktemp -d); export HF_HOME=$W/hf HF_TOKEN_PATH
one() { mkdir $W/$1; cp $R/$1/responses.jsonl $W/$1/; "$LMEVAL_ENV/bin/python" $H/eval_jp.py --base-url http://127.0.0.1:9/v1/chat/completions --model "$2" --out $W/$1 --datasets $R/datasets.json --max-gen-toks $3 --seed 1234 --sampling "$4" --tasks JFTE 2>&1 | grep -E '^JFTE|Error' | sed "s/^/$1 /"; cmp $W/$1/samples_JFTE.jsonl $R/$1/samples_JFTE.jsonl && echo "$1 samples identical"; }
one gptoss-rl tokyotech-llm/GPT-OSS-Swallow-20B-RL-v0.2 16384 temperature=1.0,top_p=1.0
one qwen3-235b Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 0 ""
one llama4-maverick meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8 0 ""
