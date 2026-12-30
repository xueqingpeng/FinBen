#!/bin/bash
# MODEL_KEYS ("a+b": sbatch splits --export on commas) one after the other on one GPU: vLLM server on localhost, then both tasks
# through finlm_eval. Resumable: finished requests are not sent again. A model that fails does not stop the next one.
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
set -uo pipefail
source "${HERE:?submit with submit.sh run}/env.sh"
export OPENAI_API_KEY=sk-$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n') HF_HOME=$(mktemp -d)
command -v nvcc >/dev/null || export CUDA_HOME=$EBISU_BASE/tools/cuda130/nvidia/cu13

run_model() (
  set -euo pipefail
  IFS=$'\t' read -r KEY CHAIN STAGE REPO REV PARSER SAMPLING PROMPT GPUS LEN ENVN MTASKS < <(awk -F'\t' -v k="$1" '$1==k' "$HERE/models.tsv")
  [ "$DECODING" = recommended ] && [ "$SAMPLING" != - ] || SAMPLING=
  # models without a reasoning parser answer directly: greedy and the token limits of the task YAMLs
  GEN=$MAX_GEN_TOKS X=(); if [ "$PARSER" = - ]; then GEN=${DIRECT_MAX_GEN_TOKS:-0}; else X+=(--reasoning-parser "$PARSER"); LEN=$MAX_MODEL_LEN; fi
  [ "$ENVN" = new ] || { SERVE_ENV=$SERVE_ENV_QWEN1; X+=(--trust-remote-code); export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1; }  # QWenLMHeadModel, removed in vllm 0.23
  case "$PROMPT" in -) ;; nothink) X+=(--default-chat-template-kwargs '{"enable_thinking": false}') ;; *) X+=(--chat-template "$HERE/templates/$PROMPT.jinja") ;; esac
  [ "$GPUS" = 1 ] || X+=(--tensor-parallel-size "$GPUS")
  case "$REPO" in
    *Llama-4*) X+=(--limit-mm-per-prompt '{"image":0}') ;;
    *DeepSeek-V3.2) X+=(--tokenizer-mode deepseek_v32); GPU_UTIL=${GPU_UTIL:-0.95} CONCURRENCY=16 ;;  # chat mode (no thinking); 157 of 179 GiB per GPU are weights
  esac
  [ "$MTASKS" = all ] && MTASKS="JFICR_gen+JFTE+JFKAI_gen"
  T=(); for t in ${MTASKS//+/ }; do [ -z "${TASKS:-}" ] || [[ " $TASKS " = *" $t "* ]] && T+=("$t"); done
  [ ${#T[@]} -gt 0 ] || { echo "$KEY: none of these tasks"; exit 0; }
  T0=$SECONDS; W=$EBISU_SCRATCH/weights/${REPO##*/}; OUT=$EBISU_ROOT/results/${RUN_ID:?}/$KEY; mkdir -p "$OUT"
  [ "$(cat "$W/.revision")" = "$REV" ] || { echo "weights in $W are not at $REV"; exit 2; }
  PORT=$((20000 + SLURM_JOB_ID % 10000))
  # --generation-config vllm: no sampling defaults from the repositories; decoding is what the requests say: the task YAMLs (greedy) or, with
  # DECODING=recommended, the last column of models.tsv
  SERVE=(vllm serve "$W" --served-model-name "$REPO" --host 127.0.0.1 --port "$PORT" "${X[@]}"
         --generation-config vllm --max-model-len "$LEN" --gpu-memory-utilization "${GPU_UTIL:-0.9}" --seed 0)
  ( export PATH=$SERVE_ENV/bin:$PATH HF_HUB_OFFLINE=1 VLLM_API_KEY=$OPENAI_API_KEY; exec "${SERVE[@]}" ) > "$OUT/vllm.log" 2>&1 &
  V=$!; trap 'kill $V 2>/dev/null; wait $V 2>/dev/null || true' EXIT
  until curl -sf -H "Authorization: Bearer $OPENAI_API_KEY" "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
    kill -0 $V 2>/dev/null || { echo "$KEY: vLLM died"; tail -40 "$OUT/vllm.log"; exit 1; }; sleep 3
  done
  echo "$KEY: vLLM up after $((SECONDS - T0))s"
  EVAL=("$LMEVAL_ENV/bin/python" "$HERE/eval_jp.py" --base-url "http://127.0.0.1:$PORT/v1/chat/completions" --model "$REPO" --out "$OUT"
        --datasets "$EBISU_ROOT/results/$RUN_ID/datasets.json" --max-gen-toks "$GEN" --context "$LEN" --concurrency "$CONCURRENCY" --seed "$SEED" --sampling "$SAMPLING" ${LIMIT:+--limit "$LIMIT"} --tasks "${T[@]}")
  "$SERVE_ENV/bin/python" - "$OUT/run.json" "$KEY" "$CHAIN" "$STAGE" "$REPO" "$REV" "${SERVE[*]}" "${EVAL[*]}" "$DECODING" "$SAMPLING" <<'P'
import importlib.metadata as m, json, os, subprocess, sys
out, key, chain, stage, repo, rev, serve, ev, decoding, sampling = sys.argv[1:]
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
json.dump({"key": key, "chain": chain, "stage": stage, "model": repo, "model_revision": rev, "job": os.environ["SLURM_JOB_ID"], "gpu": gpu,
           "versions": {p: m.version(p) for p in ("vllm", "transformers", "torch", "openai-harmony") if any(True for _ in m.distributions(name=p))},
           "finlm_eval_commit": os.environ["FINLM_EVAL_COMMIT"], "gptoss_system_date": os.environ["VLLM_SYSTEM_START_DATE"],
           "decoding": decoding, "sampling": sampling or "temperature=0", "seed": int(os.environ["SEED"]),
           "serve_command": serve, "eval_command": ev}, open(out, "w"), indent=2)
P
  "${EVAL[@]}"
  echo "$KEY: RUN OK after $((SECONDS - T0))s"
)

rc=0      # "& wait" and not "||" alone: bash ignores set -e inside a function that is part of an || list
for k in ${MODEL_KEYS//+/ }; do run_model "$k" & wait $! || { rc=1; echo "$k: FAILED"; }; done
exit $rc
