#!/bin/bash
# EBISU (JF-ICR, JF-TE, JF-KAI) for one model of models.tsv on one GPU of the community queue.
# The same server and harness calls as the cluster runs of this folder, without the paths of one cluster: the repo is the working folder,
# the weights and the datasets are public and are read without a token, and every file is written below the repo.
#   sbatch scripts/jp_vllm/community.sbatch [model key]      default: qwen3-8b-nothink
# The harness driver is scripts/jp_vllm/eval_jp.py. Packages (Python 3.12): scripts/jp_vllm/requirements.txt. Nothing is installed, pushed or uploaded here.
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
set -euo pipefail
KEY=${1:-qwen3-8b-nothink}
HERE=scripts/jp_vllm
[ -f "$HERE/models.tsv" ] || { echo "start it in the root of the repo"; exit 2; }
IFS=$'\t' read -r _ CHAIN STAGE REPO REV PARSER SAMPLING PROMPT GPUS LEN ENVN MTASKS < <(awk -F'\t' -v k="$KEY" '$1==k' "$HERE/models.tsv") || true
[ -n "${REPO:-}" ] || { echo "no model $KEY in models.tsv"; exit 2; }
[ "$GPUS" = 1 ] && [ "$ENVN" = new ] || { echo "$KEY needs $GPUS GPUs or the older vLLM: not for this script"; exit 2; }

ROOT=$PWD; OUT=$ROOT/outputs/$KEY; mkdir -p "$OUT"
export HF_HOME=$ROOT/.cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export TIKTOKEN_RS_CACHE_DIR=$ROOT/.cache/tiktoken VLLM_SYSTEM_START_DATE=${VLLM_SYSTEM_START_DATE:-2026-12-27}
MAX_GEN_TOKS=${MAX_GEN_TOKS:-16384}; SEED=${SEED:-1234}; CONCURRENCY=${CONCURRENCY:-64}
T0=$SECONDS
step() { echo "[$((SECONDS - T0))s] $*"; }

# 0. the node, written first and also to the job log, so a run that stops early still says where it ran; nothing here can stop the run
{ echo "== $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-none} kernel $(uname -r) cpus $(nproc) gpus ${CUDA_VISIBLE_DEVICES:-unset}"
  echo "== memory"; free -g | head -2
  echo "== disk"; df -h . | tail -1
  echo "== gpu"; nvidia-smi
  echo "== huggingface.co: HTTP $(curl -s -o /dev/null -m 20 -w '%{http_code}' https://huggingface.co/api/models/"$REPO")"
  echo "== python"; python -VV
  python -c 'import importlib.metadata as m; print("\n".join(sorted({"%s==%s" % (d.metadata["Name"], d.version) for d in m.distributions()}, key=str.lower)))'
} 2>&1 | tee "$OUT/env.txt" || true
step "node written"

# 1. before the GPU is used: the packages, the three tasks and their rows
python "$HERE/eval_jp.py" --resolve-datasets "$OUT/datasets.json" > /dev/null
python - "$OUT/datasets.json" <<'P'
import json, sys
sys.path.insert(0, "tasks/jp")
import transformers.processing_utils  # transformers 5 loads itself again on this import: it comes before the name is set
if not hasattr(transformers, "AutoModelForVision2Seq"):  # gone in transformers 5; finlm_eval names it when it is imported
    transformers.AutoModelForVision2Seq = transformers.AutoModelForImageTextToText
import vllm, lm_eval
from lm_eval.tasks import TaskManager, get_task_dict
rev = json.load(open(sys.argv[1]))
tasks = get_task_dict([{"task": t, "dataset_kwargs": {"revision": r["revision"]}} for t, r in rev.items()],
                      TaskManager(include_path="tasks/jp", include_defaults=False))
print("vllm", vllm.__version__, "lm_eval", lm_eval.__file__, {t: len(x.eval_docs) for t, x in tasks.items()})
P
step "packages and datasets OK"

# 2. the weights, at the revision of models.tsv
W=$(python - "$REPO" "$REV" <<'P'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], ignore_patterns=["original/*", "metal/*", "*.bin"]))
P
)
step "weights in $W"

# 3. the server, on this node only, behind a key made for this job
LOCAL_KEY=job-$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')
X=(); GEN=$MAX_GEN_TOKS
# models without a reasoning parser answer directly: greedy and the token limits of the task YAMLs
if [ "$PARSER" = - ]; then GEN=0; else X+=(--reasoning-parser "$PARSER"); LEN=${MAX_MODEL_LEN:-40960}; fi
case "$PROMPT" in -) ;; nothink) X+=(--default-chat-template-kwargs '{"enable_thinking": false}') ;; *) X+=(--chat-template "$HERE/templates/$PROMPT.jinja") ;; esac
[ "${DECODING:-greedy}" = recommended ] && [ "$SAMPLING" != - ] || SAMPLING=
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 10000))
SERVE=(vllm serve "$W" --served-model-name "$REPO" --host 127.0.0.1 --port "$PORT" "${X[@]}"
       --generation-config vllm --max-model-len "$LEN" --gpu-memory-utilization "${GPU_UTIL:-0.9}" --seed 0)
( export HF_HUB_OFFLINE=1 VLLM_API_KEY=$LOCAL_KEY; exec "${SERVE[@]}" ) > "$OUT/vllm.log" 2>&1 &
V=$!; trap 'kill $V 2>/dev/null; wait $V 2>/dev/null || true' EXIT
until curl -sf -H "Authorization: Bearer $LOCAL_KEY" "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
  kill -0 $V 2>/dev/null || { echo "vLLM stopped"; tail -40 "$OUT/vllm.log"; exit 1; }
  [ $((SECONDS - T0)) -lt "${START_LIMIT:-1800}" ] || { echo "vLLM not up after ${START_LIMIT:-1800}s"; tail -40 "$OUT/vllm.log"; exit 1; }
  sleep 3
done
step "vLLM up"

# 4. the three tasks through finlm_eval; finished requests are kept in responses.jsonl and not sent again
[ "$MTASKS" = all ] && MTASKS="JFICR_gen+JFTE+JFKAI_gen"
python - "$OUT/run.json" "$KEY" "$REPO" "$REV" "${SERVE[*]}" "${SAMPLING:-temperature=0}" "$SEED" <<'P'
import importlib.metadata as m, json, os, subprocess, sys
out, key, repo, rev, serve, sampling, seed = sys.argv[1:]
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
json.dump({"key": key, "model": repo, "model_revision": rev, "job": os.environ.get("SLURM_JOB_ID"), "gpu": gpu,
           "versions": {p: m.version(p) for p in ("vllm", "transformers", "torch", "datasets", "lm_eval")},
           "sampling": sampling, "seed": int(seed), "serve_command": serve}, open(out, "w"), indent=2)
P
OPENAI_API_KEY=$LOCAL_KEY python "$HERE/eval_jp.py" --base-url "http://127.0.0.1:$PORT/v1/chat/completions" --model "$REPO" --out "$OUT" \
  --datasets "$OUT/datasets.json" --max-gen-toks "$GEN" --context "$LEN" --concurrency "$CONCURRENCY" --seed "$SEED" --sampling "$SAMPLING" \
  ${LIMIT:+--limit "$LIMIT"} --tasks ${MTASKS//+/ }
step "tasks done"

# 5. the numbers, one line a task
python - "$OUT" "$KEY" "$REPO" "$((SECONDS - T0))" <<'P'
import json, pathlib, sys
out, key, repo, seconds = sys.argv[1:]
res = json.loads((pathlib.Path(out) / "results.json").read_text())
with open("outputs/metrics.jsonl", "a") as f:
    for task, r in res["results"].items():
        rows = sum(1 for _ in open(pathlib.Path(out) / f"samples_{task}.jsonl"))
        nums = {k.split(",")[0]: v for k, v in r.items() if isinstance(v, (int, float)) and "stderr" not in k}
        f.write(json.dumps({"model": repo, "key": key, "task": task, "rows": rows, **nums, "seconds": int(seconds)}) + "\n")
        print(task, rows, nums)
P
step "RUN OK"
