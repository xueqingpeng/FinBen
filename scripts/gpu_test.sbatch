#!/bin/bash
#SBATCH --job-name=ebisu-gpu-test
#SBATCH --gpus=1
#SBATCH --time=00:10:00

# Smoke test for the community GPU queue: no model, no dataset, no token,
# no network. It records what the node offers and writes the numbers to
# outputs/metrics.jsonl.

set -u

# Run from the repo root, whether started by sbatch or by hand.
if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/scripts/gpu_test.sbatch" ]; then
    cd "$SLURM_SUBMIT_DIR"
elif [ -f "scripts/gpu_test.sbatch" ]; then
    :
elif [ -f "gpu_test.sbatch" ]; then
    cd ..
fi

mkdir -p outputs
LOG=outputs/gpu_test.log
METRICS=outputs/metrics.jsonl

{
    echo "== date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "== host: $(hostname)"
    echo "== slurm job: ${SLURM_JOB_ID:-none}"
    echo "== nvidia-smi"
    nvidia-smi 2>&1 || echo "nvidia-smi not available"
    echo "== python"
    (python3 --version || python --version) 2>&1
} > "$LOG" 2>&1

GPU_COUNT=0
GPU_NAME=""
GPU_MEM_MB=0
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
fi

PY=$(command -v python3 || command -v python || true)
has_module() {
    if [ -n "$PY" ] && "$PY" -c "import $1" >/dev/null 2>&1; then echo true; else echo false; fi
}
HAS_TORCH=$(has_module torch)
HAS_VLLM=$(has_module vllm)
HAS_LM_EVAL=$(has_module lm_eval)

CUDA_OK=false
if [ "$HAS_TORCH" = true ] && "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    CUDA_OK=true
fi

{
    echo "== modules: torch=$HAS_TORCH vllm=$HAS_VLLM lm_eval=$HAS_LM_EVAL cuda=$CUDA_OK"
} >> "$LOG"

printf '{"test":"gpu_smoke","gpu_count":%s,"gpu_name":"%s","gpu_memory_mb":%s,"has_torch":%s,"torch_cuda":%s,"has_vllm":%s,"has_lm_eval":%s}\n' \
    "${GPU_COUNT:-0}" "$GPU_NAME" "${GPU_MEM_MB:-0}" "$HAS_TORCH" "$CUDA_OK" "$HAS_VLLM" "$HAS_LM_EVAL" >> "$METRICS"

cat "$LOG"
echo "== metrics"
tail -1 "$METRICS"
