#!/bin/bash
# Two environments (CPU job, idempotent): vLLM for the server, finlm_eval with its January 2025 dependencies for prompts and scoring.
# vllm 0.24.0 cannot load the GPT-OSS-Swallow checkpoints (unquantized gpt-oss: KeyError ...experts.w2_weight); 0.25.0 has the fix.
#SBATCH --job-name=ebisu-setup
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
set -euo pipefail
source "${HERE:?submit with submit.sh setup}/env.sh"; module load uv
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
export UV_CACHE_DIR=$W/uv UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=$EBISU_BASE/tools/uv-python
[ -d "$FINLM_EVAL/.git" ] || git clone -q https://github.com/The-FinAI/finlm_eval.git "$FINLM_EVAL"
git -C "$FINLM_EVAL" checkout -q "$FINLM_EVAL_COMMIT"
[ -x "$LMEVAL_ENV/bin/python" ] || uv venv -q --managed-python --python 3.11 "$LMEVAL_ENV"
PY=$LMEVAL_ENV/bin/python
uv pip install -q --python "$PY" --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1"
uv pip install -q --python "$PY" --exclude-newer 2025-02-01 "$FINLM_EVAL[api]"
[ -x "$SERVE_ENV/bin/python" ] || uv venv -q --managed-python --python 3.12 "$SERVE_ENV"
uv pip install -q --python "$SERVE_ENV/bin/python" "vllm==0.25.0" "transformers==5.19.0"
"$SERVE_ENV/bin/python" -c "import timm" 2>/dev/null || uv pip install -q --no-deps --python "$SERVE_ENV/bin/python" timm   # gemma-3n
[ -x "$SERVE_ENV_QWEN1/bin/python" ] || uv venv -q --managed-python --python 3.12 "$SERVE_ENV_QWEN1"
uv pip install -q --python "$SERVE_ENV_QWEN1/bin/python" "vllm==0.11.0" "transformers==4.56.2"   # still has QWenLMHeadModel
"$SERVE_ENV_QWEN1/bin/python" -c "import vllm, torch; print('qwen1 env: vllm', vllm.__version__, 'torch', torch.__version__)"
uv pip freeze --python "$SERVE_ENV_QWEN1/bin/python" > "$EBISU_ROOT/vllm_qwen1_env.txt"
uv pip freeze --python "$SERVE_ENV/bin/python" > "$EBISU_ROOT/vllm_env.txt"
uv pip freeze --python "$PY" > "$EBISU_ROOT/lmeval_env.txt"
"$PY" -c "import lm_eval, datasets, transformers; print('lm_eval', lm_eval.__file__, 'datasets', datasets.__version__, 'transformers', transformers.__version__)"
"$SERVE_ENV/bin/python" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
echo "SETUP OK"
