# Paths and pinned settings for the EBISU vLLM runs. Every value can be overridden from the environment.
export EBISU_BASE=${EBISU_BASE:-/nfs/roberts/project/pi_hx235/$USER}            # conda_envs/ and ebisu/ live here
export EBISU_ROOT=${EBISU_ROOT:-$EBISU_BASE/ebisu}                              # finlm_eval checkout, results, logs
export EBISU_SCRATCH=${EBISU_SCRATCH:-/nfs/roberts/scratch/pi_hx235/$USER/ebisu} # weights (purged after 30 days)
export SERVE_ENV=${SERVE_ENV:-$EBISU_BASE/conda_envs/ebisu-vllm}                    # vllm, see setup.sbatch
export SERVE_ENV_QWEN1=${SERVE_ENV_QWEN1:-$EBISU_SCRATCH/envs/ebisu-vllm-qwen1}  # older vllm for the first-generation Qwen architecture
export LMEVAL_ENV=${LMEVAL_ENV:-$EBISU_BASE/conda_envs/ebisu-lmeval}            # finlm_eval and its January 2025 dependencies
export FINLM_EVAL=${FINLM_EVAL:-$EBISU_ROOT/finlm_eval}
export FINLM_EVAL_COMMIT=4e19d118cd17925659b7d137f5079dafe90d1440              # the submodule commit pinned by FinBen
export MAX_GEN_TOKS=${MAX_GEN_TOKS:-16384}                                      # total budget, reasoning included (as for gpt-5)
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-40960}                                    # Qwen3's native context
export DECODING=${DECODING:-greedy}                                             # greedy, or recommended: sampling of the model cards (models.tsv)
export SEED=${SEED:-1234}                                                       # request seed; change it (and RUN_ID) for a repeat with sampling
export CONCURRENCY=${CONCURRENCY:-64}
export VLLM_SYSTEM_START_DATE=${VLLM_SYSTEM_START_DATE:-2026-12-27}             # vLLM puts the date in the gpt-oss system message
export TIKTOKEN_RS_CACHE_DIR=${TIKTOKEN_RS_CACHE_DIR:-$EBISU_SCRATCH/tiktoken}  # harmony vocabulary
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
