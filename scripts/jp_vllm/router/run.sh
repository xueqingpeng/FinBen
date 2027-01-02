#!/bin/bash
# gpt-5 and gpt-4o through an OpenAI-compatible router. The key comes from GR_API_KEY or is asked for; it is never written.
#   router/run.sh smoke                    model names, parameters, 5 rows per task
#   router/run.sh [--models gpt-4o] ...    all rows -> $EBISU_ROOT/results/openai-1; the same command resumes
set -euo pipefail
H=$(dirname "$(readlink -f "$0")"); source "$H/../env.sh"; s=fetch; [ "${1:-}" != smoke ] || { s=smoke; shift; }
exec "$LMEVAL_ENV/bin/python" "$H/$s.py" "$@"
