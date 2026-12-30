#!/bin/bash
# Weights at the revisions of models.tsv, four repositories at a time (CPU job, resumable), and the harmony vocabulary.
#SBATCH --job-name=ebisu-download
#SBATCH --partition=devel,day
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -euo pipefail
source "${HERE:?submit with submit.sh download}/env.sh"
export PATH=$SERVE_ENV/bin:$PATH HF_HOME=$EBISU_SCRATCH/hf_home
mkdir -p "$EBISU_SCRATCH/weights" "$TIKTOKEN_RS_CACHE_DIR"
python -c "from openai_harmony import load_harmony_encoding as l, HarmonyEncodingName as n; l(n.HARMONY_GPT_OSS); print('harmony vocabulary OK')"
get() {
  local d=$EBISU_SCRATCH/weights/${1##*/}
  hf download "$1" --revision "$2" --local-dir "$d" --exclude "original/*" --exclude "metal/*" --exclude "*.bin" > /dev/null
  echo "$2" > "$d/.revision"; echo "$1 $(du -sh "$d" | cut -f1)"
}
export -f get
grep -v '^#' "$HERE/models.tsv" | cut -f4,5 | sort -u | xargs -P 4 -L 1 bash -c 'get "$0" "$1"'
echo "DOWNLOAD OK"
