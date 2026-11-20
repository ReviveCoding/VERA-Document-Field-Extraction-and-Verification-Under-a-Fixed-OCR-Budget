#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONPATH="$script_dir/src${VERA_EXTRA_PYTHONPATH:+:$VERA_EXTRA_PYTHONPATH}${VERA_TORCH_SITE:+:$VERA_TORCH_SITE}${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${VERA_THREADS:-1}" MKL_NUM_THREADS="${VERA_THREADS:-1}" OMP_THREAD_LIMIT="${VERA_THREADS:-1}"
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec "${VERA_PYTHON:-python3}" -u "$@"
