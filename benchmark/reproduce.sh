#!/bin/bash
set -euo pipefail
# Usage: bash benchmark/reproduce.sh CHECKPOINT UPSTREAM_CHECKOUT NEW_OUTPUT_FOLDER [name ...]
weights=$(realpath "$1")
up=$(realpath "$2")
out=$(realpath -m "$3")
shift 3
cd "$(dirname "$0")/.."
test "$(git -C "$up" rev-parse HEAD)" = "1b3ba027f52f698981d6fcf9ec1c8c78afebf261" || { echo 'Use the documented upstream revision' >&2; exit 1; }
export PYTHONPATH="$up" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ "$#" -eq 0 ]; then set -- urgent2024_clean urgent2024 voxpopuli_cleaned_aa earnings22_cleaned_aa_chunked monsoon_en_in ami_cleaned gigaspeech_cleaned spgispeech voicearena_entity voice_code_bench; fi
test -x build/novaasr || sh build.sh cpu
mkdir -p "$out/data" "$out/runs"
for dataset in "$@"; do
 python benchmark/fetch.py --data "$out/data" "$dataset"
 python benchmark/local.py "$dataset" --data "$out/data" --weights "$weights" --out "$out/runs"
done
python tests/score_check.py "$out/runs"
