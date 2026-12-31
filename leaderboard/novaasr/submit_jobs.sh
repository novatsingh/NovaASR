#!/usr/bin/env bash
# Copy this directory under the pinned huggingface/open_asr_leaderboard checkout.
# Default is a no-network plan. BILLABLE=YES explicitly enables paid HF Jobs.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
cd "$root"
source "$root/scripts/submit_utils.sh"
MODEL_ID=${MODEL_ID:-novatsingh9/NovaASR-Base-EN}
REVISION=${REVISION:-}
BATCH_SIZE=${BATCH_SIZE:-64}
FLAVOR=h200
IMAGE=${IMAGE:-}
ORG_NAME=${ORG_NAME:-}
PUBLISH_RESULTS=0
export USE_LOCAL_SCRIPT=1
DATASET_CONFIGS=("${DEFAULT_ENGLISH_DATASET_CONFIGS[@]}")
filter_only_datasets
vcb_init
[[ ${#DATASET_CONFIGS[@]} -gt 0 ]] || { echo 'Empty dataset selection' >&2; exit 1; }
[[ "$BATCH_SIZE" =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]] || exit 2
[[ "$MODEL_ID" =~ ^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$ ]] || exit 2
MODEL_FOLDER=${MODEL_ID//\//-}
auth=()
if [[ "${BILLABLE:-NO}" == YES ]]; then
  : "${HF_TOKEN:?Set a token with Jobs and bucket permissions}"
  : "${RESULTS_BUCKET:?Use a dedicated private bucket}"
  [[ "$RESULTS_BUCKET" =~ ^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$ ]] || exit 2
  [[ "$REVISION" =~ ^[0-9a-f]{40}$ ]] || { echo 'Pin the public model commit SHA' >&2; exit 2; }
  [[ "$IMAGE" =~ ^cr\.hf\.co/[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+(:[a-zA-Z0-9_.-]+|@sha256:[a-f0-9]{64})$ && "$IMAGE" != *:latest ]] || { echo 'Set a versioned HF container image' >&2; exit 2; }
  command -v hf >/dev/null
  if [[ -n "$ORG_NAME" ]]; then auth=(--namespace "$ORG_NAME"); fi
fi
inject=$(local_script_inject "$here" run_eval.py novaasr_runtime.py)
normalizer=$(local_normalizer_inject --no-same-owner)
jobs=()
for cfg in "${DATASET_CONFIGS[@]}"; do
    read -r DATASET SPLIT DATASET_PATH <<< "$cfg"
    DATASET_CONFIG=""
    if [[ -z "$DATASET_PATH" ]]; then DATASET_PATH=$DEFAULT_DATASET_PATH; DATASET_CONFIG=$DATASET; fi
    vcb_dataset_config
    pin=$(dataset_revision "$DATASET_PATH")
    bs=$BATCH_SIZE
    if [[ "$DATASET" == voice_code_bench && $bs -gt 16 ]]; then bs=16; fi
    printf '%s %s %s %s batch=%d\n' "$DATASET" "$SPLIT" "$DATASET_PATH" "$pin" "$bs"
    if [[ "${BILLABLE:-NO}" != YES ]]; then continue; fi
    cmd="set -e; cd /app; $normalizer $inject PYTHONPATH=/app python run_eval.py --model_id=$MODEL_ID --revision=$REVISION --dataset_path=$DATASET_PATH --dataset_revision=$pin --dataset=$DATASET_CONFIG --split=$SPLIT --batch_size=$bs && mkdir -p /results/$MODEL_FOLDER && cp results/*.jsonl /results/$MODEL_FOLDER/"
    [[ ${#cmd} -lt 130000 ]] || { echo 'HF command is too long' >&2; exit 2; }
    mkdir -p job-logs
    hf jobs run --flavor "$FLAVOR" --timeout 8h --secrets HF_TOKEN "${auth[@]}" \
       --volume "hf://buckets/$RESULTS_BUCKET:/results" "$IMAGE" bash -c "$cmd" >"job-logs/$DATASET.log" 2>&1 &
    jobs+=("$!")
done
if [[ "${BILLABLE:-NO}" != YES ]]; then echo "Dry run only. No jobs submitted.";exit 0;fi
failed=0
for job in "${jobs[@]}"; do wait "$job" || failed=1; done
((failed==0)) || { echo 'At least one job failed. Check job-logs.' >&2; exit 1; }
sleep 10
mkdir -p "results/$MODEL_FOLDER"
manifests=$(python "$FETCH_RUN_RESULTS" --bucket "$RESULTS_BUCKET" --model-folder "$MODEL_FOLDER" \
    --local-dir "results/$MODEL_FOLDER" --since "$RUN_START" --expected "${#DATASET_CONFIGS[@]}")
PYTHONPATH="$root" python - "$manifests" "$MODEL_ID" <<'PY'
from normalizer.eval_utils import score_results
import sys
score_results(sys.argv[1],sys.argv[2])
PY
vcb_track_model "$MODEL_ID" "$MODEL_FOLDER"
vcb_grade
