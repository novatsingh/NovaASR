# Open ASR submission · English short-form

The official leaderboard and the model Hub have separate submission paths. Publish the checkpoint and the inference method first. There is no auto-enrollment. The identifier is `novatsingh9/NovaASR-Base-EN`.

## Review before spending

The reference [checklist](https://github.com/huggingface/open_asr_leaderboard/blob/1b3ba027f52f698981d6fcf9ec1c8c78afebf261/.github/PULL_REQUEST_TEMPLATE.md) gives three English criteria. For this English-only open checkpoint, beat the current Parakeet v3 public average or achieve a sub-8% public average on the current open-model Pareto frontier for throughput or checkpoint size. Discretionary inclusion is up to the maintainers. The local sample results do not demonstrate either condition. An H200 run incurs charges for each job. A full run also includes an entity grading job. No score or acceptance is guaranteed.

## Dry run

Start from the NovaASR root. The following prepares the directory layout for a pull request and lists every dataset without submitting a job. Use a fresh checkout.

```sh
git clone https://github.com/huggingface/open_asr_leaderboard.git ../open_asr_leaderboard
git -C ../open_asr_leaderboard checkout 1b3ba027f52f698981d6fcf9ec1c8c78afebf261
cp -r leaderboard/novaasr ../open_asr_leaderboard/
bash ../open_asr_leaderboard/novaasr/submit_jobs.sh
```

The wrapper imports upstream normalizer/data_utils.py, writes raw manifests, uses exact clip IDs, groups chunks by parent call, and calls the shared entity and VoiceCodeBench helpers. The model revision and public data revisions must be pinned. At this upstream commit the chunk loader inherits its separate parent reference from the Hub default. Verify its head against `5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276` before running. The local test fetch pins the parent directly. Preserve the standard prompts and decoding policy across datasets. Only audio crosses the native protocol.

## Build the evaluation image

Use a separate environment with current HF Jobs support. Follow the [upstream setup](https://github.com/huggingface/open_asr_leaderboard) for credits, token scopes, bucket and registry authentication. The Dockerfile uses the upstream native-runner base. The image contains the CPU and CUDA workers. The standard job selects CUDA. Verify the container on real hardware before a full run.

```sh
python -m pip install -r ../open_asr_leaderboard/requirements/requirements_jobs.txt
hf auth login
export OWNER=novatsingh9
export MODEL_ID="$OWNER/NovaASR-Base-EN"
export REVISION=$(python -c 'from huggingface_hub import HfApi; import os; print(HfApi().model_info(os.environ["MODEL_ID"]).sha)')
export IMAGE="cr.hf.co/$OWNER/open-asr-leaderboard-novaasr:1.5.0"
export RESULTS_BUCKET="$OWNER/novaasr-private-eval"
hf containers create "$OWNER/open-asr-leaderboard-novaasr"
hf containers copy cr.hf.co/hf-audio/open-asr-leaderboard-tinyasr:20261222 "cr.hf.co/$OWNER/open-asr-leaderboard-novaasr:base-20261222"
docker build --platform linux/amd64 --build-arg BASE="cr.hf.co/$OWNER/open-asr-leaderboard-novaasr:base-20261222" -f leaderboard/novaasr/Dockerfile -t "$IMAGE" .
docker push "$IMAGE"
```

Make the container public for reproduction. Use the approved HF account token via the HF_TOKEN environment variable. Keep tokens out of source and shell histories. Run the following commands individually only after reviewing the price, quota and prior outputs. The first paid command runs the selected split. The second launches all ten jobs, including that split again, and then the judge. Use a fresh bucket or output path for final reporting.

```sh
cd ../open_asr_leaderboard
ONLY_DATASETS=urgent2024_clean bash novaasr/submit_jobs.sh
ONLY_DATASETS=urgent2024_clean BILLABLE=YES bash novaasr/submit_jobs.sh
BILLABLE=YES bash novaasr/submit_jobs.sh
```

Download and review every manifest, runtime, error count and score. Check for missing predictions, failed jobs, hardware type and duplicate IDs. Keep raw text inside the private bucket. The script disables automatic summary publication. The running time includes PCM conversion, IPC, native scheduling, inference, retries and return of the text. Warmup uses independent synthetic inputs. CUDA defaults to batches of 64 recordings except VoiceCodeBench at 16 to keep long clips bounded. Verify batch limits on the real H200 and document changes. The native limit is 64.

## Pull request

Use the current upstream template. Paste the factual notes from PR-DRAFT.md, attach the official results, add the final container and checkpoint revisions, include a social handle, and recheck eligibility. Review the change against the latest upstream branch before opening the pull request. Do not submit local prefix scores as full evaluations.
