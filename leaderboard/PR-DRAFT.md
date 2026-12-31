# Add NovaASR Base EN as a custom Open ASR runner

Draft for maintainers. The local measurements below are preliminary. Complete the current checklist and attach eligible standardized results before submission.

NovaASR is an English native runtime built with SALT 0.13.0, C and custom CUDA kernels for a quantized FUTO ACFT Whisper Base.en checkpoint. There is one transformer recognizer, a small coverage estimator, bounded alternate token exploration and conditional re-decoding of split segments. No other recognizer's predictions or evaluation-specific prompts are used. Please flag this decoding strategy according to your multiple-pass policy.

The Hub ID is `novatsingh9/NovaASR-Base-EN`. Weights are Apache 2.0. One language, six encoder and six decoder layers, 72.24 million retained logical tensor elements, separate 19,968-weight coverage estimator and 0.07704644 GB checkpoint. See the model card for parameter counting and training disclosure.

Install the novaasr directory under the upstream project. Use `bash novaasr/submit_jobs.sh` for a dry run. See the project leaderboard guide for the pinned container setup and paid invocation.

## Evidence still needed

- Public Hub model URL, its immutable revision, and final container digest
- All official WER, RTFx and entity scores, H200 validation, batch sizes and runtime logs
- Evidence for the applicable eligibility criterion and a confirmed social handle
- Review against the upstream checklist and current baseline

## Local background

| Test set | Clips | WER ↓ | Speed ↑ | Peak worker RAM |
|---|---:|---:|---:|---:|
| URGENT 2024 Clean | 1,000 | 9.45% | 64.9× | 127.9 MiB |
| URGENT 2024 | 1,000 | 26.62% | 62.7× | 128.0 MiB |
| VoxPopuli Cleaned AA | 628 | 3.99% | 74.3× | 144.2 MiB |
| Earnings22 Cleaned AA | 341 | 16.21% | 59.9× | 147.4 MiB |
