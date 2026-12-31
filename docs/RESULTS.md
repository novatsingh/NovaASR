# NovaASR 1.5 · Test report

We ran these tests under the original SaltASR 1.5 name and kept the same model and recognition logic for NovaASR.

These are local CPU measurements on public Open ASR data. The results cover 3,305 clips and 9.45 hours of benchmark audio. They include two versions of the URGENT speech, so this duration should not be interpreted as unique speech. No leaderboard rank or GPU measurement is claimed.

[Interactive report](Benchmarks.html) · [CSV](results.csv) · [JSON](results.json)

### Complete test splits

| Test set | Clips | WER ↓ | Speed ↑ | Peak worker RAM |
|---|---:|---:|---:|---:|
| URGENT 2024 Clean | 1,000 | 9.45% | 64.9× | 127.9 MiB |
| URGENT 2024 | 1,000 | 26.62% | 62.7× | 128.0 MiB |
| VoxPopuli Cleaned AA | 628 | 3.99% | 74.3× | 144.2 MiB |
| Earnings22 Cleaned AA | 341 | 16.21% | 59.9× | 147.4 MiB |

### Partial test splits

These are fixed prefixes of the test sets, selected in repository order before recognition. They may overrepresent a domain, accent or speaker. Do not use them in an official leaderboard average.

| Test set | Clips | WER ↓ | Speed ↑ | Peak worker RAM |
|---|---:|---:|---:|---:|
| AMI Cleaned | 64 | 12.69% | 62.7× | 141.9 MiB |
| GigaSpeech Cleaned | 64 | 6.74% | 61.6× | 139.4 MiB |
| SPGISpeech | 64 | 3.65% | 69.1× | 129.3 MiB |
| Monsoon English India | 64 | 9.00% | 55.4× | 115.8 MiB |
| VoiceCodeBench | 16 | 12.53% | 58.3× | 185.9 MiB |
| Voice Arena Entity | 64 | 21.16% | 58.6× | 157.5 MiB |

Voice Arena Entity uses the official entity maps. The strict entity score was 42.05% on these 64 clips. No VoiceCodeBench CTEM judge was run. Both entity tracks are excluded from the default average WER. URGENT Clean is a diagnostic split. The default English table shows seven public WER columns and two private ones. We measured three of these public splits in full and sampled four. This release has no official average.

### Protocol

* All rows use the same NovaASR CPU worker, batch size 16, and identical decoder settings. There are no vocabulary hints, reference prompts or other ASR systems. SHA-256 of the model is `a7547163b706ce8535683efa7ed765bf3013052cfeaee57ed7b609bef9c2bbb3`.
* The host was a shared AMD EPYC 9V74 Linux system. Each worker had four logical CPUs and used the AVX-512 VNNI path. Independent runs sometimes overlapped on disjoint CPU sets. One successful measured pass per dataset was used. Interrupted attempts were discarded. Timing varies with load.
* RTFx is total audio duration divided by timed transcription wall time. This includes PCM conversion, transport, planning, encoder, decoder, rechecks and text return. Loading weights, a fixed synthetic warmup, file I/O, decoding to 16 kHz float audio, reference scoring and report writing are excluded. RAM uses Linux child-process maximum RSS and excludes the dataset loader and scorer.
* The local reader used SoundFile and soxr HQ at 16 kHz. The entity set uses the upstream SoundFile fallback. The full hosted runner uses upstream dataset loading, which may resample differently. The official code's English normalizer and Kaldi alignment with compound merging were used. All saved hypotheses were independently rescored with score_manifest. Earnings22's 341 clips were merged into six calls before alignment. WER counts substitutions, deletions and insertions divided by reference words.
* Data pins and executable instructions are in the GitHub benchmark folder. The scoring implementation is [Open ASR commit 1b3ba02](https://github.com/huggingface/open_asr_leaderboard/tree/1b3ba027f52f698981d6fcf9ec1c8c78afebf261). Machine-readable tables include error counts, times and hashes of the local manifests. The hashes include variable timings. Reproductions should compare predictions and counts.

## Submission decision

Prioritize noisy speech and omissions on long calls. Finish the remaining public runs before a hosted evaluation. This release has no official score or rank.

## Checks performed

The source passed the SALT 0.13 check and generated a byte-identical engine.h on rebuild. The native tests covered 8,574 plans, both schedules, all vocabulary rows, signed dot products, silence, invalid inputs, clip order and request isolation. The evaluation adapter processed four local entity clips using the upstream dataset, manifest and scoring interfaces with only the remote fetch replaced. The private demo process completed a browser upload, transcription, TXT download, reset and width checks. Both Windows PE files and both CUDA architectures were built and inspected. Native Windows execution, physical CUDA, a Docker build, HF Jobs and public hosting have not been verified.
