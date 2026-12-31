# NovaASR 1.5.0 · Leaderboard Edition

NovaASR was previously named SaltASR. Version 1.5 preserves the same checkpoint and recognition logic.

Native English speech recognition for Windows and Linux x86-64. NovaASR uses a compact FUTO ACFT Whisper Base.en checkpoint. SALT 0.13.0 plans the work and handles segmentation and token decisions. C runs the CPU path and dispatches 20 CUDA kernels. The standalone transcriber works offline without a Python interpreter or CTranslate2.

[Weights](https://huggingface.co/novatsingh9/NovaASR-Base-EN) · [Local demo](#host-the-demo) · [Local measurements](docs/RESULTS.md) · [Submission guide](leaderboard/README.md)

## Start with the CPU

1. Download the [Windows and Linux runtime](https://github.com/novatsingh/NovaASR/raw/main/releases/NovaASR-1.5.0-runtime.zip) and extract it.
2. Download [novaasr-q8.bin](https://huggingface.co/novatsingh9/NovaASR-Base-EN/resolve/main/novaasr-q8.bin) from Hugging Face. Put this file beside the executables.
3. Verify both downloads against the [SHA-256 checksums](releases/SHA256SUMS). Use Get-FileHash on Windows or sha256sum on Linux.

Use mono 16 kHz signed PCM16 WAV or MPEG-1 Layer III MP3. The CLI accepts up to 60 minutes and 256 MiB. Treat recordings as trusted input. Check sensitive details against the original audio.

Windows PowerShell, from the extracted directory

```powershell
.\novaasr.exe .\novaasr-q8.bin "E:\speech.wav"
.\novaasr-cuda.exe .\novaasr-q8.bin "E:\speech.wav"
```

Open NovaASR-1.5.exe or drop a file onto it. Choose CPU or CUDA. It saves a new numbered UTF-8 transcript beside the recording. Linux users can run the equivalent command below.

```sh
chmod +x novaasr novaasr-cuda
./novaasr novaasr-q8.bin speech.wav > transcript.txt
```

Windows x64 and Linux x86-64 require AVX2, FMA and F16C. Windows targets x86-64-v3. The Linux release needs glibc 2.34 or later. CUDA targets SM 8.9 (including RTX 4060) and SM 9.0 (including H200), with a compatible NVIDIA driver. The CUDA program fails explicitly on an unsupported device. The Windows binaries are unsigned. The Linux CPU worker has been executed. Windows and physical CUDA execution remain unverified.

## Build from source

```sh
sh build.sh cpu
sh build.sh cuda
sh build.sh windows  # Zig 0.14.1, run from Linux
sh tests/native.sh /path/to/novaasr-q8.bin
python3 tests/smoke.py /path/to/novaasr-q8.bin --sample speech.wav
```

Use a recent GCC on Linux (tested with GCC 12 or newer). The optional smoke test uses NumPy. For its speech check use a 16 kHz mono WAV with at least 18 seconds of distinct speech. The SALT source and generated C are both included. Set `SALTC` to the path to SALT 0.13.0's salt.py before building to recheck and reproduce src/engine.h. The compiler is a build tool. The binary includes the generated code. Run CPU, CUDA and Windows builds sequentially.

The CUDA translation unit and embedded images are included. To regenerate and audit the images using NVIDIA CUDA 12.6 NVRTC, install the Linux cuda_nvrtc, cuda_runtime and cuda_nvcc wheel directories side by side, then run the following from the repository root.

```sh
sh src/rebuild-gpu.sh /path/to/site-packages/nvidia
python3 tests/cuda.py
sh build.sh cuda
```

## What changed

* A persistent worker accepts independent PCM recordings. The SALT planner guards the boundaries, groups equal context sizes and restores input order. An empty result stays attached to its original clip.
* The classifier and decoder see no reference, dataset ID, user vocabulary or earlier clip text. The decoder can explore alternative tokens and recheck weak segments. There is a single ASR checkpoint and a small pre-existing coverage estimator. Training and new weight updates were omitted.
* The leaderboard path deliberately excludes the private arena, sample, spelling edits, vocabulary hints, cross-recording priors, competitor engines and review voting. The CLI prints raw output. Prior arena timings are not directly comparable.
* The model file is separate from the executables. Its SHA-256 is `a7547163b706ce8535683efa7ed765bf3013052cfeaee57ed7b609bef9c2bbb3`. Use only the published, verified checkpoint.

## Reproduce the local measurements

In a fresh Python 3.12 environment on Linux with git and curl, run the following. The default fetch downloads several gigabytes of public test shards. Passing a dataset name as the fourth argument limits the run. The output folder contains benchmark references and hypotheses. Keep it outside the public repository.

```sh
git clone https://github.com/huggingface/open_asr_leaderboard.git ../open_asr_leaderboard
git -C ../open_asr_leaderboard checkout 1b3ba027f52f698981d6fcf9ec1c8c78afebf261
python -m pip install -r benchmark/requirements.txt
bash benchmark/reproduce.sh /path/to/novaasr-q8.bin ../open_asr_leaderboard ../measurements
```

This reproduces the local coverage in docs/RESULTS.md. Use the separate submission runner for complete leaderboard evaluation. The official repo may change. Review its current checklist before submission.

## Host the demo

```sh
python3 stage_space.py /path/to/novaasr-q8.bin ../novaasr-space
cd ../novaasr-space
docker build -t novaasr-demo .
docker run --rm -p 127.0.0.1:7860:7860 novaasr-demo
```

The demo uses Python as an HTTP front end and spawns an isolated native CPU worker per request. The static interface allows playback, transcript editing and export. Only use nonsensitive speech on a public host.

## Credits

Read [NOTICE.md](NOTICE.md) and the license files. NovaASR is a custom inference and conversion project based on FUTO's ACFT Whisper Base.en. The 1.5 weights match 1.4 byte for byte. No independent training or official leaderboard position is claimed.
