#!/bin/sh
set -eu
weights=$(realpath "$1")
cd "$(dirname "$0")/.."
mkdir -p build
cc -O2 -Isrc tests/selftest.c -o build/test-policy -lm -pthread
build/test-policy
cc -O3 -fno-strict-aliasing -Isrc -mavx2 -mf16c -mfma -ffast-math tests/verify.c src/audio.c -o build/test-head -lm -pthread
build/test-head "$weights"
NOVAASR_AVX2=1 build/test-head "$weights"
