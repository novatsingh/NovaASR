#!/bin/sh
set -eu
cd "$(dirname "$0")"
dir=$(realpath "$1")
mkdir -p bin
cc nvbuild.c -I"$dir/cuda_nvrtc/include" -L"$dir/cuda_nvrtc/lib" -Wl,-rpath,"$dir/cuda_nvrtc/lib" -l:libnvrtc.so.12 -o bin/nvbuild
for arch in 89 90; do
 bin/nvbuild "-I$dir/cuda_runtime/include" "-I$dir/cuda_nvcc/include" "--gpu-architecture=sm_$arch"
 mv bin/kernel.cubin bin/sm$arch.cubin
 mv bin/kernel.ptx bin/sm$arch.ptx
done
python3 embed_cuda.py
