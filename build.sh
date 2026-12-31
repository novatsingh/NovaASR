#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
if [ -n "${SALTC:-}" ]; then
 python3 "$SALTC" check src/asr.salt
 python3 "$SALTC" emit src/asr.salt >build/engine.h
 cmp build/engine.h src/engine.h
fi
flags="-std=gnu11 -O3 -mavx2 -mfma -mf16c -ffast-math -fno-strict-aliasing"
case "${1:-cpu}" in
 cpu) cc $flags -DPORTABLE -DBUILTIN_BLAS -DREFERENCE src/main.c src/audio.c -o build/novaasr -lm -pthread ;;
 cuda) cc $flags src/main.c src/audio.c -o build/novaasr-cuda -lm -pthread -ldl ;;
 windows)
   for backend in cpu cuda; do
    opts='-DPORTABLE -DBUILTIN_BLAS -DREFERENCE';suffix=''
    if [ "$backend" = cuda ]; then opts='';suffix='-cuda';fi
    zig cc -target x86_64-windows-gnu -march=x86_64_v3 -std=gnu11 -O3 -ffast-math -fno-strict-aliasing -municode -Wl,--stack,8388608 -s $opts src/main.c src/audio.c -o "build/novaasr$suffix.exe"
   done
   zig cc -target x86_64-windows-gnu -O2 -municode -Wl,--subsystem,windows -s src/launcher.c -lcomdlg32 -lshell32 -luser32 -o build/NovaASR-1.5.exe ;;
 *) echo "Use cpu, cuda or windows" >&2;exit 2;;
esac
