#!/bin/sh
# Compile the linear solver to WebAssembly. Needs clang and wasm-ld 16 or newer (Debian and Ubuntu: clang lld).
# Two variants: threads need a cross-origin isolated page, which sw.js provides. js/linear.js takes the one that runs.
set -e
cd "$(dirname "$0")"; out=${1:-../solver}; mkdir -p "$out"
base="--target=wasm32 -O3 -nostdlib -ffreestanding -fvisibility=hidden -msimd128 -mbulk-memory -mmutable-globals -Wl,--no-entry -Wl,--export-dynamic -Wl,--export=__stack_pointer -Wl,-z,stack-size=262144 -Wl,--max-memory=4294967296 -Wl,--import-memory"
threads="-DTHREADS -matomics -Wl,--shared-memory"
clang $base mf.c -o "$out/mf.wasm"
clang $base $threads mf.c -o "$out/mf-threads.wasm"
ls -l "$out"
