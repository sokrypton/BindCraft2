#!/usr/bin/env bash
# Build the native Evoformer kernels.
#
# One fat binary over the cards BindCraft runs on, so the same .so serves an
# A10, an A100 and an H100.  ~2 minutes, ~8 MB.
#
# install.sh calls this.  It is safe to call by hand after editing a kernel,
# and safe to skip entirely: without the library BindCraft runs the Evoformer
# on JAX, which is the same model about twice as slow.
set -euo pipefail
cd "$(dirname "$0")"

OUT=libnative_evoformer.so

if ! command -v nvcc > /dev/null; then
  echo "native: no nvcc on PATH, skipping the kernel build."
  echo "native: BindCraft will run the Evoformer on JAX (about 2x slower)."
  echo "native: install the CUDA toolkit and re-run native/build.sh to enable it."
  exit 0
fi

# jax.ffi's headers describe the custom-call ABI the library registers against.
# (PYTHON: the BindCraft environment's interpreter, which install.sh passes; else the PATH's, as by hand)
INC=$("${PYTHON:-python}" -c 'import jax.ffi; print(jax.ffi.include_dir())' 2>/dev/null || true)
if [ -z "$INC" ]; then
  echo "native: cannot find jax.ffi headers -- is the BindCraft environment active?"
  echo "native: skipping; BindCraft will run the Evoformer on JAX."
  exit 0
fi

# sm_80 A100, sm_86 A10/A40/3090, sm_89 L4/L40S, sm_90 H100.
#
# The last line emits PTX as well as cubin, so a card NEWER than anything here
# -- Blackwell, and whatever follows -- JITs from that PTX on first launch
# instead of failing with 'no kernel image is available'.  It costs a one-off
# JIT at startup and nothing after.
#
# A card OLDER than sm_80 cannot be served at all: this is bf16 tensor-core
# and cp.async code, so Turing (T4, 2080) and Volta (V100) are out.  native.py
# checks the capability before installing and falls back to the JAX trunk, so
# such a machine runs correctly, just at JAX speed.
# (NATIVE_ARCHS overrides the list - CI sets nothing different today, it is for a one-card build by hand)
archs="${NATIVE_ARCHS:-80 86 89 90}"
gencode=""; for a in $archs; do gencode+=" -gencode arch=compute_$a,code=sm_$a"; done
gencode+=" -gencode arch=compute_${archs##* },code=compute_${archs##* }"
echo "native: building $OUT for sm_${archs// /, sm_} (this takes a couple of minutes)"
nvcc -O3 -std=c++17 $gencode \
  --compiler-options -fPIC -shared -I. -I"$INC" \
  ffi.cu -lcublas -lcublasLt -o "$OUT"
rm -f "$OUT.srchash"          # (a build from these sources: its file time is the evidence, not a prebuilt's marker)

echo "native: built $(pwd)/$OUT"
