#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the WeMM-Strata video fork from pinned upstream sources.
#
# Prerequisites (Ubuntu 24.04 example):
#   git cmake g++ gcc make patch ffmpeg curl
#   NVIDIA CUDA Toolkit 12.x (12.4.131 was used for the first V100 build; CUDA 12.9 also meets upstream requirements)
#   a host GCC supported by nvcc (this engine was linked with gcc-13/g++-13 while the desktop default was GCC 15;
#   nvcc 12.4 selected g++-13 for device code, so the host linker must also use gcc-13 to avoid __cxa_call_terminate)
#
# Usage:
#   scripts/build_strata_wemm.sh
#   CUDA_ARCH=89 JOBS=16 scripts/build_strata_wemm.sh      # L20 / Ada style non-experimental build
#   BUILD_VISION_CUDA=1 CUDA_ARCH=70 scripts/build_strata_wemm.sh
#
# Outputs (default ./bin): strata-q36, strata-vision, and build-info.txt.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${STRATA_SRC:-$ROOT/vendor/Strata}"
WORK="${STRATA_WEWM_SRC:-$ROOT/build/strata-src}"
BUILD_ENGINE="${STRATA_WEWM_BUILD_DIR:-$ROOT/build/strata-engine}"
BUILD_VISION="${STRATA_WEWM_VISION_BUILD_DIR:-$ROOT/build/strata-vision}"
OUT="${STRATA_WEWM_OUT:-$ROOT/bin}"
ARCH="${CUDA_ARCH:-70}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"
PATCH="$ROOT/patches/strata-wemm-video.patch"
HOST_CC="${HOST_CC:-}"
HOST_CXX="${HOST_CXX:-}"
BUILD_VISION_CUDA="${BUILD_VISION_CUDA:-0}"

if [[ ! -f "$SRC/engine/src/qwen35/q36_engine.cu" ]]; then
  echo "Pinned Strata submodule not populated. Run: git submodule update --init --recursive vendor/Strata vendor/WeMM-Video" >&2
  exit 1
fi
for prog in cmake git patch nvcc; do
  command -v "$prog" >/dev/null 2>&1 || { echo "Missing required program: $prog" >&2; exit 1; }
done
[[ -f "$PATCH" ]] || { echo "Missing patch: $PATCH" >&2; exit 1; }

echo "[1/4] Preparing fresh source tree (never edits the pinned submodule)..."
[[ ! -e "$WORK" ]] || { echo "Build work directory already exists; choose a new STRATA_WEWM_SRC" >&2; exit 1; }
mkdir -p "$WORK"
tar -C "$SRC" --exclude=.git -cf - . | tar -C "$WORK" -xf -
# Normalize the seven patch targets to LF so the patch also applies on Windows or
# on clones with core.autocrlf=true (the patch itself is LF; upstream Linux is LF).
for rel in engine/src/qwen35/q36_engine.cu \
           terminal/tools/vision/own/own_reader.cpp terminal/tools/vision/own/own_reader.h \
           terminal/tools/vision/own/vit_cpu.cpp terminal/tools/vision/own/vit_cpu.h \
           terminal/tools/vision/own/vit_gpu.cu terminal/tools/vision/own/vit_gpu.h; do
  sed -i 's/\r$//' "$WORK/$rel"
done
echo "[2/4] Applying patches/strata-wemm-video.patch..."
patch --batch --forward -p1 -d "$WORK" < "$PATCH"

SM60_FLAG=()
if [[ "$ARCH" =~ ^[0-9]+$ ]] && (( ARCH < 75 )); then
  SM60_FLAG=(-DSTRATA_EXPERIMENTAL_SM60=ON)
  echo "    Volta/Pascal arch $ARCH: enabling upstream's experimental SM60/Volta code paths (CUDA 12.x required)."
fi
HOST_FLAGS=()
[[ -n "$HOST_CC" ]] && HOST_FLAGS+=("-DCMAKE_C_COMPILER=$HOST_CC")
[[ -n "$HOST_CXX" ]] && HOST_FLAGS+=("-DCMAKE_CXX_COMPILER=$HOST_CXX")

echo "[3/4] Building modified q36 CUDA engine (arch=$ARCH)..."
[[ ! -e "$BUILD_ENGINE" ]] || { echo "Engine build directory already exists; choose a new path" >&2; exit 1; }
cmake -S "$WORK/engine" -B "$BUILD_ENGINE" \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" "${SM60_FLAG[@]}" \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=OFF "${HOST_FLAGS[@]}"
cmake --build "$BUILD_ENGINE" --target strata-q36 -j "$JOBS"
ENGINE_BIN="$(find "$BUILD_ENGINE" -type f -name strata-q36 -perm -111 -print -quit)"
[[ -n "$ENGINE_BIN" ]] || { echo "strata-q36 binary not found after build" >&2; exit 1; }

echo "[4/4] Building patched strata-vision reader (temporal-pair ENC2)..."
[[ ! -e "$BUILD_VISION" ]] || { echo "Vision build directory already exists; choose a new path" >&2; exit 1; }
VISION_CUDA_FLAG=()
if [[ "$BUILD_VISION_CUDA" == "1" ]]; then
  VISION_CUDA_FLAG=(-DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH")
fi
cmake -S "$WORK/terminal/tools/vision" -B "$BUILD_VISION" \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF "${VISION_CUDA_FLAG[@]}" "${HOST_FLAGS[@]}"
cmake --build "$BUILD_VISION" --target strata-vision -j "$JOBS"
VISION_BIN="$(find "$BUILD_VISION" -type f -name strata-vision -perm -111 -print -quit)"
[[ -n "$VISION_BIN" ]] || { echo "strata-vision binary not found after build" >&2; exit 1; }

mkdir -p "$OUT"
cp -f "$ENGINE_BIN" "$OUT/strata-q36"
cp -f "$VISION_BIN" "$OUT/strata-vision"
printf '%s\n' \
  "built_at=$(date -Is)" \
  "upstream_strata=69332f62ec804194c8c32070e49c8bf4610a96a8" \
  "upstream_wemm=c076ad2b6b58d5233e5d103f5b0d504755898d1c" \
  "cuda_cuda_toolkit=$(nvcc --version | tail -2 | head -1)" \
  "cuda_arch=$ARCH" \
  "host_cc=${HOST_CC:-default}" \
  "host_cxx=${HOST_CXX:-default}" \
  "vision_cuda=$BUILD_VISION_CUDA" \
  "strata_q36_sha256=$(sha256sum "$OUT/strata-q36" | awk '{print $1}')" \
  "strata_vision_sha256=$(sha256sum "$OUT/strata-vision" | awk '{print $1}')" \
  > "$OUT/build-info.txt"
cat "$OUT/build-info.txt"
