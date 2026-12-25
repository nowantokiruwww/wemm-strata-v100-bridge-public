#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Recreate the Strata-compatible WeMM-Video-35B-A3B language GGUF.
# This is intentionally a recipe, not an auto-run installer: it reads ~24 GB and
# writes ~21 GB. Verify paths and free disk space before running.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${STRATA_WEWM_BASE:-$ROOT}"
SRC="${WEMM_OFFICIAL_GGUF:-$BASE/models/native}"
DST="${STRATA_WEWM_MODEL_DIR:-$BASE/models/strata}"
QUANT="${LLAMA_QUANTIZE:-$BASE/build-quant/bin/llama-quantize}"
OUT="$DST/WeMM-Video-35B-A3B-Strata-Q4_K_M.gguf"
EXPECTED_SHA256="b77580dbee0b93e517c4feb3946bea247121b97737794c107174895b538fe11f"
PINNED_COMMIT="88aaf325a7026ac1127d0897394b0a3d6413dc2a"

if [[ ! -x "$QUANT" ]]; then
  cat >&2 <<EOF
Missing llama-quantize at $QUANT
Build it from the pinned official llama.cpp (the same source pin as Tencent's native runtime):
  git clone https://github.com/ggml-org/llama.cpp.git
  git -C llama.cpp fetch --depth=1 origin $PINNED_COMMIT
  git -C llama.cpp checkout --detach FETCH_HEAD
  cmake -S llama.cpp -B build-quant -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF \\
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF \\
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_APP=OFF -DLLAMA_CURL=OFF
  cmake --build build-quant --target llama-quantize -j 16
EOF
  exit 1
fi

if [[ -e "$OUT" ]]; then
  echo "Refusing to overwrite existing output: $OUT" >&2
  exit 1
fi

for f in language.gguf mmproj.gguf audio.gguf tokenizer.json; do
  [[ -s "$SRC/$f" ]] || { echo "Missing $SRC/$f" >&2; exit 1; }
done

mkdir -p "$DST"
echo "Quantizing official $SRC/language.gguf -> $OUT (Q4_K_M; only BF16 dense tensors change)"
"$QUANT" "$SRC/language.gguf" "$OUT" Q4_K_M 16
# Keep a copy of the matching vision projector beside the language file. Do NOT
# put audio.gguf in this directory: Strata's terminal folder scanner would see
# two model files. The audio GGUF stays in the original official directory.
if [[ -e "$DST/mmproj.gguf" ]]; then
  cmp -s "$SRC/mmproj.gguf" "$DST/mmproj.gguf" || { echo "Projector differs; refusing overwrite" >&2; exit 1; }
else
  cp "$SRC/mmproj.gguf" "$DST/mmproj.gguf"
fi
touch "$OUT.done"

actual="$(sha256sum "$OUT" | awk '{print $1}')"
echo "SHA-256: $actual"
if [[ "$actual" != "$EXPECTED_SHA256" ]]; then
  echo "WARNING: hash differs from the 2026-12-21 backup reference ($EXPECTED_SHA256)." >&2
  echo "This may be due to llama.cpp build differences; verify the file loads in Strata." >&2
  exit 2
fi
echo "OK: matches the backup reference hash."
