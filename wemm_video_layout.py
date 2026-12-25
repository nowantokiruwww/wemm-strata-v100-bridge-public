#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WeMM-Video native video layout for Strata.

Reproduces the final language-token layout of WeMM-Video's official native
runtime (and HF ``wemm_media.video_ids``): every pair of sampled frames is a
temporal patch group (temporal_patch_size=2).  One timestamp precedes each
group, followed by <|vision_start|>, ``H*W`` <|video_pad|> tokens, optionally
interleaved <|audio_pad|> tokens, and <|vision_end|>.

Reference semantics:
- WeMM-Video/native/include/native_video.h (frame sampling, timestamps, grid_thw)
- WeMM-Video/native/include/native_audio_layout.h (bundled audio groups)
- WeMM-Video official HF wemm_media.py: video_ids(...)
- official modeling_wemm_moe.py: get_rope_index(...): video_grid_thw is split
  per temporal group into t=1, so each video token gets
  (t,h,w)=(p, p+row, p+col), exactly like a picture; text and interleaved audio
  pads advance sequentially.
"""
from __future__ import annotations

VISION_START = 248053
VISION_END = 248054
IMAGE_PAD = 248056
VIDEO_PAD = 248057
AUDIO_PAD = 248076


def _timestamp_seconds_video_native(seconds: float) -> str:
    return f"<{seconds:.1f} seconds>"


def build_video_ids(tokenizer, metadata: dict, audio_info: list[dict] | None,
                    prompt: str, system: str = "You are a helpful assistant."):
    """Return (input_ids, sve_slots, diagnostics).

    ``sve_slots`` is the ordered list of SVE1 records to concatenate after
    encoding:
      {"kind":"video","pair":p,"nx":W,"ny":H}    one HxW record (row-major)
      {"kind":"audio","token_index":k}            one 1x1 audio soft row
    The engine's build_images maps <|video_pad|> runs to the HxW records and
    <|audio_pad|> runs (mapped to the engine's soft-row slot) to 1x1 records.
    """
    indices = [int(x) for x in metadata["source_frame_indices"]]
    source_fps = float(metadata["fps"])
    if len(indices) < 2 or len(indices) % 2:
        raise ValueError("WeMM video sampling must produce a positive even number of frames")
    pairs = len(indices) // 2
    _t, gh, gw = (int(x) for x in metadata["grid_thw"])
    if _t != pairs:
        raise ValueError(f"grid_thw temporal groups {_t} != sampled frame pairs {pairs}")
    # Qwen3-VL spatial merge 2x2: the LLM receives H*W/4 rows per temporal group.
    ny, nx = gh // 2, gw // 2
    n_video = nx * ny
    groups = [0] * pairs
    total_audio = 0
    if audio_info:
        if len(audio_info) != 1:
            raise ValueError("exactly one audio track is expected for video-with-audio")
        ag = [int(x) for x in audio_info[0]["audio_groups"]]
        if len(ag) != pairs:
            raise ValueError(f"audio_groups length {len(ag)} != video pairs {pairs}")
        groups = ag
        total_audio = sum(groups)
        if total_audio != int(audio_info[0]["audio_tokens"]):
            raise ValueError(f"sum(audio_groups) {total_audio} != audio_tokens {audio_info[0]['audio_tokens']}")

    prefix = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n")
    suffix = (f"\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    ids = tokenizer.encode(prefix, add_special_tokens=False).ids
    slots = []
    timestamps = []
    audio_cursor = 0
    for p in range(pairs):
        left, right = indices[2 * p], indices[2 * p + 1]
        if total_audio:
            # native_audio_layout.h audio-video timestamp arithmetic
            seconds = (left + right) / (2.0 * source_fps)
        else:
            # native_video.h / HF pure-video timestamp arithmetic
            seconds = (left / source_fps + right / source_fps) / 2.0
        timestamps.append(seconds)
        ids.extend(tokenizer.encode(_timestamp_seconds_video_native(seconds), add_special_tokens=False).ids)
        ids.append(VISION_START)
        ids.extend([VIDEO_PAD] * n_video)
        slots.append({"kind": "video", "pair": p, "nx": nx, "ny": ny, "n": n_video})
        for _ in range(groups[p]):
            ids.append(AUDIO_PAD)
            slots.append({"kind": "audio", "token_index": audio_cursor})
            audio_cursor += 1
        ids.append(VISION_END)
    ids.extend(tokenizer.encode(suffix, add_special_tokens=False).ids)
    diag = {"pairs": pairs, "video_tokens_per_pair": n_video, "video_pads": pairs * n_video,
            "audio_pads": total_audio, "groups": groups, "nx": nx, "ny": ny,
            "input_tokens": len(ids), "timestamps": timestamps}
    return ids, slots, diag
