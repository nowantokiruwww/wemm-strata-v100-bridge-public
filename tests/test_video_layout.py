#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib layout unit tests (no tokenizer / weights required).

Run: python tests/test_video_layout.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wemm_video_layout import build_video_ids, VIDEO_PAD, AUDIO_PAD, VISION_START, VISION_END


class FakeTokenizer:
    """One token per character plus explicit special tags; enough to check structure."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|video_pad|>", "<|audio_pad|>", "<think>", "</think>"]
    IDS = {"<|im_start|>": 248045, "<|im_end|>": 248046, "<|vision_start|>": 248053, "<|vision_end|>": 248054,
           "<|video_pad|>": VIDEO_PAD, "<|audio_pad|>": AUDIO_PAD, "<think>": 248068, "</think>": 248069}

    class Enc:
        def __init__(self, ids): self.ids = ids

    def encode(self, text, add_special_tokens=False):
        out = []
        i = 0
        while i < len(text):
            for tag in self.SPECIALS:
                if text.startswith(tag, i):
                    out.append(self.IDS[tag]); i += len(tag); break
            else:
                out.append(ord(text[i])); i += 1
        return self.Enc(out)


def main():
    tok = FakeTokenizer()
    meta = {"source_frame_indices": [0, 2, 5, 7], "fps": 5.0, "grid_thw": [2, 12, 16]}
    silent, slots, diag = build_video_ids(tok, meta, None, "What happens?", "You are a helpful assistant.")
    assert diag["pairs"] == 2 and diag["video_tokens_per_pair"] == 48 and diag["video_pads"] == 96
    assert silent.count(VIDEO_PAD) == 96 and silent.count(AUDIO_PAD) == 0
    assert silent.count(VISION_START) == 2 and silent.count(VISION_END) == 2
    assert len(slots) == 2 and all(s["kind"] == "video" and s["nx"] == 8 and s["ny"] == 6 for s in slots)
    # two timestamps: (0/5+2/5)/2=0.2s and (5/5+7/5)/2=1.2s
    txt = "".join(chr(x) for x in silent if x < 1000)
    assert "<0.2 seconds>" in txt and "<1.2 seconds>" in txt, txt[:500]

    audio = [{"audio_tokens": 7, "audio_groups": [3, 4]}]
    av, slots2, diag2 = build_video_ids(tok, meta, audio, "What happens?", "You are a helpful assistant.")
    assert av.count(AUDIO_PAD) == 7 and diag2["audio_pads"] == 7
    assert [s["kind"] for s in slots2] == ["video", "audio", "audio", "audio", "video", "audio", "audio", "audio", "audio"]
    # audio pads are interleaved inside each vision_start/vision_end group
    first_end = av.index(VISION_END)
    assert av[first_end - 3:first_end] == [AUDIO_PAD] * 3
    # exact count arithmetic: silent 96 pads + audio 7 pads + text/special tokens
    assert len(av) == len(silent) + 7
    print("VIDEO_LAYOUT_UNIT_OK", diag, diag2)


if __name__ == "__main__":
    main()
