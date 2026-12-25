#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""OpenAI Responses gateway for WeMM-Video-35B-A3B on ONE Tesla V100.

Backed by the WeMM-Strata q36 CUDA fork (video-pad runs + temporal-grouped 3-D M-RoPE)
and the WeMM vision/audio frontends.  Text, image, standalone audio, silent video and
video with its bundled soundtrack are supported.  The original official-native CPU
service remains separate and untouched.
"""
from __future__ import annotations

import json
import os
import queue
import shlex
import shutil
import struct
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import gateway as base
from tokenizers import Tokenizer
from wemm_video_layout import build_video_ids, VIDEO_PAD, AUDIO_PAD, IMAGE_PAD

BASE_DIR = Path(os.environ.get("STRATA_WEWM_BASE", str(Path(__file__).resolve().parent)))
ENGINE = Path(os.environ.get("STRATA_ENGINE", str(BASE_DIR / "bin/strata-q36")))
VISION = Path(os.environ.get("STRATA_VISION", str(BASE_DIR / "bin/strata-vision")))
VIDEO_VISION = Path(os.environ.get("STRATA_WEWM_VIDEO_VISION", str(BASE_DIR / "bin/strata-vision")))
MODEL_DIR = Path(os.environ.get("STRATA_WEWM_MODEL_DIR", str(BASE_DIR / "models/strata")))
MODEL_FILE = MODEL_DIR / "WeMM-Video-35B-A3B-Strata-Q4_K_M.gguf"
MMPROJ = MODEL_DIR / "mmproj.gguf"
TOKENIZER = Path(os.environ.get("STRATA_WEWM_TOKENIZER", str(Path(os.environ.get("WEMM_MODEL_DIR", str(BASE_DIR / "models/native"))) / "tokenizer.json")))
MMPROJ_NATIVE = Path(os.environ.get("WEMM_MODEL_DIR", str(BASE_DIR / "models/native"))) / "mmproj.gguf"
AUDIO_GGUF = Path(os.environ.get("WEMM_MODEL_DIR", str(BASE_DIR / "models/native"))) / "audio.gguf"
NATIVE = BASE_DIR / "install-cpu/bin/wemm-native"
NATIVE_AUDIO = BASE_DIR / "install-cpu/bin/wemm-native-audio"
NATIVE_AUDIO_CUDA = Path(os.environ.get("STRATA_WEWM_AUDIO_CUDA_BIN", str(BASE_DIR / "install-native-cuda70/bin/wemm-native-audio")))
RUNS_DIR = Path(os.environ.get("STRATA_WEWM_RUNS_DIR", str(BASE_DIR / "strata-runs")))
ENGINE_LOG = BASE_DIR / "logs/strata-gateway-engine.log"
HOST = os.environ.get("STRATA_WEWM_HOST", "127.0.0.1")
PORT = int(os.environ.get("STRATA_WEWM_PORT", "18136"))
CONTEXT = int(os.environ.get("STRATA_WEWM_CONTEXT", "8192"))
MAX_OUTPUT_CAP = int(os.environ.get("STRATA_WEWM_MAX_OUTPUT", "1024"))
GPU = os.environ.get("STRATA_WEWM_GPU", "0")
AUX_GPU = os.environ.get("STRATA_WEWM_AUX_GPU", "").strip()
AUDIO_GPU = os.environ.get("STRATA_WEWM_AUDIO_GPU", "") not in ("", "0", "false", "False")
VIDEO_VISION_GPU = os.environ.get("STRATA_WEWM_VIDEO_VISION_GPU", "") not in ("", "0", "false", "False")
AUDIO_GPU_DEVICE = os.environ.get("STRATA_WEWM_AUDIO_GPU_DEVICE", AUX_GPU or GPU)
VISION_GPU_DEVICE = os.environ.get("STRATA_WEWM_VIDEO_VISION_GPU_DEVICE", AUX_GPU or GPU)
ENGINE_EXTRA_ARGS = shlex.split(os.environ.get("STRATA_WEWM_ENGINE_EXTRA_ARGS", ""))
POOL_WORKERS = int(os.environ.get("STRATA_WEWM_POOL_WORKERS", "15"))
CPU_THREADS = int(os.environ.get("STRATA_WEWM_CPU_THREADS", "16"))
API_KEY = os.environ.get("STRATA_WEWM_API_KEY", "")
MODEL_ID = "wemm-video-35b-a3b"
STOP_IDS = {248044, 248046}
MODEL_SIZE = MODEL_FILE.stat().st_size if MODEL_FILE.is_file() else 0
STARTED = time.time()

# Fix the shared protocol layer (parse_request / build_response / Handler) to this deployment.
base.MODEL_ID = MODEL_ID
base.MODEL_ALIASES = {"wemm-video-35b-a3b", "wemm-video-35ba3b", "tencent/WeMM-Video-35BA3B", "tencent/WeMM-Video-35BA3B-GGUF", "wemm"}
base.RUNS_DIR = RUNS_DIR
base.RUNTIME = ENGINE
base.MODEL_DIR = MODEL_DIR
base.REQUIRED_MODEL_FILES = {MODEL_FILE.name: MODEL_SIZE}
base.STARTED_AT = STARTED
base.VERSION = "wemm-strata-video-0.1"
base.API_KEY = API_KEY
base.CONTEXT = CONTEXT
base.DEFAULT_MAX_OUTPUT = min(base.DEFAULT_MAX_OUTPUT, MAX_OUTPUT_CAP)
base.HARD_MAX_OUTPUT = MAX_OUTPUT_CAP


def _template(system: str, user: str) -> str:
    return ("<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + user +
            "<|im_end|>\n<|im_start|>assistant\n thinking\n\n</think>\n\n")


def _done_stats(done: str) -> dict[str, Any]:
    p = done.split()
    try:
        return {"made": int(p[1]), "prompt_tokens": int(p[2]), "prompt_ms": float(p[3]),
                "decode_ms": float(p[4]), "finish": p[5] if len(p) > 5 else "eos"}
    except Exception as exc:
        raise base.APIError(502, f"could not parse Strata DONE line: {done[:200]} ({exc})", "engine_protocol") from exc


class Backend:
    def __init__(self) -> None:
        for p in (ENGINE, VISION, MODEL_FILE, MMPROJ, MMPROJ_NATIVE, TOKENIZER, NATIVE, NATIVE_AUDIO, AUDIO_GGUF):
            if not p.is_file():
                raise RuntimeError(f"required file missing: {p}")
        if not os.access(ENGINE, os.X_OK) or not os.access(VISION, os.X_OK) or not os.access(NATIVE, os.X_OK) or not os.access(NATIVE_AUDIO, os.X_OK):
            raise RuntimeError("required executable missing execute permission")
        self.tok = Tokenizer.from_file(str(TOKENIZER)).compile()
        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue[str | None] = queue.Queue()
        self.info: list[str] = []
        self.err_handle = None
        self._start_engine()

    def _reader(self, proc, q):
        try:
            for raw in iter(proc.stdout.readline, b""):
                q.put(raw.decode("utf-8", "replace").rstrip("\r\n"))
        except Exception:
            pass
        finally:
            q.put(None)

    def _stop_engine(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.write(b"QUIT\n"); proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self.err_handle is not None:
            try:
                self.err_handle.close()
            except Exception:
                pass
            self.err_handle = None

    def _start_engine(self) -> None:
        self._stop_engine()
        BASE_DIR.joinpath("logs").mkdir(parents=True, exist_ok=True)
        self.err_handle = open(ENGINE_LOG, "ab", buffering=0)
        self.err_handle.write(("\n===== gateway engine start " + time.strftime("%Y-%m-%dT%H:%M:%S%z") + " =====\n").encode())
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = GPU
        cmd = [str(ENGINE), "--serve", "--vision", "--model", str(MODEL_FILE), "--max-context", str(CONTEXT),
               "--mtp", "0", "--pool-workers", str(POOL_WORKERS)] + ENGINE_EXTRA_ARGS
        self.q = queue.Queue()
        self.info = []
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err_handle,
                                     cwd=str(BASE_DIR), env=env, bufsize=0)
        threading.Thread(target=self._reader, args=(self.proc, self.q), daemon=True).start()
        deadline = time.time() + 180
        while time.time() < deadline:
            try:
                line = self.q.get(timeout=max(0.1, min(1.0, deadline - time.time())))
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"Strata engine exited during startup, see {ENGINE_LOG}")
                continue
            if line is None:
                raise RuntimeError(f"Strata engine EOF during startup, see {ENGINE_LOG}")
            if line.startswith("INFO"):
                self.info.append(line)
            if line.startswith("READY"):
                self.info.append(line)
                return
            if line.startswith("ERR"):
                raise RuntimeError("Strata engine startup error: " + line[:300])
        raise RuntimeError("Strata engine startup timed out after 180s")

    def _ensure_engine(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self._start_engine()

    def _request(self, line: str, timeout: int = 600) -> tuple[list[int], str]:
        self._ensure_engine()
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write((line + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        tokens: list[int] = []
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                got = self.q.get(timeout=max(0.1, min(1.0, deadline - time.time())))
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise base.APIError(502, f"Strata engine exited while serving (rc {self.proc.returncode}); see logs", "engine_exited")
                continue
            if got is None:
                raise base.APIError(502, "Strata engine closed its output while serving; see logs", "engine_eof")
            if got.startswith("T "):
                try:
                    tokens.append(int(got.split()[1]))
                except Exception:
                    raise base.APIError(502, f"bad Strata token line: {got[:120]}", "engine_protocol")
            elif got.startswith("DONE"):
                return tokens, got
            elif got.startswith(("ERR", "BADM")):
                raise base.APIError(502, f"Strata engine error: {got[:500]}", "engine_error")
            # PP progress / INFO / STAT lines are intentionally ignored here.
        raise base.APIError(504, f"Strata engine request exceeded {timeout}s", "engine_timeout")

    def _decode(self, tokens: list[int]) -> str:
        # tokenizers 1.0: decode(ids) -> str; decode_tokens(ids) returns one piece per token.
        text = self.tok.decode(tokens)
        # Defensive: strip a trailing turn terminator if the compiled decoder kept it as text.
        for tag in ("<|im_end|>", "<|endoftext|>"):
            if text.endswith(tag):
                text = text[:-len(tag)]
        return text

    def _encode_image(self, raw: bytes, ext: str, run_dir: Path) -> tuple[Path, int, float]:
        work = run_dir / "vision"
        work.mkdir(parents=True, exist_ok=True)
        name = "input" + ext
        (work / name).write_bytes(raw)
        out_name = "image.sve"
        t0 = time.monotonic()
        p = subprocess.Popen([str(VISION), "--mmproj", str(MMPROJ), "--model", str(MODEL_FILE), "--threads", str(CPU_THREADS), "--max-tokens", "1024"],
                             cwd=str(work), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             encoding="utf-8", errors="replace", bufsize=1)
        try:
            def read_line(timeout: float) -> str:
                q: queue.Queue[str | None] = queue.Queue()
                threading.Thread(target=lambda: q.put(p.stdout.readline()), daemon=True).start()
                try:
                    line = q.get(timeout=timeout)
                except queue.Empty:
                    raise base.APIError(504, "WeMM vision projector did not answer in time", "vision_timeout")
                if not line:
                    raise base.APIError(502, "WeMM vision projector exited early: " + (p.stderr.read() if p.stderr else "")[-500:], "vision_failed")
                return line.strip()
            ready = read_line(90)
            if not ready.startswith("READY"):
                raise base.APIError(502, f"WeMM vision projector failed to start: {ready[:300]}", "vision_failed")
            p.stdin.write(f"ENC {name} {out_name}\n"); p.stdin.flush()
            answer = read_line(150)
            if not answer.startswith("OK"):
                raise base.APIError(502, f"WeMM vision encode failed: {answer[:300]}", "vision_failed")
            parts = answer.split()
            n = int(parts[1])
            out = work / out_name
            if not out.is_file() or out.stat().st_size == 0:
                raise base.APIError(502, "WeMM vision encoder returned no embeddings file", "vision_failed")
            return out, n, time.monotonic() - t0
        finally:
            try:
                p.stdin.write("QUIT\n"); p.stdin.flush()
            except Exception:
                pass
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()

    def _encode_audio(self, audios: list[tuple[bytes, str]], parsed: dict[str, Any], run_dir: Path) -> tuple[Path, list[int], float]:
        media = run_dir / "media"
        media.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for i, (raw, ext) in enumerate(audios):
            p = media / f"audio-{i}{ext}"
            p.write_bytes(raw)
            paths.append(p)
        t0 = time.monotonic()
        prep_out = run_dir / "prepared.json"
        cmd = [str(NATIVE), "--prepare-only", "--prompt", parsed["prompt"], "--system", parsed["system"],
               "--output", str(prep_out), "--audio-proj", str(AUDIO_GGUF), "--threads", str(CPU_THREADS)]
        for p in paths:
            cmd += ["--audio", str(p)]
        cp = subprocess.run(cmd, cwd=str(run_dir), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
        if cp.returncode != 0:
            raise base.APIError(500, f"WeMM audio frontend prepare failed: {(cp.stderr or cp.stdout)[-500:]}", "audio_prepare_failed")
        try:
            prep = json.loads((prep_out.read_text(encoding="utf-8")))
            req = json.loads(Path(prep["request"]).read_text(encoding="utf-8"))
            prompt = str(req["prompt"])
        except Exception as exc:
            raise base.APIError(500, f"could not read prepared WeMM audio request: {exc}", "audio_prepare_failed") from exc
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        n_audio = ids.count(248076)
        emb = bytearray()
        enc_meta = []
        for i, p in enumerate(paths):
            out_dir = run_dir / f"audio-encode-{i}"
            self._run_audio_tower(p, out_dir, run_dir, 600, "audio_encode_failed", "WeMM audio tower")
            try:
                comp = json.loads((out_dir / "completion.json").read_text(encoding="utf-8"))
            except Exception:
                comp = {}
            enc_meta.append(comp)
            files = sorted(out_dir.glob("segment-*-audio_embeddings.f32"), key=lambda x: int(x.name.split("-")[1]))
            if not files:
                raise base.APIError(500, "WeMM audio tower produced no embedding files", "audio_encode_failed")
            for f in files:
                emb.extend(f.read_bytes())
        row_bytes = 2048 * 4
        if len(emb) % row_bytes:
            raise base.APIError(500, f"audio embedding byte size {len(emb)} is not a multiple of {row_bytes}", "audio_encode_failed")
        rows = len(emb) // row_bytes
        if rows != n_audio:
            raise base.APIError(500, f"audio rows {rows} != audio placeholders {n_audio}", "audio_encode_failed")
        # One SVE1 1x1 record per audio row. Engine replaces each audio pad embedding and assigns
        # sequential (p,p,p) M-RoPE positions, matching WeMM's native audio layout exactly.
        sve = run_dir / "audio_soft_prompt.sve1"
        with sve.open("wb") as f:
            header = struct.pack("<5i", 0x31455653, 1, 1, 1, 2048)
            for j in range(rows):
                f.write(header)
                f.write(emb[j * row_bytes:(j + 1) * row_bytes])
        # The engine's soft-row slot is <|image_pad|>; the row overwrites its embedding and the
        # 1x1 geometry gives all three M-RoPE axes the same position, exactly like audio tokens.
        engine_ids = [248056 if t == 248076 else t for t in ids]
        extra = {"audio_rows": rows, "audio_encode_seconds": round(time.monotonic() - t0, 2),
                 "audio_encoder_clock": [round(float(c.get("seconds", 0)), 2) for c in enc_meta if isinstance(c, dict)]}
        (run_dir / "bridge-audio-meta.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")
        return sve, engine_ids, time.monotonic() - t0

    def _run_audio_tower(self, src: Path, out_dir: Path, run_dir: Path, timeout: int, error_code: str, label: str) -> None:
        """Run the official Whisper/QFormer tower on CPU or CUDA as configured."""
        if AUDIO_GPU:
            if not NATIVE_AUDIO_CUDA.is_file() or not os.access(NATIVE_AUDIO_CUDA, os.X_OK):
                raise base.APIError(503, f"CUDA wemm-native-audio is not installed at {NATIVE_AUDIO_CUDA}", error_code)
            cmd = [str(NATIVE_AUDIO_CUDA), "--audio", str(src), "--audio-proj", str(AUDIO_GGUF), "--output", str(out_dir),
                   "--gpu", "--threads", str(CPU_THREADS), "--compute", "bf16"]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = AUDIO_GPU_DEVICE
        else:
            cmd = [str(NATIVE_AUDIO), "--audio", str(src), "--audio-proj", str(AUDIO_GGUF), "--output", str(out_dir),
                   "--cpu", "--threads", str(CPU_THREADS), "--compute", "bf16"]
            env = None
        cp = subprocess.run(cmd, cwd=str(run_dir), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
        if cp.returncode != 0:
            raise base.APIError(500, f"{label} failed: {(cp.stderr or cp.stdout)[-1000:]}", error_code)

    def _encode_video(self, raw: bytes, ext: str, use_audio: bool, parsed: dict[str, Any], run_dir: Path) -> tuple[Path, list[int], dict[str, Any]]:
        """WeMM native two-frame temporal patch video -> Strata <|video_pad|> soft rows.

        The official Tencent preprocessor supplies the sampled/resized frames and
        timestamps; the patched Strata vision reader encodes each frame pair with
        temporal tap 0/1 (one token grid per pair).  Prompt IDs are rebuilt exactly
        as official wemm_media.video_ids / native runtime (timestamps + vision_start
        + video_pad runs + interleaved bundled audio pads + vision_end).
        """
        moments = {"prepare_started": time.monotonic()}
        if not VIDEO_VISION.is_file() or not os.access(VIDEO_VISION, os.X_OK):
            raise base.APIError(503, f"video-capable strata-vision is not installed at {VIDEO_VISION}", "video_engine_missing")
        media_dir = run_dir / "media"
        media_dir.mkdir(parents=True, exist_ok=True)
        video_path = media_dir / f"video-0{ext}"
        video_path.write_bytes(raw)
        prepared_path = run_dir / "video-prepared.json"
        cmd = [str(NATIVE), "--prepare-only", "--prompt", parsed["prompt"], "--system", parsed["system"],
               "--output", str(prepared_path), "--audio-proj", str(AUDIO_GGUF), "--audio-compute", "bf16",
               "--threads", str(CPU_THREADS), "--video-audio" if use_audio else "--video", str(video_path)]
        cp = subprocess.run(cmd, cwd=str(run_dir), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
        if cp.returncode != 0:
            raise base.APIError(500, f"WeMM video frontend prepare failed: {(cp.stderr or cp.stdout)[-1000:]}", "video_prepare_failed")
        req_path = Path(str(prepared_path) + ".evidence/request.json")
        try:
            req = json.loads(req_path.read_text(encoding="utf-8"))
            metadata = req["native_video_metadata"]
            frames = [str(m["path"]) for m in req.get("native_prepared_media", []) if m.get("video_frame")]
            audio_info = req.get("native_audio") or []
        except Exception as exc:
            raise base.APIError(500, f"could not read WeMM prepared video metadata: {exc}", "video_prepare_failed") from exc
        if len(frames) < 2 or len(frames) % 2:
            raise base.APIError(500, f"WeMM video preparation returned {len(frames)} frames (need an even count >=2)", "video_layout")
        moments["prepared"] = time.monotonic()

        # Bundled soundtrack: official WeMM Whisper/QFormer reads the same mp4's audio track.
        total_audio = sum(int(a.get("audio_tokens", 0) or 0) for a in audio_info)
        audio_rows_raw = bytearray()
        if total_audio > 0:
            aout = run_dir / "video-audio-encode"
            self._run_audio_tower(video_path, aout, run_dir, 900, "video_audio_failed", "WeMM video audio tower")
            afiles = sorted(aout.glob("segment-*-audio_embeddings.f32"), key=lambda x: int(x.name.split("-")[1]))
            if not afiles:
                raise base.APIError(500, "WeMM video audio tower produced no embeddings", "video_audio_failed")
            for af in afiles:
                audio_rows_raw.extend(af.read_bytes())
        if total_audio and len(audio_rows_raw) != total_audio * 2048 * 4:
            raise base.APIError(500, f"bundled audio bytes {len(audio_rows_raw)} do not match {total_audio} audio tokens", "video_layout")
        moments["audio_encoded"] = time.monotonic()

        ids, slots, diag = build_video_ids(self.tok, metadata, audio_info if total_audio else None,
                                           parsed["prompt"], parsed["system"])
        n_video_pad = ids.count(VIDEO_PAD)
        n_audio_pad = ids.count(AUDIO_PAD)
        if n_video_pad != diag["video_pads"] or n_audio_pad != total_audio:
            raise base.APIError(500, "video token layout count mismatch", "video_layout")

        # Encode all temporal frame pairs through the patched own vision tower.
        work = run_dir / "video-vision"
        work.mkdir(parents=True, exist_ok=True)
        vision_err_path = work / "vision.stderr"
        q: queue.Queue[str | None] = queue.Queue()
        errf = open(vision_err_path, "wb")
        vision_cmd = [str(VIDEO_VISION), "--mmproj", str(MMPROJ), "--model", str(MODEL_FILE),
                      "--threads", str(CPU_THREADS), "--max-tokens", "4096"]
        vision_env = dict(os.environ)
        if VIDEO_VISION_GPU:
            vision_cmd.append("--gpu")
            vision_env["CUDA_VISIBLE_DEVICES"] = VISION_GPU_DEVICE
        vp = subprocess.Popen(vision_cmd,
                              cwd=str(work), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf,
                              text=True, encoding="utf-8", errors="replace", bufsize=1, env=vision_env)

        def reader():
            try:
                for line in iter(vp.stdout.readline, ""):
                    q.put(line.rstrip("\r\n"))
            except Exception:
                pass
            finally:
                q.put(None)
        threading.Thread(target=reader, daemon=True).start()

        def wait_line(timeout: float, what: str) -> str:
            try:
                line = q.get(timeout=timeout)
            except queue.Empty:
                try:
                    vp.kill()
                except Exception:
                    pass
                raise base.APIError(504, f"WeMM video vision {what} exceeded {timeout}s", "video_vision_timeout")
            if line is None:
                try:
                    tail = vision_err_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                except Exception:
                    tail = ""
                raise base.APIError(502, f"WeMM video vision exited during {what}: {tail}", "video_vision_failed")
            return line.strip()

        video_records: list[bytes] = []
        try:
            ready = wait_line(90, "startup")
            if not ready.startswith("READY"):
                raise base.APIError(502, f"WeMM video vision failed to start: {ready[:300]}", "video_vision_failed")
            for pair in range(diag["pairs"]):
                f0, f1 = frames[2 * pair], frames[2 * pair + 1]
                if not Path(f0).is_file() or not Path(f1).is_file():
                    raise base.APIError(500, f"prepared video frame missing for pair {pair}", "video_prepare_failed")
                out_pair = work / f"pair-{pair:03d}.sve"
                vp.stdin.write(f"ENC2 {f0} {f1} {out_pair}\n"); vp.stdin.flush()
                ans = wait_line(240, f"pair {pair}")
                if not ans.startswith("OK"):
                    raise base.APIError(502, f"WeMM video temporal pair {pair} failed: {ans[:300]}", "video_vision_failed")
                if not out_pair.is_file() or out_pair.stat().st_size == 0:
                    raise base.APIError(502, f"WeMM video vision returned no embeddings for pair {pair}", "video_vision_failed")
                video_records.append(out_pair.read_bytes())
        finally:
            try:
                vp.stdin.write("QUIT\n"); vp.stdin.flush()
            except Exception:
                pass
            try:
                vp.wait(timeout=8)
            except Exception:
                try:
                    vp.kill()
                except Exception:
                    pass
            errf.close()
        if len(video_records) != diag["pairs"]:
            raise base.APIError(500, f"video encoded pairs {len(video_records)} != {diag['pairs']}", "video_layout")
        moments["vision_encoded"] = time.monotonic()

        # Assemble one SVE1 file in prompt order: one HxW record per temporal pair,
        # and one 1x1 record per interleaved audio pad (row order = audio model order).
        sve = run_dir / "video_soft_prompt.sve1"
        audio_cursor = 0
        with sve.open("wb") as f:
            for slot in slots:
                if slot["kind"] == "video":
                    f.write(video_records[int(slot["pair"])])
                else:
                    j = int(slot["token_index"])
                    f.write(struct.pack("<5i", 0x31455653, 1, 1, 1, 2048))
                    off = j * 8192
                    f.write(audio_rows_raw[off:off + 8192])
                    audio_cursor += 1
        if audio_cursor != total_audio:
            raise base.APIError(500, "video audio embedding rows count mismatch", "video_layout")
        # Engine slot: <|video_pad|> stays 248057 (real video runs, HxW 3-D M-RoPE);
        # interleaved audio pads use 1x1 image soft rows so all three positions are sequential.
        engine_ids = [IMAGE_PAD if t == AUDIO_PAD else t for t in ids]
        extra = {"video_pairs": diag["pairs"], "video_tokens_per_pair": diag["video_tokens_per_pair"],
                 "video_pads": diag["video_pads"], "video_audio": bool(total_audio),
                 "video_audio_tokens": total_audio, "video_grid_thw": list(metadata["grid_thw"]),
                 "video_prepare_seconds": round(moments["prepared"] - moments["prepare_started"], 2),
                 "video_audio_encode_seconds": round(moments["audio_encoded"] - moments["prepared"], 2),
                 "video_vision_encode_seconds": round(moments["vision_encoded"] - moments["audio_encoded"], 2)}
        (run_dir / "bridge-video-meta.json").write_text(json.dumps({**extra, "slots": len(slots), "input_tokens": len(ids),
            "timestamps": diag["timestamps"][:5], "audio_groups": diag["groups"]}, ensure_ascii=False, indent=2), encoding="utf-8")
        return sve, engine_ids, extra

    def run_native(self, parsed: dict[str, Any], run_dir: Path) -> dict[str, Any]:
        started = time.monotonic()
        media = parsed["media"]
        if media["video"] and (media["audio"] or media["image"]):
            raise base.APIError(400, "this bridge accepts one standalone video (optionally with its bundled soundtrack), not a mix with separate image/audio inputs", "unsupported_combination", "input")
        if media["audio"] and media["image"]:
            raise base.APIError(400, "this experimental Strata bridge accepts either standalone audio or image(s), not both in one request", "unsupported_combination", "input")
        if len(media["image"]) > 1:
            raise base.APIError(400, "this experimental Strata bridge supports one image per request", "unsupported_media", "input")
        max_new = int(parsed["max_output_tokens"])
        if max_new < 1 or max_new > MAX_OUTPUT_CAP:
            raise base.APIError(400, f"max_output_tokens must be in 1..{MAX_OUTPUT_CAP}", "invalid_value", "max_output_tokens")
        kind = "video" if media["video"] else "audio" if media["audio"] else "image" if media["image"] else "text"
        engine_result: dict[str, Any]
        if kind == "video":
            raw, ext, use_audio = media["video"][0]
            sve, ids, extra = self._encode_video(raw, ext, use_audio, parsed, run_dir)
            if len(ids) + max_new > CONTEXT:
                raise base.APIError(400, f"prompt ({len(ids)} tokens) + max_new ({max_new}) exceeds this engine's context ({CONTEXT})", "context_exceeded", "input")
            tokens, done = self._request(f"GENI {max_new} temperature=0 seed=1 {sve} " + ",".join(map(str, ids)), timeout=900)
            stats = _done_stats(done)
        elif kind == "audio":
            sve, ids, audio_seconds = self._encode_audio(media["audio"], parsed, run_dir)
            if len(ids) + max_new > CONTEXT:
                raise base.APIError(400, f"prompt ({len(ids)} tokens) + max_new ({max_new}) exceeds this engine's context ({CONTEXT})", "context_exceeded", "input")
            tokens, done = self._request(f"GENI {max_new} temperature=0 seed=1 {sve} " + ",".join(map(str, ids)), timeout=600)
            stats = _done_stats(done)
            extra = {"audio_encode_seconds": round(audio_seconds, 2), "audio_rows": ids.count(248056)}
        elif kind == "image":
            raw, ext = media["image"][0]
            sve, n_tokens, vision_seconds = self._encode_image(raw, ext, run_dir)
            prompt = _template(parsed["system"], "<|vision_start|><|image_pad|><|vision_end|>\n" + parsed["prompt"])
            ids0 = self.tok.encode(prompt, add_special_tokens=False).ids
            ids: list[int] = []
            expanded = False
            for j, t in enumerate(ids0):
                if t == 248056 and j > 0 and ids0[j - 1] == 248053 and not expanded:
                    ids.extend([248056] * n_tokens)
                    expanded = True
                else:
                    ids.append(t)
            if not expanded:
                raise base.APIError(500, "could not expand the image pad placeholder in tokenized WeMM prompt", "vision_layout")
            if len(ids) + max_new > CONTEXT:
                raise base.APIError(400, f"prompt ({len(ids)} tokens) + max_new ({max_new}) exceeds this engine's context ({CONTEXT})", "context_exceeded", "input")
            tokens, done = self._request(f"GENI {max_new} temperature=0 seed=1 {sve} " + ",".join(map(str, ids)), timeout=600)
            stats = _done_stats(done)
            extra = {"vision_encode_seconds": round(vision_seconds, 2), "vision_tokens": n_tokens}
        else:
            prompt = _template(parsed["system"], parsed["prompt"])
            ids = self.tok.encode(prompt, add_special_tokens=False).ids
            if len(ids) + max_new > CONTEXT:
                raise base.APIError(400, f"prompt ({len(ids)} tokens) + max_new ({max_new}) exceeds this engine's context ({CONTEXT})", "context_exceeded", "input")
            tokens, done = self._request(f"GEN {max_new} temperature=0 seed=1 " + ",".join(map(str, ids)), timeout=600)
            stats = _done_stats(done)
            extra = {}
        trimmed = []
        for t in tokens:
            if t in STOP_IDS:
                break
            trimmed.append(t)
        text = self._decode(trimmed)
        finish_raw = stats.get("finish", "stop")
        finish = "length" if finish_raw == "length" else "eos"
        elapsed = time.monotonic() - started
        engine_result = {"text": text, "generated": tokens, "token_ids": tokens, "input_tokens": len(ids),
                         "finish_reason": finish, "prefill_seconds": stats.get("prompt_ms", 0.0) / 1000.0,
                         "seconds": (stats.get("prompt_ms", 0.0) + stats.get("decode_ms", 0.0)) / 1000.0,
                         "runtime": f"WeMM-Strata q36 CUDA engine (video-pad/3D-M-RoPE fork) on one V100 (GPU visible index {GPU}; hybrid VRAM+CPU experts; --mtp 0)",
                         "native_audio": kind == "audio" or (kind == "video" and bool(extra.get("video_audio"))),
                         "has_audio": kind == "audio" or (kind == "video" and bool(extra.get("video_audio"))),
                         "_gateway_elapsed_seconds": elapsed, "wemm_extra": {**extra, "strata_done": stats, "input_kind": kind}}
        (run_dir / "bridge-diagnostics.json").write_text(json.dumps({k: v for k, v in engine_result.items() if k not in ("token_ids", "input_token_ids")}, ensure_ascii=False, indent=2), encoding="utf-8")
        return engine_result

    def health(self) -> dict[str, Any]:
        alive = self.proc is not None and self.proc.poll() is None
        busy = base.RUN_LOCK.locked()
        return {"status": "ok" if alive else "unavailable", "ready": alive, "busy": busy,
                "engine": "strata-weMM-q36", "engine_note": "WeMM-Strata q36 CUDA fork on one V100; <|video_pad|> + temporal-grouped 3-D M-RoPE; WeMM vision/audio towers bridged externally; not wemm-native",
                "model": MODEL_ID, "model_dir": str(MODEL_DIR), "runtime": str(ENGINE), "gpu_visible": GPU,
                "context": CONTEXT, "mtp": 0, "video_capable": VIDEO_VISION.is_file() and os.access(VIDEO_VISION, os.X_OK),
                "video_vision_reader": str(VIDEO_VISION), "adapter_version": base.VERSION, "uptime_seconds": round(time.time() - STARTED, 1),
                "audio_gpu": AUDIO_GPU, "video_vision_gpu": VIDEO_VISION_GPU, "aux_gpu": AUX_GPU,
                "engine_extra_args": ENGINE_EXTRA_ARGS,
                "engine_info": self.info, "problems": [] if alive else ["Strata engine is not running"]}


backend = Backend()
base._run_native = backend.run_native
base.readiness = backend.health

_orig_build_response = base.build_response


def _build_response(response_id, parsed, engine, run_id, created_at, status=None, include_output=True):
    resp = _orig_build_response(response_id, parsed, engine, run_id, created_at, status=status, include_output=include_output)
    w = resp.get("wemm", {})
    w.update({"engine": "strata-weMM-q36", "engine_note": "WeMM-Strata q36 CUDA fork on one V100; real <|video_pad|> + temporal-grouped 3-D M-RoPE; external WeMM vision/audio frontends; not wemm-native",
              "strata_engine_info": backend.info})
    w.update(engine.get("wemm_extra", {}))
    resp["metadata"]["engine"] = "strata-weMM-q36"
    resp["metadata"]["not_strata"] = "false"
    return resp


base.build_response = _build_response

# Opt-in experimental Responses tool bridge; original media behavior is retained.
if os.environ.get('STRATA_EXPERIMENTAL_TOOL_BRIDGE') == '1':
    from tool_gateway_hooks import install
    install(base, backend, context=CONTEXT, model_id=MODEL_ID,
            stop_ids=STOP_IDS, done_stats=_done_stats)


class Handler(base.Handler):
    server_version = "wemm-strata-bridge/" + base.VERSION

    def do_GET(self):  # noqa: N802
        if urlsplit(self.path).path == "/":
            self._json(200, {"service": "wemm-strata-bridge", "version": base.VERSION, "engine": "strata-weMM-q36", "gpu": "Tesla V100-SXM2-16GB x1 (visible index " + GPU + ")",
                             "model": MODEL_ID, "endpoints": ["GET /health", "GET /v1/models", "POST /v1/responses"]})
        else:
            super().do_GET()


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    httpd = base.ThreadingHTTPServer((HOST, PORT), Handler)
    httpd.daemon_threads = True
    sys.stderr.write(f"wemm-strata-bridge listening {HOST}:{PORT}; Strata engine ready on V100 visible GPU {GPU}, ctx={CONTEXT}, http={base.VERSION}\n")
    sys.stderr.flush()
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        backend._stop_engine()


if __name__ == "__main__":
    main()
