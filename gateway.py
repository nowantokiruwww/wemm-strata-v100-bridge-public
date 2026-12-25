#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal OpenAI Responses API adapter for the official Tencent WeMM-Video native GGUF runtime.

This service does NOT use the Strata engine. Strata does not ship a WeMM-Video family;
this adapter invokes Tencent's official one-shot `wemm-native` (CPU) process instead.

Supported:
  GET  /health
  GET  /v1/models
  GET  /v1/models/{id}
  POST /v1/responses   (text, standalone native audio, images, one video; streaming or non-streaming)

The runner is greedy/one-shot, so a streaming response is emitted as SSE after generation
completes. It is protocol-compatible SSE, not token-live streaming.
"""
from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(os.environ.get("WEMM_BASE_DIR", str(Path(__file__).resolve().parent)))
RUNTIME = Path(os.environ.get("WEMM_RUNTIME", str(BASE_DIR / "install-cpu/bin/wemm-native")))
MODEL_DIR = Path(os.environ.get("WEMM_MODEL_DIR", str(BASE_DIR / "models/native")))
RUNS_DIR = Path(os.environ.get("WEMM_RUNS_DIR", str(BASE_DIR / "runs")))
HOST = os.environ.get("WEMM_HOST", "127.0.0.1")
PORT = int(os.environ.get("WEMM_PORT", "18135"))
MODEL_ID = os.environ.get("WEMM_MODEL_ID", "wemm-video-35b-a3b")
MODEL_ALIASES = {
    MODEL_ID,
    "wemm-video-35b-a3b",
    "wemm-video-35ba3b",
    "tencent/WeMM-Video-35BA3B",
    "tencent/WeMM-Video-35BA3B-GGUF",
}
THREADS = int(os.environ.get("WEMM_THREADS", "16"))
CONTEXT = int(os.environ.get("WEMM_CONTEXT", "73728"))
BATCH = int(os.environ.get("WEMM_BATCH", "512"))
FPS = os.environ.get("WEMM_FPS", "2")
MAX_FRAMES = int(os.environ.get("WEMM_MAX_FRAMES", "128"))
TOTAL_PIXELS = int(os.environ.get("WEMM_TOTAL_PIXELS", "25165824"))
DEFAULT_MAX_OUTPUT = int(os.environ.get("WEMM_DEFAULT_MAX_OUTPUT", "256"))
HARD_MAX_OUTPUT = int(os.environ.get("WEMM_HARD_MAX_OUTPUT", "2048"))
TIMEOUT_SEC = int(os.environ.get("WEMM_TIMEOUT_SEC", "1200"))
MAX_BODY_BYTES = int(os.environ.get("WEMM_MAX_BODY_MB", "256")) * 1024 * 1024
MAX_AUDIO_BYTES = int(os.environ.get("WEMM_MAX_AUDIO_MB", "128")) * 1024 * 1024
MAX_IMAGE_BYTES = int(os.environ.get("WEMM_MAX_IMAGE_MB", "32")) * 1024 * 1024
MAX_VIDEO_BYTES = int(os.environ.get("WEMM_MAX_VIDEO_MB", "192")) * 1024 * 1024
ALLOW_REMOTE_MEDIA = os.environ.get("WEMM_ALLOW_REMOTE_MEDIA", "0") == "1"
API_KEY = os.environ.get("WEMM_API_KEY", "")
VERSION = "0.1.0"
STARTED_AT = time.time()
RUN_LOCK = threading.Lock()

REQUIRED_MODEL_FILES = {
    "language.gguf": 24280168480,
    "mmproj.gguf": 899283072,
    "audio.gguf": 2142112576,
}


class APIError(Exception):
    def __init__(self, status: int, message: str, code: str = "invalid_request_error", param: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.param = param


def readiness() -> dict[str, Any]:
    problems: list[str] = []
    if not RUNTIME.is_file() or not os.access(RUNTIME, os.X_OK):
        problems.append(f"runtime missing or not executable: {RUNTIME}")
    for name, expected in REQUIRED_MODEL_FILES.items():
        p = MODEL_DIR / name
        if not p.is_file():
            problems.append(f"missing model file: {p}")
        elif p.stat().st_size != expected:
            problems.append(f"unexpected size for {name}: {p.stat().st_size} != {expected}")
    busy = RUN_LOCK.locked()
    if busy:
        problems.append("model busy serving another request")
    return {
        "status": "ok" if not problems else "unavailable",
        "ready": not problems,
        "busy": busy,
        "engine": "wemm-native",
        "engine_note": "Tencent official native GGUF CPU runtime; not Strata",
        "model": MODEL_ID,
        "model_dir": str(MODEL_DIR),
        "runtime": str(RUNTIME),
        "adapter_version": VERSION,
        "uptime_seconds": round(time.time() - STARTED_AT, 1),
        "problems": problems,
    }


def _error_payload(err: APIError) -> dict[str, Any]:
    return {"error": {"message": err.message, "type": "invalid_request_error" if err.status < 500 else "server_error",
                      "param": err.param, "code": err.code}}


def _safe_name(s: str, default: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "", s or "")[:10]
    return s or default


EXT_BY_MIME = {
    "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
    "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/ogg": ".ogg", "audio/flac": ".flac", "audio/webm": ".webm",
    "video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov", "video/x-matroska": ".mkv",
    "image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg", "image/webp": ".webp", "image/gif": ".gif",
}
EXT_BY_FORMAT = {
    "wav": ".wav", "wave": ".wav", "mp3": ".mp3", "mpeg": ".mp3", "m4a": ".m4a", "mp4": ".mp4", "ogg": ".ogg",
    "oga": ".ogg", "opus": ".opus", "flac": ".flac", "webm": ".webm", "mov": ".mov", "mkv": ".mkv",
    "png": ".png", "jpg": ".jpg", "jpeg": ".jpg", "webp": ".webp", "gif": ".gif",
}


def _decode_data_url(url: str, kind: str, limit: int) -> tuple[bytes, str]:
    if not isinstance(url, str):
        raise APIError(400, f"{kind}: data URL must be a string", "invalid_media", kind)
    m = re.match(r"^data:([^;,]*)(?:;[^,]*)?;base64,(.*)$", url, re.S)
    if not m:
        raise APIError(400, f"{kind}: only base64 data: URLs are supported (set WEMM_ALLOW_REMOTE_MEDIA=1 for http URLs)",
                       "invalid_media", kind)
    mime, payload = m.group(1).lower(), re.sub(r"\s+", "", m.group(2))
    try:
        raw = base64.b64decode(payload + "=" * (-len(payload) % 4), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise APIError(400, f"{kind}: invalid base64 data ({exc})", "invalid_media", kind) from exc
    if len(raw) > limit:
        raise APIError(413, f"{kind}: decoded media is {len(raw)} bytes, limit is {limit}", "media_too_large", kind)
    if not raw:
        raise APIError(400, f"{kind}: empty media", "invalid_media", kind)
    return raw, mime


def _fetch_media(url: str, kind: str, limit: int) -> tuple[bytes, str]:
    if url.startswith("data:"):
        return _decode_data_url(url, kind, limit)
    if not ALLOW_REMOTE_MEDIA:
        raise APIError(400, f"{kind}: remote URLs are disabled; send a base64 data URL", "invalid_media", kind)
    if not re.match(r"^https?://", url):
        raise APIError(400, f"{kind}: unsupported URL scheme", "invalid_media", kind)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "wemm-responses-adapter/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            mime = (r.headers.get_content_type() or "").lower()
            data = r.read(limit + 1)
    except Exception as exc:
        raise APIError(400, f"{kind}: download failed ({exc})", "invalid_media", kind) from exc
    if len(data) > limit:
        raise APIError(413, f"{kind}: remote media exceeds {limit} bytes", "media_too_large", kind)
    return data, mime


def _write_media(raw: bytes, mime: str, fmt: str | None, limit: int, kind: str) -> tuple[bytes, str]:
    """Return (bytes, extension); caller applies limit for URL/base64 raw input."""
    if len(raw) > limit:
        raise APIError(413, f"{kind}: media is {len(raw)} bytes, limit is {limit}", "media_too_large", kind)
    ext = EXT_BY_FORMAT.get((fmt or "").lower().strip(".")) or EXT_BY_MIME.get((mime or "").lower())
    if not ext:
        guessed = mimetypes.guess_extension((mime or "").split(";")[0]) if mime else None
        ext = guessed if guessed in set(EXT_BY_FORMAT.values()) else None
    if not ext:
        ext = {"audio": ".wav", "image": ".png", "video": ".mp4"}.get(kind, ".bin")
    return raw, ext


def _extract_audio(part: dict[str, Any], idx: int) -> tuple[bytes, str]:
    obj = part.get("input_audio") or part.get("audio") or part.get("audio_url") or {}
    limit = MAX_AUDIO_BYTES
    if isinstance(obj, str):
        raw, mime = _fetch_media(obj, "audio", limit)
        return _write_media(raw, mime, None, limit, "audio")
    if not isinstance(obj, dict):
        raise APIError(400, "audio content object is malformed", "invalid_media", "input")
    fmt = obj.get("format")
    if "data" in obj or "audio" in obj and isinstance(obj.get("audio"), str):
        data = obj.get("data", obj.get("audio"))
        try:
            raw = base64.b64decode(re.sub(r"\s+", "", data), validate=True)
        except Exception as exc:
            raise APIError(400, f"audio base64 decode failed: {exc}", "invalid_media", "input") from exc
        return _write_media(raw, "", fmt, limit, "audio")
    url = obj.get("url") or obj.get("file_url") or part.get("url")
    if url:
        raw, mime = _fetch_media(url, "audio", limit)
        return _write_media(raw, mime, fmt, limit, "audio")
    raise APIError(400, "audio content must include input_audio.data (base64) or a data URL", "invalid_media", "input")


def _extract_image(part: dict[str, Any]) -> tuple[bytes, str]:
    limit = MAX_IMAGE_BYTES
    obj = part.get("image_url", part.get("input_image", part.get("url", part.get("image"))))
    if isinstance(obj, str):
        raw, mime = _fetch_media(obj, "image", limit)
        return _write_media(raw, mime, None, limit, "image")
    if isinstance(obj, dict):
        if "url" in obj:
            raw, mime = _fetch_media(obj["url"], "image", limit)
            return _write_media(raw, mime, None, limit, "image")
        if "data" in obj:
            try:
                raw = base64.b64decode(re.sub(r"\s+", "", obj["data"]), validate=True)
            except Exception as exc:
                raise APIError(400, f"image base64 decode failed: {exc}", "invalid_media", "input") from exc
            return _write_media(raw, "", obj.get("format"), limit, "image")
    raise APIError(400, "image content must include image_url (data URL or URL)", "invalid_media", "input")


def _extract_video(part: dict[str, Any]) -> tuple[bytes, str, bool]:
    limit = MAX_VIDEO_BYTES
    obj = part.get("video_url", part.get("input_video", part.get("video", part.get("url"))))
    use_audio = bool(part.get("use_audio", True))
    if isinstance(obj, str):
        raw, mime = _fetch_media(obj, "video", limit)
        data, ext = _write_media(raw, mime, None, limit, "video")
        return data, ext, use_audio
    if isinstance(obj, dict):
        if "use_audio" in obj:
            use_audio = bool(obj["use_audio"])
        if "url" in obj:
            raw, mime = _fetch_media(obj["url"], "video", limit)
            data, ext = _write_media(raw, mime, obj.get("format"), limit, "video")
            return data, ext, use_audio
        if "data" in obj or isinstance(obj.get("video"), str):
            try:
                raw = base64.b64decode(re.sub(r"\s+", "", obj.get("data", obj.get("video"))), validate=True)
            except Exception as exc:
                raise APIError(400, f"video base64 decode failed: {exc}", "invalid_media", "input") from exc
            data, ext = _write_media(raw, "", obj.get("format"), limit, "video")
            return data, ext, use_audio
    raise APIError(400, "video content must include video_url (data URL or URL)", "invalid_media", "input")


def parse_request(body: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise APIError(400, "request body must be a JSON object")
    allowed = MODEL_ALIASES | {"wemm"}
    requested_model = body.get("model")
    if requested_model is not None and str(requested_model) not in allowed:
        raise APIError(404, f"model '{requested_model}' not found; available: {MODEL_ID}", "model_not_found", "model")
    if "tools" in body and body.get("tools"):
        raise APIError(400, "tools/function calling is not supported by this local adapter", "unsupported_parameter", "tools")
    if body.get("previous_response_id"):
        raise APIError(400, "previous_response_id is statelessly unsupported; include full input", "unsupported_parameter", "previous_response_id")
    raw_input = body.get("input")
    if raw_input is None:
        raise APIError(400, "input is required", "missing_required_parameter", "input")
    instructions = body.get("instructions")
    system_parts: list[str] = [str(instructions)] if instructions else []
    if isinstance(raw_input, str):
        messages = [{"role": "user", "content": raw_input}]
    elif isinstance(raw_input, list):
        messages = []
        for item in raw_input:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
            elif isinstance(item, dict):
                if "role" in item:
                    messages.append(item)
                elif item.get("type") in ("input_text", "text"):
                    messages.append({"role": "user", "content": [item]})
                elif item.get("type") in ("input_audio", "audio", "input_image", "input_video"):
                    messages.append({"role": "user", "content": [item]})
                else:
                    raise APIError(400, f"unsupported input item type: {item.get('type')}", "invalid_input", "input")
            else:
                raise APIError(400, "input items must be objects or strings", "invalid_input", "input")
    else:
        raise APIError(400, "input must be a string or an array", "invalid_input", "input")
    if not messages:
        raise APIError(400, "input contains no messages", "invalid_input", "input")

    turns: list[dict[str, Any]] = []
    media = {"audio": [], "image": [], "video": []}
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, str):
            parts: list[Any] = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            parts = content
        elif content is None:
            parts = []
        else:
            raise APIError(400, f"message content for role {role} must be string or array", "invalid_input", "input")
        texts: list[str] = []
        for part in parts:
            if isinstance(part, str):
                texts.append(part)
                continue
            if not isinstance(part, dict):
                raise APIError(400, "content parts must be strings or objects", "invalid_input", "input")
            ptype = part.get("type")
            if ptype in ("input_text", "output_text", "text", "summary_text") or ("text" in part and not ptype):
                texts.append(str(part.get("text", "")))
            elif ptype in ("refusal",):
                texts.append(str(part.get("refusal", "")))
            elif ptype in ("input_audio", "audio", "audio_url"):
                media["audio"].append(_extract_audio(part, len(media["audio"])))
            elif ptype in ("input_image", "image_url"):
                media["image"].append(_extract_image(part))
            elif ptype in ("input_video", "video_url", "video"):
                media["video"].append(_extract_video(part))
            elif ptype in ("input_file", "file"):
                raise APIError(400, "file content parts are not supported; send audio as input_audio with base64 data", "unsupported_content", "input")
            else:
                raise APIError(400, f"unsupported content part type: {ptype}", "unsupported_content", "input")
        text = "\n".join(t for t in texts if t != "")
        if role in ("system", "developer"):
            if texts:
                system_parts.append(text)
        else:
            turns.append({"role": role, "text": text, "had_media": any(isinstance(p, dict) and p.get("type") in (
                "input_audio", "audio", "audio_url", "input_image", "image_url", "input_video", "video_url", "video"
            ) for p in parts)})

    if len(media["image"]) > 4:
        raise APIError(400, "at most 4 images per request", "too_many_media", "input")
    if len(media["audio"]) > 2:
        raise APIError(400, "at most 2 standalone audio items per request", "too_many_media", "input")
    if len(media["video"]) > 1:
        raise APIError(400, "at most 1 video per request", "too_many_media", "input")
    if media["audio"] and media["video"]:
        raise APIError(400, "the native CLI cannot mix standalone --audio with --video in one request; send one or the other", "unsupported_combination", "input")

    user_turns = [t for t in turns if t["role"] == "user"]
    if not user_turns:
        raise APIError(400, "at least one user message is required", "invalid_input", "input")
    last_user_index = max(i for i, t in enumerate(turns) if t["role"] == "user")
    last_user = turns[last_user_index]
    prompt = last_user["text"].strip()
    earlier = turns[:last_user_index]
    if earlier:
        history_lines = []
        for t in earlier:
            label = "User" if t["role"] == "user" else "Assistant"
            history_lines.append(f"{label}: {t['text']}")
        prompt = ("Conversation so far:\n" + "\n".join(history_lines) + "\n\nCurrent user message:\n" + (prompt or "")).strip()
    if not prompt and not any(media.values()):
        raise APIError(400, "user message contains no text or supported media", "invalid_input", "input")
    if len(prompt) > 500_000:
        raise APIError(413, "text input is too large for this local adapter", "input_too_large", "input")
    if not prompt:
        prompt = "请描述这段输入的内容。"
    system = "\n\n".join(p for p in system_parts if p) or "You are a helpful assistant."

    try:
        requested_max = body.get("max_output_tokens")
        max_out = DEFAULT_MAX_OUTPUT if requested_max is None else int(requested_max)
    except (TypeError, ValueError) as exc:
        raise APIError(400, "max_output_tokens must be an integer", "invalid_value", "max_output_tokens") from exc
    if max_out < 1:
        raise APIError(400, "max_output_tokens must be positive", "invalid_value", "max_output_tokens")
    max_out = min(max_out, HARD_MAX_OUTPUT)
    return {
        "model": MODEL_ID,
        "prompt": prompt,
        "system": system,
        "media": media,
        "max_output_tokens": max_out,
        "stream": bool(body.get("stream", False)),
        "instructions": str(instructions) if instructions else None,
        "requested_model": str(requested_model) if requested_model is not None else MODEL_ID,
    }


def _save_media(run_dir: Path, parsed: dict[str, Any]) -> tuple[list[Path], list[Path], tuple[Path, bool] | None]:
    media_dir = run_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    images: list[Path] = []
    audios: list[Path] = []
    for idx, (raw, ext) in enumerate(parsed["media"]["image"]):
        p = media_dir / f"image-{idx}{ext}"
        p.write_bytes(raw)
        images.append(p)
    for idx, (raw, ext) in enumerate(parsed["media"]["audio"]):
        p = media_dir / f"audio-{idx}{ext}"
        p.write_bytes(raw)
        audios.append(p)
    video: tuple[Path, bool] | None = None
    if parsed["media"]["video"]:
        raw, ext, use_audio = parsed["media"]["video"][0]
        p = media_dir / f"video{ext}"
        p.write_bytes(raw)
        video = (p, use_audio)
    return images, audios, video


def _run_native(parsed: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    images, audios, video = _save_media(run_dir, parsed)
    result_path = run_dir / "result.json"
    cmd = [
        str(RUNTIME), "--model", str(MODEL_DIR / "language.gguf"), "--mmproj", str(MODEL_DIR / "mmproj.gguf"),
        "--audio-proj", str(MODEL_DIR / "audio.gguf"), "--audio-compute", "bf16",
        "--prompt", parsed["prompt"], "--system", parsed["system"], "--output", str(result_path),
        "--gpu-layers", "0", "--threads", str(THREADS), "--context", str(CONTEXT), "--batch", str(BATCH),
        "--fps", str(FPS), "--max-frames", str(MAX_FRAMES), "--total-pixels", str(TOTAL_PIXELS),
        "--max-new-tokens", str(parsed["max_output_tokens"]),
    ]
    for p in images:
        cmd += ["--image", str(p)]
    if video:
        cmd += ["--video-audio" if video[1] else "--video", str(video[0])]
    for p in audios:
        cmd += ["--audio", str(p)]
    (run_dir / "command.json").write_text(json.dumps({"argv": cmd, "cwd": str(run_dir)}, ensure_ascii=False, indent=2), encoding="utf-8")
    started = time.time()
    proc = subprocess.Popen(cmd, cwd=str(run_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace", start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        raise APIError(504, f"wemm-native exceeded {TIMEOUT_SEC}s", "engine_timeout")
    elapsed = time.time() - started
    (run_dir / "runner.stdout.txt").write_text(stdout or "", encoding="utf-8")
    (run_dir / "runner.stderr.txt").write_text(stderr or "", encoding="utf-8")
    payload: dict[str, Any] | None = None
    for line in reversed((stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                payload = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if payload is None and result_path.is_file():
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception:
            payload = None
    if payload is None:
        raise APIError(500, f"wemm-native produced no JSON result (exit {proc.returncode}): {(stderr or '')[-1200:]}", "engine_error")
    if "error" in payload or proc.returncode != 0:
        raise APIError(500, f"wemm-native failed (exit {proc.returncode}): {payload.get('error') or (stderr or '')[-1200:]}", "engine_error")
    payload["_gateway_elapsed_seconds"] = elapsed
    return payload


def _diagnostics(run_id: str, parsed: dict[str, Any], engine: dict[str, Any]) -> dict[str, Any]:
    generated = engine.get("generated")
    if generated is None:
        generated = engine.get("token_ids", [])
    return {
        "run_id": run_id,
        "engine": "wemm-native",
        "engine_note": "Tencent official native GGUF CPU runtime (llama.cpp/mtmd); not Strata",
        "runtime": engine.get("runtime", "wemm-native"),
        "input_tokens": int(engine.get("input_tokens", 0) or 0),
        "output_tokens": len(generated) if isinstance(generated, list) else 0,
        "finish_reason": engine.get("finish_reason", "length"),
        "prefill_seconds": engine.get("prefill_seconds"),
        # The native runner's "seconds" is the complete prefill+generation
        # duration reported by that process, not a pure decode-only timer.
        "engine_seconds": engine.get("seconds"),
        "gateway_elapsed_seconds": engine.get("_gateway_elapsed_seconds"),
        "native_audio": bool(engine.get("native_audio", False)),
        "has_audio": bool(engine.get("has_audio", bool(parsed["media"]["audio"]))),
        "native_config": engine.get("native_config"),
    }


def build_response(response_id: str, parsed: dict[str, Any], engine: dict[str, Any], run_id: str, created_at: int,
                   status: str | None = None, include_output: bool = True) -> dict[str, Any]:
    text = str(engine.get("text", ""))
    msg_id = "msg_" + uuid.uuid4().hex[:24]
    diag = _diagnostics(run_id, parsed, engine)
    usage = {"input_tokens": diag["input_tokens"], "output_tokens": diag["output_tokens"],
             "total_tokens": diag["input_tokens"] + diag["output_tokens"],
             "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}
    if status is None:
        status = "incomplete" if diag["finish_reason"] == "length" else "completed"
    incomplete = {"reason": "max_output_tokens"} if diag["finish_reason"] == "length" else None
    output = [] if status != "completed" or not include_output else [{
        "id": msg_id, "type": "message", "status": status, "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }]
    if status == "incomplete":
        output = [{
            "id": msg_id, "type": "message", "status": "incomplete", "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }]
    resp: dict[str, Any] = {
        "id": response_id, "object": "response", "created_at": created_at, "status": status,
        "background": False, "error": None, "incomplete_details": incomplete,
        "instructions": parsed.get("instructions"), "max_output_tokens": parsed["max_output_tokens"],
        "model": MODEL_ID, "output": output, "parallel_tool_calls": True, "previous_response_id": None,
        "prompt_cache_key": None, "reasoning": {"effort": None, "summary": None}, "safety_identifier": None,
        "service_tier": "default", "store": False, "temperature": 1.0, "text": {"format": {"type": "text"}},
        "tool_choice": "auto", "tools": [], "top_logprobs": 0, "top_p": 1.0, "truncation": "disabled",
        "usage": usage, "user": None, "metadata": {"engine": "wemm-native", "adapter": f"wemm-responses-adapter/{VERSION}",
                                                   "run_id": run_id, "not_strata": "true"},
        "output_text": text if status == "completed" else "", "wemm": diag,
    }
    return resp


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


def _stream_events(final: dict[str, Any], created_response: dict[str, Any], msg_id: str) -> list[bytes]:
    text = final.get("output_text", "")
    item = final["output"][0]
    seq = 0

    def ev(name: str, obj: dict[str, Any]) -> bytes:
        nonlocal seq
        obj = {"type": name, "sequence_number": seq, **obj}
        seq += 1
        return _sse(name, obj)

    events: list[bytes] = []
    events.append(ev("response.created", {"response": {**final, "status": "in_progress", "output": [], "output_text": "", "usage": None}}))
    events.append(ev("response.in_progress", {"response": {**final, "status": "in_progress", "output": [], "output_text": "", "usage": None}}))
    events.append(ev("response.output_item.added", {"output_index": 0, "item": {"id": msg_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}}))
    events.append(ev("response.content_part.added", {"item_id": msg_id, "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}))
    events.append(ev("response.output_text.delta", {"item_id": msg_id, "output_index": 0, "content_index": 0, "delta": text, "logprobs": []}))
    events.append(ev("response.output_text.done", {"item_id": msg_id, "output_index": 0, "content_index": 0, "text": text, "logprobs": []}))
    events.append(ev("response.content_part.done", {"item_id": msg_id, "output_index": 0, "content_index": 0, "part": item["content"][0]}))
    events.append(ev("response.output_item.done", {"output_index": 0, "item": item}))
    terminal = "response.incomplete" if final.get("status") == "incomplete" else "response.completed"
    events.append(ev(terminal, {"response": final}))
    return events


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "wemm-responses-adapter/" + VERSION

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        sys.stderr.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {fmt % args}\n")
        sys.stderr.flush()

    def _cors(self) -> None:
        return  # no permissive cross-origin requests from browsers by default

    def _json(self, status: int, payload: dict[str, Any], extra: dict[str, str] | None = None) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._cors()
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _check_auth(self) -> bool:
        if not API_KEY:
            return True
        hdr = self.headers.get("Authorization", "")
        if hdr == f"Bearer {API_KEY}":
            return True
        self._json(401, {"error": {"message": "invalid API key", "type": "invalid_request_error", "param": None, "code": "invalid_api_key"}})
        return False

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/health", "/api/health"):
            info = readiness()
            self._json(200 if info["ready"] else 503, info)
            return
        if path == "/v1/models":
            if not readiness()["ready"]:
                self._json(503, _error_payload(APIError(503, "model/runtime not ready; see /health", "service_unavailable")))
                return
            self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "created": int(STARTED_AT),
                                                       "owned_by": "tencent", "root": MODEL_ID, "parent": None}]})
            return
        if path.startswith("/v1/models/"):
            mid = urllib.parse.unquote(path[len("/v1/models/"):])
            if mid in MODEL_ALIASES:
                self._json(200, {"id": MODEL_ID, "object": "model", "created": int(STARTED_AT), "owned_by": "tencent", "root": MODEL_ID, "parent": None})
            else:
                self._json(404, _error_payload(APIError(404, f"model '{mid}' not found", "model_not_found")))
            return
        if path == "/":
            self._json(200, {"service": "wemm-responses-adapter", "version": VERSION, "engine": "wemm-native", "strata": False,
                             "endpoints": ["GET /health", "GET /v1/models", "POST /v1/responses"], "model": MODEL_ID})
            return
        self._json(404, _error_payload(APIError(404, f"unknown route: {path}", "not_found")))

    def do_POST(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        if path not in ("/v1/responses", "/responses"):
            self._json(404, _error_payload(APIError(404, f"unknown route: {path}", "not_found")))
            return
        if not self._check_auth():
            return
        ready = readiness()
        if not ready["ready"]:
            msg = "model busy serving another request" if ready["busy"] else "; ".join(ready["problems"])
            self._json(503, _error_payload(APIError(503, f"service unavailable: {msg}", "service_unavailable")))
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length <= 0:
            self._json(400, _error_payload(APIError(400, "Content-Length required and body must be non-empty")))
            return
        if length > MAX_BODY_BYTES:
            self._json(413, _error_payload(APIError(413, f"request body exceeds {MAX_BODY_BYTES} bytes", "request_too_large")))
            return
        try:
            raw_body = self.rfile.read(length)
            body = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._json(400, _error_payload(APIError(400, f"invalid JSON body: {exc}", "invalid_json")))
            return
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
        run_dir = RUNS_DIR / run_id
        response_id = "resp_" + uuid.uuid4().hex
        created_at = int(time.time())
        parsed: dict[str, Any] | None = None
        try:
            parsed = parse_request(body)
            if not RUN_LOCK.acquire(blocking=False):
                self._json(409, _error_payload(APIError(409, "model is busy with another request; retry shortly", "model_busy")))
                return
            try:
                # readiness was checked above; recheck under lock for the one-shot runner.
                ready2 = readiness()
                # RUN_LOCK is held so 'busy' is expected; check only files/runtime.
                if not RUNTIME.is_file() or any(not (MODEL_DIR / n).is_file() for n in REQUIRED_MODEL_FILES):
                    raise APIError(503, "runtime or model files disappeared", "service_unavailable")
                RUNS_DIR.mkdir(parents=True, exist_ok=True)
                run_dir.mkdir(parents=True, exist_ok=False)
                (run_dir / "request.meta.json").write_text(json.dumps({
                    "run_id": run_id, "received_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model": parsed["model"],
                    "prompt": parsed["prompt"], "instructions": parsed["instructions"],
                    "max_output_tokens": parsed["max_output_tokens"], "media_counts": {
                        "images": len(parsed["media"]["image"]), "audios": len(parsed["media"]["audio"]),
                        "videos": len(parsed["media"]["video"])},
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                self.log_message("run %s model=%s stream=%s max_out=%s media=i%d/a%d/v%d", run_id, parsed["model"],
                                 parsed["stream"], parsed["max_output_tokens"], len(parsed["media"]["image"]),
                                 len(parsed["media"]["audio"]), len(parsed["media"]["video"]))
                try:
                    engine = _run_native(parsed, run_dir)
                except APIError as exc:
                    if parsed["stream"]:
                        self._stream_failure(response_id, parsed, run_id, created_at, exc)
                    else:
                        self._json(exc.status, _error_payload(exc), {"X-WEMM-Run-ID": run_id})
                    return
                final = build_response(response_id, parsed, engine, run_id, created_at)
                msg_id = final["output"][0]["id"]
                (run_dir / "response.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
                (run_dir / "diagnostics.json").write_text(json.dumps(final["wemm"], ensure_ascii=False, indent=2), encoding="utf-8")
                self.log_message("done %s run=%s tokens=%d+%d engine_s=%.2f audio=%s", response_id, run_id,
                                 final["wemm"]["input_tokens"], final["wemm"]["output_tokens"],
                                 final["wemm"]["gateway_elapsed_seconds"] or 0, final["wemm"]["native_audio"])
                if parsed["stream"]:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("X-WEMM-Run-ID", run_id)
                    self.send_header("X-WEMM-Engine", "wemm-native")
                    self._cors()
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for chunk in _stream_events(final, final, msg_id):
                        self.wfile.write(chunk)
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    self._json(200, final, {"X-WEMM-Run-ID": run_id, "X-WEMM-Engine": "wemm-native"})
            finally:
                RUN_LOCK.release()
        except APIError as exc:
            if parsed and parsed.get("stream") and not getattr(self, "close_connection", False):
                self._stream_failure(response_id, parsed, run_id, created_at, exc)
            else:
                self._json(exc.status, _error_payload(exc), {"X-WEMM-Run-ID": run_id})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:  # pragma: no cover - defensive boundary
            sys.stderr.write(traceback.format_exc())
            sys.stderr.flush()
            try:
                self._json(500, _error_payload(APIError(500, f"internal adapter error: {exc}", "internal_error")), {"X-WEMM-Run-ID": run_id})
            except Exception:
                pass

    def _stream_failure(self, response_id: str, parsed: dict[str, Any], run_id: str, created_at: int, exc: APIError) -> None:
        err_obj = {"code": exc.code, "message": exc.message, "type": "server_error" if exc.status >= 500 else "invalid_request_error"}
        resp = {"id": response_id, "object": "response", "created_at": created_at, "status": "failed", "error": err_obj,
                "incomplete_details": None, "model": MODEL_ID, "output": [], "usage": None, "output_text": "",
                "metadata": {"run_id": run_id, "engine": "wemm-native", "not_strata": "true"}}
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self._cors()
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(_sse("response.failed", {"type": "response.failed", "sequence_number": 0, "response": resp}))
            self.wfile.flush()
            self.close_connection = True
        except Exception:
            self.close_connection = True


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    info = readiness()
    if not info["ready"]:
        # Busy can never be true on a fresh start. Missing files are fatal so systemd reports it clearly.
        sys.stderr.write("wemm-responses-adapter not ready: " + "; ".join(info["problems"]) + "\n")
        raise SystemExit(2)
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    httpd.daemon_threads = True
    sys.stderr.write(f"wemm-responses-adapter {VERSION} listening on http://{HOST}:{PORT} engine=wemm-native model={MODEL_ID} threads={THREADS} context={CONTEXT}\n")
    sys.stderr.flush()
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
