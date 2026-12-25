# WeMM-Strata V100 bridge

Experimental, source-only adapter for Tencent WeMM-Video-35B-A3B. It adds video temporal-pair layout, multimodal embedding handling and a local Responses-compatible gateway to a pinned Strata engine revision. It is intended for single-user Linux workstations (including Tesla V100 / SM70). This is not an official Tencent or Strata product.

## Reproduce

1. Clone this repository with its pinned upstream submodules: `git clone --recurse-submodules <repository-url>`.
2. Read each upstream project’s license and build instructions. Build the official WeMM native CPU runtime into `install-cpu/bin` and, optionally, the native CUDA audio executable into `install-native-cuda70/bin` according to the upstream instructions. You need CUDA 12.x, an NVCC-compatible C++ compiler, CMake, Git, GNU patch, FFmpeg and Python 3.10+.
3. Build the modified engine and vision reader (`CUDA_ARCH=70 BUILD_VISION_CUDA=1 bash scripts/build_strata_wemm.sh`). If a build path exists, choose a fresh directory via the script’s environment options. The patch applies to the exact Strata gitlink, not arbitrary versions. Build output must be in `bin/` or set explicit executable paths.
4. Obtain the official model weights independently from Tencent's published WeMM-Video repository (follow its license); place `language.gguf`, `mmproj.gguf`, `audio.gguf`, and `tokenizer.json` under `models/native/`. **No weights are distributed here.** `bash scripts/requantize_for_strata.sh` prepares language/projector weights in `models/strata/`; follow its pinned llama.cpp build recipe and ensure enough free space. A different quantization build may produce a different checksum, requiring verification.
5. Install `pip install -r requirements-gateway.txt` in an isolated environment. Run `source deploy/single-v100.env.example; python strata_gateway.py`. This profile assumes the CUDA runtime sees only the intended GPU, or the intended logical GPU index is explicitly configured. You may set `STRATA_WEWM_API_KEY` locally; do not commit it. Set `WEMM_MODEL_DIR` consistently for the native media files.
6. Check `curl http://127.0.0.1:18136/health` and `curl http://127.0.0.1:18136/v1/models`, then send a text request to `/v1/responses` using the model identifier `wemm-video-35b-a3b`. If a key is enabled, use your own bearer header. Test layout locally with `python tests/test_video_layout.py`.

## Historical benchmark (one local test, not independent validation)

One Tesla V100 16 GiB, Q4_K_M language quantization, FP16 KV, 108/256 expert slots/layer (7.67 GiB), context 8192. Language process 12,061 MiB, leaving 4,084 MiB for sequential CUDA audio (~2.04 GiB weights) and vision (~1.23 GiB). The audio-video request took 47.359 s vs 161.453 s CPU towers under co-tenant load; vision 6.67 s vs 32.43 s, language decode ~9.2 vs 12.4 tok/s. Different input sizes, decoding choices, and CPU/GPU load can change these numbers. These are historical experiment observations, not guarantees; the sanitized public build has not been rerun end-to-end on a GPU. Original experiment logs intentionally remain private.

## Security and limitations

The gateway binds loopback by default and is not hardened for untrusted/public requests. Remote media fetching is disabled by default; keep it disabled. No permissive CORS is enabled. Keep it local, set an API key for shared hosts, and do not expose the port to the internet. Media and request artifacts are saved under the runtime run directory: delete your own sensitive artifacts according to your retention policy; never commit them. Model support and Responses protocol compatibility are experimental; native client support for audio/video is not guaranteed. This repository does not provide a production authentication layer, arbitrary remote-media safety, a Windows GPU build, or official tool-call integration claims.

## License

The original bridge contribution is Apache-2.0; Strata-derived patch portions retain the original MIT terms, and Tencent WeMM and its dependencies retain their upstream licenses. See NOTICE and licenses/. The upstream submodules remain separate; model weights, research media and private raw logs are excluded. Report reproducible issues with synthetic samples and redacted logs only.

## Experimental Codex/Magpie Responses tool bridge (optional)

See [tool bridge instructions and measured limitations](docs/TOOL_BRIDGE.md). This opt-in mode converts function/custom/client tool-search items to the official WeMM tool format, validates the model's generated arguments against declared schemas, and returns Responses SSE items without executing tools itself. It does not turn WeMM into a fully equivalent Codex backend. The original no-tool audio/video adapter remains the default when the opt-in flag is not set.
