# Experimental Responses tool bridge

This is an opt-in source update, not a production-equivalent Codex clone. The adapter uses the official WeMM tool-format template (downloaded from a pinned upstream revision rather than bundled), validates declared schemas and serialization boundaries, and leaves tool execution, prompts for approval, and sandbox enforcement with the client. Never expose the gateway to the public Internet.

## Setup

- Build the existing bridge and obtain weights as described in the root README. Do not launch two copies of this 35B model on one 16 GiB GPU.
- In your isolated Python environment install `pip install -r requirements-gateway.txt -r requirements-tools.txt` and run `python scripts/fetch_official_template.py`. This fetches only the pinned upstream public template and verifies the expected SHA256; upstream terms still apply.
- Run `python -m unittest discover -s tests -p 'test_tool*.py'` (11 protocol and mocked-engine tests). These tests do not execute actual tools or use a GPU.
- On a separate experimental deployment with adequate free VRAM, set `STRATA_EXPERIMENTAL_TOOL_BRIDGE=1`, `STRATA_WEWM_CONTEXT=32768`, and `STRATA_WEWM_HOST=127.0.0.1` (the existing single-V100 example may be used as a starting point). Keep the default primary model in your client unchanged. For Magpie custom providers, add the local Responses URL and advertise the context size that was actually verified, then select the bridge only for your intended test. Do not publish the endpoint. For a failed test, restart the prior media-only gateway with its original configuration.

## What the bridge does

- Translates ordinary functions, namespaced functions, custom/freeform calls and client tool-search declarations/results into the template's tool format. It emits Responses function-call and custom-call SSE events, validates function JSON schema, rejects unknown/duplicate/malformed arguments, external schema references, incomplete calls, and unexpected protocol boundaries.
- Preserves leading system/developer content, and uses a narrow explicit ChatML extension for later system content, rather than silently discarding or downgrading it. No provider-server web searches are executed. If a web-search tool is requested, its definition is retained with an explicit unavailable note rather than pretending it works.
- Supports one inline image per tool request, expanding the official image placeholder via the existing Strata image encoder. Multiple images, unsupported opaque encrypted reasoning, audio/video mixed with tool declarations, and other unknown history types fail explicitly; use the existing media-only endpoint requests for native audio/video analysis. Custom grammar validation and the semantics of the emitted action are still the client's responsibility. Invalid or unknown operations are not executed by this gateway.
- This is a stateless full-history adapter; it does not provide arbitrary `previous_response_id` continuation. SSE framing is supported but generation is currently buffered before emission, so it is not equivalent to token-live streaming. Raw private user prompts and tool histories should never be published; this prototype avoids storing the full tool prompt in its request metadata, but the existing gateway stores run artifacts including media in its private run directory.

## Verified tests (single Tesla V100 16 GiB, 32,768 context)

The same Strata Q4_K_M language fork, 108/256 in-VRAM expert slots, FP16 KV and sequential CUDA audio/vision towers were used. Resident GPU memory after initialization was approximately 12,687 MiB (3,458 MiB free); this is a measured profile, not a universal memory requirement.

| Test | Actual outcome |
| --- | --- |
| Direct Responses function call | 18.22 s, 326 input / 40 output tokens, schema-valid synthetic function; no external tool executed by the adapter |
| Synthetic tool result followed by real model inference | 9.94 s, 391 input / 18 output tokens, model reported the supplied synthetic result correctly |
| Native 4-second synthetic video with a pure tone | 32.15 s, 702 input / 40 output tokens; recognized both test pattern and tone; 320 video pads and 300 audio tokens |
| Actual local Codex -> Magpie -> bridge, first tool-search turn | 12,375 input / 49 output tokens; engine prefill 178.641 s and decode 10.621 s, completed function call, HTTP 200 |
| Same actual Codex session, tool-result continuation | 14,479 input / 187 output tokens; engine reused 4,096 prompt tokens, prefill 76.307 s and decode 59.154 s; completed final message, HTTP 200 and client exit 0 |

The actual Codex tool-search query returned tools, but the search results were not well matched to the intended harmless local echo discovery. No discovered tool was executed. This demonstrates a real client-to-model/tool-result protocol loop, not that arbitrary coding tasks, shell execution, all custom tools, dynamically discovered functions or web search have been validated. A separate mock client test returned a sandbox-rejected tool result; the bridge did not bypass permissions or claim execution. Tool choice accuracy, large-context speed and multi-modal tool calls beyond one image are still limitations. The native Codex model catalog currently exposes text/image, not audio/video uploads; use an explicit local media-analysis tool for other modalities.

The benchmark results are a reproducible description of one controlled setup, not a guarantee, general model ranking, or official Tencent/OpenAI endorsement. No private underlying logs or media are included.
