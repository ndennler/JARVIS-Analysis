"""
Local vLLM server provider — see llm_labels/llm_serving/serve_qwen.py and
llm_serving/README.md for the server side of this (a local Qwen3.5-35B-A3B
instance, OpenAI-compatible endpoint).

Implements the same submit_batch(model_id, prompts, on_chunk) interface as
anthropic_provider.py/openai_provider.py, but differently under the hood:
vLLM's server has no async "batch job" API like Anthropic's Message Batches
or OpenAI's Batch API — it's plain synchronous HTTP, and its server-side
continuous batching (--max-num-seqs, see serve_qwen.py) only ever helps if
multiple requests are actually in flight at once. So "batch" here means
firing many concurrent requests from a thread pool (network I/O bound, so
threads are enough — no need for asyncio) and letting the server's own
scheduler interleave them, not submitting a job and polling.

Requires the server already running (`python3 llm_serving/serve_qwen.py`).
Defaults to http://localhost:8000/v1 — override with VLLM_BASE_URL if it's
running elsewhere. model_id is passed straight through to the
/chat/completions request; it should match whatever --model the server was
launched with (vLLM's OpenAI-compatible server accepts any non-empty model
string when only one model is loaded, but pass the real one for clarity in
logs).
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable
import openai
from labeling_utils import RESPONSE_SCHEMA, parse_llm_response

_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
_client = None

# Requests to have in flight at once. Should roughly match (or sit a little
# under) the server's --max-num-seqs — going higher doesn't help once the
# server's own scheduler is already saturated, it just queues on the client
# side instead.
_MAX_CONCURRENCY = int(os.environ.get("VLLM_MAX_CONCURRENCY", "64"))

# How many completed results to buffer before calling on_chunk — smaller
# than anthropic/openai_provider.py's per-sub-batch granularity (which only
# fires once per async job of up to thousands of prompts) since vLLM
# requests complete continuously rather than all at once; this keeps
# incremental-write resilience meaningful for a long synchronous run.
_ON_CHUNK_EVERY = 20

# Strict guided decoding constrains every token of the response to match
# this exact schema — great for 02_calculate_AI_fluency.py's fixed
# {present, message_numbers} shape, but it means the model is *structurally
# incapable* of producing any other JSON shape while this is active (not
# just unreliable at it — literally cannot). Callers with a different
# response shape (06_discover_features.py, 07_process_discovered_features.py)
# must set VLLM_RESPONSE_SCHEMA=none before importing this module, which
# switches to free-form JSON (no response_format sent at all) — the same
# approach parley_provider.py already uses successfully: relying on the
# prompt's own "respond only with JSON shaped like ..." instructions plus
# parse_llm_response's parsing, rather than a server-enforced grammar.
# Defaults to the strict schema so 02_calculate_AI_fluency.py needs no
# changes and no env var.
if os.environ.get("VLLM_RESPONSE_SCHEMA", "behavior_labels") in ("none", "0", ""):
    _RESPONSE_FORMAT = None
else:
    _RESPONSE_FORMAT = {
        "type": "json_schema",
        "json_schema": {"name": "behavior_labels", "strict": True, "schema": RESPONSE_SCHEMA},
    }

# Requires the server to be launched with --reasoning-parser (see
# serve_qwen.py's DEFAULT_REASONING_PARSER) so vLLM splits the <think>...
# </think> block into its own reasoning_content field before applying
# _RESPONSE_FORMAT's guided decoding to the rest — without that server-side
# parser, this flag has no effect (guided decoding constrains every token
# including a would-be <think> preamble). Set VLLM_ENABLE_THINKING=0 to
# turn it back off without a code change.
_ENABLE_THINKING = os.environ.get("VLLM_ENABLE_THINKING", "1") != "0"
_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": _ENABLE_THINKING}}


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        # vLLM doesn't check the API key by default; the SDK still requires
        # a non-empty string.
        _client = openai.OpenAI(base_url=_BASE_URL, api_key=os.environ.get("VLLM_API_KEY", "not-needed"))
    return _client


def call_llm(model_id: str, prompt: str) -> dict:
    """Single synchronous call. Fine for quick manual testing or low-volume
    use, but real aggregate throughput comes from submit_batch below, not
    repeated calls to this — see the module docstring for why."""
    client = _get_client()
    kwargs = {"response_format": _RESPONSE_FORMAT} if _RESPONSE_FORMAT is not None else {}
    response = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        extra_body=_EXTRA_BODY,
        **kwargs,
    )
    return parse_llm_response(response.choices[0].message.content)


def _call_one(client: openai.OpenAI, model_id: str, custom_id: str, prompt: str) -> tuple[str, dict | None]:
    try:
        kwargs = {"response_format": _RESPONSE_FORMAT} if _RESPONSE_FORMAT is not None else {}
        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            extra_body=_EXTRA_BODY,
            **kwargs,
        )
        return custom_id, parse_llm_response(response.choices[0].message.content)
    except Exception as e:
        print(f"  Warning: request {custom_id} failed ({e!r}) — skipping", flush=True)
        return custom_id, None


def submit_batch(
    model_id: str,
    prompts: dict[str, str],
    on_chunk: Callable[[dict[str, dict]], None] | None = None,
) -> dict[str, dict]:
    """Fires up to _MAX_CONCURRENCY requests at the local vLLM server at
    once via a thread pool, letting the server's own continuous batching do
    the actual scheduling. Calls on_chunk every _ON_CHUNK_EVERY completed
    results (and once more at the end for any remainder) rather than only
    once at the end, so a long run can be interrupted without losing
    already-completed work — same incremental-persistence convention as
    04_calculate_JARVIS_score.py/02_calculate_AI_fluency.py's _run_batch."""
    client = _get_client()
    results: dict[str, dict] = {}
    chunk_buffer: dict[str, dict] = {}
    n_failed = 0

    print(f"Submitting {len(prompts)} request(s) to {_BASE_URL} at concurrency {_MAX_CONCURRENCY}", flush=True)
    start = time.monotonic()

    with ThreadPoolExecutor(max_workers=_MAX_CONCURRENCY) as pool:
        futures = {
            pool.submit(_call_one, client, model_id, custom_id, prompt): custom_id
            for custom_id, prompt in prompts.items()
        }
        for i, future in enumerate(as_completed(futures), start=1):
            custom_id, result = future.result()
            if result is None:
                n_failed += 1
            else:
                results[custom_id] = result
                chunk_buffer[custom_id] = result

            is_last = i == len(prompts)
            if on_chunk is not None and chunk_buffer and (len(chunk_buffer) >= _ON_CHUNK_EVERY or is_last):
                on_chunk(chunk_buffer)
                chunk_buffer = {}

            if i % 50 == 0 or is_last:
                elapsed = time.monotonic() - start
                print(f"  {i}/{len(prompts)} done ({elapsed:.0f}s, {i / elapsed:.1f} req/s)", flush=True)

    if n_failed:
        print(f"{n_failed} request(s) failed and were skipped", flush=True)
    return results
