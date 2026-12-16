"""
OpenAI provider — batch-only. Uses the Batch API
(https://platform.openai.com/docs/guides/batch) since labels don't need to
be real-time and batch pricing is substantially cheaper.

submit_batch(model_id, prompts) chunks prompts into sub-batches that stay
under each model's enqueued-token budget, submits each as a Batch API job,
blocks until it completes (polling every 30s), and returns
{custom_id: parsed_labels}. If `on_chunk` is given, it's called with each
sub-batch's results as soon as that sub-batch finishes, so the caller can
persist results incrementally rather than waiting on every sub-batch.
"""

import io
import json
import time
from typing import Callable
import openai
import tiktoken
from labeling_utils import RESPONSE_SCHEMA, parse_llm_response

_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "behavior_labels", "strict": True, "schema": RESPONSE_SCHEMA},
}

_DEFAULT_MAX_COMPLETION_TOKENS = 1024
# Per-model overrides for the few models that need one.
_MAX_COMPLETION_TOKENS: dict[str, int] = {}
_REASONING_EFFORT: dict[str, str] = {
    "gpt-5.5": "none",       # minimize reasoning-token spend before the JSON answer
    "gpt-5.6-luna": "none",  # same fix — was hitting max_completion_tokens on hidden reasoning before emitting any JSON, producing empty responses
}

# Per-model enqueued token limits (stay safely under each model's cap; org
# default is usually ~2M enqueued tokens per model).
_BATCH_TOKEN_LIMITS: dict[str, int] = {
    "gpt-5.5": 800_000,
}
_DEFAULT_BATCH_TOKEN_LIMIT = 1_800_000

_POLL_SECONDS = 30
_enc = tiktoken.get_encoding("cl100k_base")


def _make_request(custom_id: str, model_id: str, prompt: str) -> dict:
    body: dict = {
        "model": model_id,
        "max_completion_tokens": _MAX_COMPLETION_TOKENS.get(model_id, _DEFAULT_MAX_COMPLETION_TOKENS),
        "messages": [{"role": "user", "content": prompt}],
        "response_format": _RESPONSE_FORMAT,
    }
    if model_id in _REASONING_EFFORT:
        body["reasoning_effort"] = _REASONING_EFFORT[model_id]
    return {"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body}


def _submit_one_batch(client: openai.OpenAI, model_id: str, prompts: dict[str, str]) -> dict[str, dict]:
    jsonl = "\n".join(json.dumps(_make_request(cid, model_id, prompt)) for cid, prompt in prompts.items())

    batch_file = client.files.create(
        file=("requests.jsonl", io.BytesIO(jsonl.encode()), "application/jsonl"),
        purpose="batch",
    )
    batch = client.batches.create(
        input_file_id=batch_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    print(f"  Submitted batch {batch.id} ({len(prompts)} requests)", flush=True)

    while batch.status not in ("completed", "failed", "cancelled", "expired"):
        time.sleep(_POLL_SECONDS)
        batch = client.batches.retrieve(batch.id)
        c = batch.request_counts
        print(f"    {batch.status}: {c.completed} done / {c.failed} failed / {c.total} total", flush=True)

    if batch.status != "completed":
        if batch.error_file_id:
            print(client.files.content(batch.error_file_id).text, flush=True)
        if batch.errors and batch.errors.data:
            for err in batch.errors.data:
                print(f"    [{err.code}] {err.message}", flush=True)
        raise RuntimeError(f"Batch {batch.id} ended with status: {batch.status}")

    if batch.output_file_id is None:
        if batch.error_file_id:
            sample = client.files.content(batch.error_file_id).text.strip().splitlines()
            for line in sample[:3]:
                err = json.loads(line)
                print(f"    [{err['custom_id']}] {err['response']['body']['error']['message']}", flush=True)
        raise RuntimeError(f"Batch {batch.id} completed but produced no output (all requests failed)")

    results: dict[str, dict] = {}
    for line in client.files.content(batch.output_file_id).text.strip().splitlines():
        item = json.loads(line)
        custom_id = item["custom_id"]
        content = item["response"]["body"]["choices"][0]["message"]["content"]
        try:
            results[custom_id] = parse_llm_response(content)
        except (ValueError, KeyError) as e:
            print(f"  Warning: skipping {custom_id} — bad JSON response ({e})", flush=True)

    return results


def submit_batch(
    model_id: str,
    prompts: dict[str, str],
    on_chunk: Callable[[dict[str, dict]], None] | None = None,
) -> dict[str, dict]:
    """
    Submit prompts to the OpenAI Batch API, chunking into sub-batches if the
    total token count would exceed the per-model token budget. Blocks until
    all sub-batches complete.
    """
    client = openai.OpenAI()
    token_limit = _BATCH_TOKEN_LIMITS.get(model_id, _DEFAULT_BATCH_TOKEN_LIMIT)

    chunks: list[dict[str, str]] = []
    current_chunk: dict[str, str] = {}
    current_tokens = 0
    for cid, prompt in prompts.items():
        tokens = len(_enc.encode(prompt))
        if current_chunk and current_tokens + tokens > token_limit:
            chunks.append(current_chunk)
            current_chunk = {}
            current_tokens = 0
        current_chunk[cid] = prompt
        current_tokens += tokens
    if current_chunk:
        chunks.append(current_chunk)

    print(f"Submitting {len(prompts)} requests across {len(chunks)} batch(es)", flush=True)

    all_results: dict[str, dict] = {}
    for i, chunk in enumerate(chunks, start=1):
        print(f"Batch {i}/{len(chunks)}:", flush=True)
        chunk_results = _submit_one_batch(client, model_id, chunk)
        all_results.update(chunk_results)
        if on_chunk is not None:
            on_chunk(chunk_results)

    return all_results
