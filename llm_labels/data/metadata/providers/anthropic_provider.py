"""
Anthropic (Claude) provider — batch-only. Uses the Message Batches API
(https://docs.claude.com/en/docs/build-with-claude/batch-processing) since
labels don't need to be real-time and batch pricing is substantially cheaper.

Labels are collected via forced tool-use (tool_choice pins the model to a
single tool whose input_schema is RESPONSE_SCHEMA) rather than asking for
freeform JSON in the response text — the API itself guarantees a
schema-conforming result, and the tool's `input` comes back as an
already-parsed dict, so there's no text-to-JSON parsing step (and no way for
it to fail) at all.

submit_batch(model_id, prompts) chunks prompts into sub-batches that stay
under Anthropic's 256MB-per-batch request size limit, submits each as a
Message Batches job, blocks until it completes (polling every 30s), and
returns {custom_id: parsed_labels}. If `on_chunk` is given, it's called with
each sub-batch's results as soon as that sub-batch finishes.
"""

import json
import time
from typing import Callable
import anthropic
from labeling_utils import RESPONSE_SCHEMA

_POLL_SECONDS = 30
_TOOL_NAME = "record_behavior_labels"
_TOOLS = [{
    "name": _TOOL_NAME,
    "description": "Record the AI-fluency behavior labels for this conversation.",
    "input_schema": RESPONSE_SCHEMA,
}]
_TOOL_CHOICE = {"type": "tool", "name": _TOOL_NAME}

# Stay safely under Anthropic's hard 256MB-per-batch request size limit.
_MAX_BATCH_BYTES = 200_000_000


def _request_params(model_id: str, prompt: str) -> dict:
    return {
        "model": model_id,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}],
        "tools": _TOOLS,
        "tool_choice": _TOOL_CHOICE,
    }


def _submit_one_batch(client: anthropic.Anthropic, model_id: str, prompts: dict[str, str]) -> dict[str, dict]:
    batch = client.messages.batches.create(
        requests=[
            {"custom_id": custom_id, "params": _request_params(model_id, prompt)}
            for custom_id, prompt in prompts.items()
        ]
    )
    print(f"  Submitted batch {batch.id} ({len(prompts)} requests)", flush=True)

    while batch.processing_status != "ended":
        time.sleep(_POLL_SECONDS)
        batch = client.messages.batches.retrieve(batch.id)
        c = batch.request_counts
        print(
            f"    {batch.processing_status}: {c.succeeded} succeeded / {c.errored} errored / "
            f"{c.canceled} canceled / {c.expired} expired / {c.processing} processing",
            flush=True,
        )

    results: dict[str, dict] = {}
    for item in client.messages.batches.results(batch.id):
        if item.result.type != "succeeded":
            print(f"  Warning: skipping {item.custom_id} — batch result type={item.result.type}", flush=True)
            continue
        tool_use = next((b for b in item.result.message.content if b.type == "tool_use"), None)
        if tool_use is None:
            print(f"  Warning: skipping {item.custom_id} — no tool_use block in response", flush=True)
            continue
        results[item.custom_id] = tool_use.input

    return results


def submit_batch(
    model_id: str,
    prompts: dict[str, str],
    on_chunk: Callable[[dict[str, dict]], None] | None = None,
) -> dict[str, dict]:
    client = anthropic.Anthropic()

    # Chunk by the actual JSON-serialized request size, since that's exactly
    # what counts against Anthropic's 256MB-per-batch limit.
    chunks: list[dict[str, str]] = []
    current_chunk: dict[str, str] = {}
    current_bytes = 0
    for custom_id, prompt in prompts.items():
        body = {"custom_id": custom_id, "params": _request_params(model_id, prompt)}
        size = len(json.dumps(body).encode("utf-8"))
        if current_chunk and current_bytes + size > _MAX_BATCH_BYTES:
            chunks.append(current_chunk)
            current_chunk = {}
            current_bytes = 0
        current_chunk[custom_id] = prompt
        current_bytes += size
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
