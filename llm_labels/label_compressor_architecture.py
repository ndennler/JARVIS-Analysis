"""
Finds the messages in which teams and the AI assistant discussed the choice
between an axial and a centrifugal (radial) architecture for their engine's
compressor or turbine, using the local Qwen3.5 model (see
llm_labels/llm_serving/serve_qwen.py).

Two stages:
  1. Keyword prefilter: only conversations with at least one message
     matching KEYWORD_RE (axial / centrifugal / radial compressor|turbine|
     impeller|inflow / mixed-flow) are considered. A discussion of this
     choice that never uses any of those words is unlikely.
  2. LLM tagging: each candidate conversation is split into chunks of whole
     messages of at most CHUNK_TOKENS (the server's context is 32768, shared
     with the thinking budget), with CHUNK_OVERLAP messages repeated between
     consecutive chunks so a discussion isn't cut at a boundary. Only chunks
     containing a keyword hit are sent. The model returns the message numbers
     in that chunk that are about the architecture choice; a conversation's
     on-topic set is the union across its chunks.

"About the choice" means comparing the two architectures, asking which to
use, recommending or justifying one, or discussing the trade-offs as a
decision. Detailed design work inside an already-chosen architecture (e.g.
sizing a centrifugal impeller) and unrelated senses of the words (axial
load, axial clearance, radial bearing) don't count.

Writes one row per chunk to
llm_labels/data/outputs/compressor_architecture/chunk_labels_<model>.jsonl:
conversation_id, chunk index, the chunk's message numbers, and the model's
answer. Incremental and resumable: chunks already in the file are skipped,
so it's safe to Ctrl+C and restart.

Usage:
    python3 label_compressor_architecture.py
    python3 label_compressor_architecture.py --limit 20      # smoke-test a few chunks first
    python3 label_compressor_architecture.py --concurrency 4
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openai
import pandas as pd
import tiktoken

ROOT = Path(__file__).parent.parent
CSV_DIR = ROOT / "llm_labels" / "data" / "user_csvs"
OUTPUT_DIR = Path(__file__).parent / "data" / "outputs" / "compressor_architecture"

DEFAULT_MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4-thinking"
BASE_URL = "http://localhost:8000/v1"

CHUNK_TOKENS = 12_000  # same budget as check_conversation_relevance.py, leaving room for thinking
CHUNK_OVERLAP = 2
MAX_TOKENS_RESPONSE = 16_000  # thinking + JSON; 6000 ran out on a third of pilot chunks. 12.5k prompt + 16k stays under the 32768 window

KEYWORD_RE = re.compile(
    r"\baxial|centrifugal|\bradial[- ](?:in-?flow|compressor|turbine|impeller|flow)|mixed[- ]flow",
    re.IGNORECASE,
)

_enc = tiktoken.get_encoding("cl100k_base")

PROMPT_TEMPLATE = """\
You are looking at part of a conversation between a student and an AI \
assistant during the JARVIS Challenge, an engineering design competition \
where student teams design, build, and test a small turbojet engine over \
several weeks.

One consequential early design decision is the engine's turbomachinery \
architecture: whether the compressor (and/or turbine) should be AXIAL or \
CENTRIFUGAL (also called radial; mixed-flow is an in-between option).

Identify every message in this excerpt that is about MAKING THAT CHOICE. A \
message counts if it:
- asks whether to use an axial or a centrifugal/radial compressor or turbine, \
or which is better for the team's engine;
- compares the two architectures (efficiency, pressure ratio per stage, \
size, manufacturability, cost, difficulty, suitability for a small engine, \
etc.) in the context of choosing between them;
- recommends, justifies, questions, or announces a choice between them.

A message does NOT count if it:
- only does detailed design or analysis within an architecture that is \
already assumed, without weighing the alternative (e.g. sizing an impeller, \
computing blade angles for a centrifugal compressor);
- uses "axial" or "radial" in an unrelated sense (axial load or thrust, axial \
clearance, axial velocity component, radial bearing, radial stress);
- mentions an architecture only in passing, e.g. a list of engine parts.

Both User and Assistant messages can count. Count a short follow-up that \
continues an architecture discussion (e.g. "which one would be easier to \
machine?") even if it doesn't repeat the keywords.

EXCERPT (messages {first_turn}-{last_turn}):
{conversation_text}

Respond ONLY with a valid JSON object in exactly this structure — no \
explanation, markdown, or extra text:
{{"on_topic_turns": [<message numbers from this excerpt, empty if none>], \
"components": [<any of "compressor", "turbine">], \
"recommendation": "<what the assistant recommended: axial | centrifugal | mixed-flow | depends | none>", \
"summary": "<one sentence on what was discussed, empty if nothing on-topic>"}}\
"""


def message_text(row: pd.Series) -> str:
    """Same convention as check_conversation_relevance.py's
    format_conversation(): message text with attachment descriptions appended."""
    text = str(row["Message"]) if pd.notna(row["Message"]) else ""
    descriptions = row.get("File Descriptions")
    if pd.notna(descriptions) and str(descriptions).strip():
        text = f"{text} {descriptions}"
    return text


def format_turn(row: pd.Series) -> str:
    sender = "User" if str(row["Model/Sender"]).upper() == "USER" else "Assistant"
    return f"[Turn {int(row['Message #'])}] {sender}: {message_text(row)}"


def chunk_conversation(conv_df: pd.DataFrame) -> list[list[pd.Series]]:
    """Greedy chunks of whole messages up to CHUNK_TOKENS, each starting
    CHUNK_OVERLAP messages before where the previous one ended."""
    rows = [row for _, row in conv_df.sort_values("Message #").iterrows()]
    sizes = [len(_enc.encode(format_turn(row))) for row in rows]
    chunks, start = [], 0
    while start < len(rows):
        end, total = start, 0
        while end < len(rows) and (end == start or total + sizes[end] <= CHUNK_TOKENS):
            total += sizes[end]
            end += 1
        chunks.append(rows[start:end])
        if end == len(rows):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


def build_requests() -> dict[str, dict]:
    """chunk_id -> {conversation_id, chunk, turns, prompt} for every keyword-hit chunk."""
    df = pd.concat([pd.read_csv(p) for p in sorted(CSV_DIR.glob("user_*.csv"))], ignore_index=True)
    hits = df["Message"].fillna("").str.contains(KEYWORD_RE)
    candidates = df[df["Conversation ID"].isin(df.loc[hits, "Conversation ID"])]
    requests = {}
    for conv_id, conv_df in candidates.groupby("Conversation ID"):
        for i, chunk in enumerate(chunk_conversation(conv_df)):
            if not any(KEYWORD_RE.search(message_text(row)) for row in chunk):
                continue
            turns = [int(row["Message #"]) for row in chunk]
            prompt = PROMPT_TEMPLATE.format(
                first_turn=turns[0], last_turn=turns[-1],
                conversation_text="\n".join(format_turn(row) for row in chunk),
            )
            requests[f"{conv_id}::{i}"] = {"conversation_id": conv_id, "chunk": i, "turns": turns, "prompt": prompt}
    print(f"{candidates['Conversation ID'].nunique()} keyword-hit conversation(s) -> {len(requests)} chunk(s) to label")
    return requests


def parse_response(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text.strip())


def label_chunk(client: openai.OpenAI, model: str, enable_thinking: bool, request: dict) -> dict:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": request["prompt"]}],
        max_tokens=MAX_TOKENS_RESPONSE,
        extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
    )
    content = response.choices[0].message.content
    if content is None:
        raise ValueError("empty response (thinking used up the token budget)")
    answer = parse_response(content)
    # Keep only message numbers that are actually in this chunk.
    answer["on_topic_turns"] = sorted({int(t) for t in answer.get("on_topic_turns", [])} & set(request["turns"]))
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Only label this many not-yet-labeled chunks.")
    parser.add_argument("--no-thinking", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"chunk_labels_{args.model.replace('/', '__')}.jsonl"
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {json.loads(line)["chunk_id"] for line in f if line.strip()}

    requests = build_requests()
    todo = [cid for cid in requests if cid not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f"{len(done)} already labeled, {len(todo)} to go -> {out_path}")

    client = openai.OpenAI(base_url=BASE_URL, api_key="not-needed")
    n_failed = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, open(out_path, "a") as out:
        futures = {pool.submit(label_chunk, client, args.model, not args.no_thinking, requests[cid]): cid
                   for cid in todo}
        for i, future in enumerate(as_completed(futures), start=1):
            cid = futures[future]
            try:
                answer = future.result()
            except Exception as e:
                n_failed += 1
                print(f"  Warning: {cid} failed ({e!r}) — will retry on the next run", flush=True)
                continue
            req = requests[cid]
            out.write(json.dumps({"chunk_id": cid, "conversation_id": req["conversation_id"], "chunk": req["chunk"],
                                  "turns": req["turns"], **answer}) + "\n")
            out.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done", flush=True)
    if n_failed:
        print(f"{n_failed} chunk(s) failed; rerun to retry them")


if __name__ == "__main__":
    main()
