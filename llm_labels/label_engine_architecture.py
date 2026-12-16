"""
Per-component version of label_compressor_architecture.py: finds the
messages in which teams and the AI assistant discussed the high-level
architecture of each of the engine's three main components, separately, using
the local Qwen3.5 model (see llm_labels/llm_serving/serve_qwen.py):

  compressor  axial | centrifugal | mixed-flow
  turbine     axial | radial (radial-inflow) | mixed-flow
  combustor   layout: annular | can | can-annular
              flow path: straight-through | reverse-flow
              fuel injection: vaporizer | pressure atomizer | airblast | slinger

(label_compressor_architecture.py asked one question about "the compressor
and/or turbine" and returned one recommendation per chunk, so a
"centrifugal compressor + axial turbine" answer couldn't be split by
component, and it didn't cover the combustor at all.)

Two stages, as in label_compressor_architecture.py:
  1. Keyword prefilter: a conversation is a candidate if any message matches
     one component's keywords (COMPONENT_KEYWORDS); only chunks containing a
     hit are sent.
  2. LLM tagging: chunks of whole messages (CHUNK_TOKENS, CHUNK_OVERLAP
     messages repeated between consecutive chunks). For each component the
     model returns the message numbers about CHOOSING its architecture, what
     the assistant recommended, and what the team member said they chose or
     preferred.

Writes one row per chunk to
llm_labels/data/outputs/engine_architecture/chunk_labels_<model>.jsonl.
Incremental and resumable: chunks already in the file are skipped.

Usage:
    python3 label_engine_architecture.py --dry-run           # just count chunks
    python3 label_engine_architecture.py --limit 20          # smoke test
    python3 label_engine_architecture.py --concurrency 16
    python3 label_engine_architecture.py --iap-only          # only conversations in the paper's IAP window
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import tiktoken

from label_compressor_architecture import (BASE_URL, CHUNK_OVERLAP, CHUNK_TOKENS, CSV_DIR, DEFAULT_MODEL,
                                           MAX_TOKENS_RESPONSE, format_turn, message_text, parse_response)

OUTPUT_DIR = Path(__file__).parent / "data" / "outputs" / "engine_architecture"
POST_CHALLENGE_DEADLINE = pd.Timestamp("2026-01-31")  # = parameters.py; IAP window

COMPONENTS = ["compressor", "turbine", "combustor"]
COMPONENT_KEYWORDS = {
    "compressor_turbine": r"\baxial|centrifugal|\bradial[- ](?:in-?flow|compressor|turbine|impeller|flow)|mixed[- ]flow",
    "combustor": (r"\bannular|\bcan[- ]type|\bcan combustor|\bcan[- ]annular|tubo[- ]?annular|\bcannular|multi[- ]?can"
                  r"|reverse[- ]flow|straight[- ]through|vapori[sz]|atomi[sz]|\bslinger|j[- ]tube|air[- ]?blast"),
}
KEYWORD_RE = re.compile("|".join(f"(?:{p})" for p in COMPONENT_KEYWORDS.values()), re.IGNORECASE)

_enc = tiktoken.get_encoding("cl100k_base")

PROMPT_TEMPLATE = """\
You are looking at part of a conversation between a student and an AI \
assistant during the JARVIS Challenge, an engineering design competition \
where student teams design, build, and test a small turbojet engine over \
several weeks.

Three high-level architecture decisions are made for the engine's main \
components. Consider EACH component SEPARATELY:

1. COMPRESSOR: axial vs. centrifugal (radial) vs. mixed-flow.
2. TURBINE: axial vs. radial (radial-inflow) vs. mixed-flow.
3. COMBUSTOR: its layout (annular vs. can / tubular vs. can-annular), its \
flow path (straight-through vs. reverse-flow), and how fuel is injected \
(vaporizer tubes / sticks, pressure atomizer nozzles, airblast, or a \
rotary slinger).

For each component, identify every message in this excerpt that is about \
MAKING THAT COMPONENT'S ARCHITECTURE CHOICE. A message counts if it:
- asks which architecture to use for that component, or which is better;
- compares the options (efficiency, pressure ratio, size, weight, \
manufacturability, cost, difficulty, ignition/stability, suitability for a \
small engine, etc.) in the context of choosing between them;
- recommends, justifies, questions, or announces a choice for that component.

A message does NOT count if it:
- only does detailed design or analysis within an architecture already \
assumed, without weighing the alternative (e.g. sizing an impeller, \
computing blade angles, sizing liner holes of an annular combustor);
- uses a keyword in an unrelated sense (axial load or thrust, axial \
clearance, axial velocity component, radial bearing, radial stress, \
"annular" for a duct or gap that isn't the combustor layout);
- mentions an architecture only in passing, e.g. in a list of parts.

Both User and Assistant messages can count. A message can count for more \
than one component (e.g. "use a centrifugal compressor and an axial \
turbine"). Count a short follow-up that continues the discussion even if it \
doesn't repeat the keywords.

For each component also report:
- "recommendation": what the ASSISTANT recommended for it in this excerpt;
- "team_choice": what the TEAM MEMBER (User) said they chose, plan to use, or \
prefer for it, independently of the assistant.
Use "none" if not stated; "depends" if the assistant explicitly left it \
open. For the combustor, give the layout (annular | can | can-annular), and \
fill "combustor_flow" and "combustor_injection" the same way.

EXCERPT (messages {first_turn}-{last_turn}):
{conversation_text}

Respond ONLY with a valid JSON object in exactly this structure — no \
explanation, markdown, or extra text:
{{"compressor": {{"turns": [<message numbers>], "recommendation": "<axial | centrifugal | mixed-flow | depends | none>", "team_choice": "<axial | centrifugal | mixed-flow | none>"}}, \
"turbine": {{"turns": [<message numbers>], "recommendation": "<axial | radial | mixed-flow | depends | none>", "team_choice": "<axial | radial | mixed-flow | none>"}}, \
"combustor": {{"turns": [<message numbers>], "recommendation": "<annular | can | can-annular | depends | none>", "team_choice": "<annular | can | can-annular | none>", \
"flow_recommendation": "<straight-through | reverse-flow | depends | none>", "flow_team_choice": "<straight-through | reverse-flow | none>", \
"injection_recommendation": "<vaporizer | pressure-atomizer | airblast | slinger | depends | none>", "injection_team_choice": "<vaporizer | pressure-atomizer | airblast | slinger | none>"}}, \
"summary": "<one sentence on what was discussed per component, empty if nothing on-topic>"}}\
"""


def chunk_conversation(conv_df: pd.DataFrame) -> list[list[pd.Series]]:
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


def build_requests(iap_only: bool) -> dict[str, dict]:
    df = pd.concat([pd.read_csv(p) for p in sorted(CSV_DIR.glob("user_*.csv"))], ignore_index=True)
    if iap_only:
        start = pd.to_datetime(df.groupby("Conversation ID")["Conversation Start"].transform("first"))
        df = df[start < POST_CHALLENGE_DEADLINE]
    hits = df["Message"].fillna("").str.contains(KEYWORD_RE)
    candidates = df[df["Conversation ID"].isin(df.loc[hits, "Conversation ID"])]
    requests = {}
    for conv_id, conv_df in candidates.groupby("Conversation ID"):
        for i, chunk in enumerate(chunk_conversation(conv_df)):
            if not any(KEYWORD_RE.search(message_text(row)) for row in chunk):
                continue
            turns = [int(row["Message #"]) for row in chunk]
            prompt = PROMPT_TEMPLATE.format(first_turn=turns[0], last_turn=turns[-1],
                                            conversation_text="\n".join(format_turn(row) for row in chunk))
            requests[f"{conv_id}::{i}"] = {"conversation_id": conv_id, "chunk": i, "turns": turns, "prompt": prompt}
    print(f"{candidates['Conversation ID'].nunique()} keyword-hit conversation(s) -> {len(requests)} chunk(s)")
    return requests


def label_chunk(client, model: str, enable_thinking: bool, request: dict) -> dict:
    response = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": request["prompt"]}], max_tokens=MAX_TOKENS_RESPONSE,
        extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}})
    content = response.choices[0].message.content
    if content is None:
        raise ValueError("empty response (thinking used up the token budget)")
    answer = parse_response(content)
    for comp in COMPONENTS:
        part = answer.get(comp) or {}
        # Keep only message numbers that are actually in this chunk.
        part["turns"] = sorted({int(t) for t in part.get("turns", []) if str(t).strip().lstrip("-").isdigit()}
                               & set(request["turns"]))
        answer[comp] = part
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Only label this many not-yet-labeled chunks.")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--iap-only", action="store_true", help="Only conversations starting before the IAP deadline.")
    parser.add_argument("--dry-run", action="store_true", help="Count the chunks and exit.")
    args = parser.parse_args()

    requests = build_requests(args.iap_only)
    if args.dry_run:
        return
    import openai

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"chunk_labels_{args.model.replace('/', '__')}.jsonl"
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {json.loads(line)["chunk_id"] for line in f if line.strip()}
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
