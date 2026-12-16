"""
Second, message-level pass over the week-1 engine-architecture discussions
found by label_engine_architecture.py, using the same local Qwen3.5 model.

label_engine_architecture.py gives, per chunk, which messages are about each
component's architecture and ONE assistant recommendation / team choice per
chunk, so it can't say who proposed an option first, or whether a team
changed its mind after the assistant's advice. This pass annotates each
on-topic message itself: which component and option it is about, its stance,
and a short verbatim quote as evidence. With the messages' timestamps that
gives an ordered sequence per team, which
the analysis turns into "who proposed it, did
the AI endorse / push back, did the team switch".

Scope: chunks with at least one on-topic message (any component) created in
program week 1 (days 1-7 from PROGRAM_START). Only those messages are
annotated; the rest of the chunk is context.

Stances
  Assistant: proposes (puts the option forward as the plan, unprompted, or
             specifies it inside a design), recommends (advises it over an
             alternative, in answer to a question), endorses (agrees with /
             validates an option the user already chose), warns (cautions
             against or argues against an option), compares (neutral
             comparison, no preference)
  User:      asks (asks which option, or about an option), considers (raises
             an option tentatively), states (says the team chose / will use /
             prefers it), rejects (says the team won't use it)

Writes one row per chunk to
llm_labels/data/outputs/engine_architecture/stance_labels_<model>.jsonl
(resumable, like the other labelers).

Usage:
    python3 label_engine_architecture_stances.py --dry-run
    python3 label_engine_architecture_stances.py --concurrency 24
    python3 label_engine_architecture_stances.py --model gpt-5.6-luna --concurrency 16   # OpenAI API, no GPU
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from label_compressor_architecture import BASE_URL, CSV_DIR, DEFAULT_MODEL, MAX_TOKENS_RESPONSE, format_turn, parse_response
from label_engine_architecture import COMPONENTS, OUTPUT_DIR, chunk_conversation

PROGRAM_START = pd.Timestamp("2026-01-05")  # = parameters.py
WEEK1_END = PROGRAM_START + pd.Timedelta(days=7)
DECISIONS = {
    "compressor": ["axial", "centrifugal", "mixed-flow"],
    "turbine": ["axial", "radial", "mixed-flow"],
    "combustor_layout": ["annular", "can", "can-annular"],
    "combustor_flow": ["straight-through", "reverse-flow"],
    "fuel_injection": ["vaporizer", "pressure-atomizer", "airblast", "slinger"],
}
ASSISTANT_STANCES = ["proposes", "recommends", "endorses", "warns", "compares"]
USER_STANCES = ["asks", "considers", "states", "rejects"]

PROMPT_TEMPLATE = """\
You are looking at part of a conversation between a student and an AI \
assistant during the JARVIS Challenge, an engineering design competition \
where student teams design, build, and test a small turbojet engine.

We study how the engine's high-level architecture choices were made:
- compressor: axial | centrifugal | mixed-flow
- turbine: axial | radial | mixed-flow
- combustor_layout: annular | can | can-annular
- combustor_flow: straight-through | reverse-flow
- fuel_injection: vaporizer | pressure-atomizer | airblast | slinger

Annotate ONLY these messages: {targets}. For each of them, list every \
(decision, option) it takes a position on, with the message's stance:

If the message is from the Assistant, stance is one of:
- "proposes": puts the option forward as the plan without being asked to \
choose (e.g. specifies it inside a design or plan);
- "recommends": advises this option over an alternative, in answer to a \
question or comparison;
- "endorses": agrees with or validates an option the User already chose;
- "warns": cautions against or argues against this option;
- "compares": discusses the option neutrally among alternatives, no preference.

If the message is from the User, stance is one of:
- "asks": asks which option to use, or asks about this option;
- "considers": raises this option tentatively, undecided;
- "states": says the team chose, will use, or prefers this option;
- "rejects": says the team won't use this option.

Give "evidence": a short VERBATIM quote (at most 20 words) from that message \
that shows the stance. Skip a message if it takes no position on any of \
these decisions. Don't annotate messages outside the list.

EXCERPT (messages {first_turn}-{last_turn}):
{conversation_text}

Respond ONLY with a valid JSON object in exactly this structure — no \
explanation, markdown, or extra text:
{{"events": [{{"turn": <message number>, "decision": "<compressor | turbine | combustor_layout | combustor_flow | fuel_injection>", \
"option": "<one option from that decision's list>", "stance": "<stance>", "evidence": "<short verbatim quote>"}}]}}\
"""


def build_requests() -> dict[str, dict]:
    labels_path = OUTPUT_DIR / f"chunk_labels_{DEFAULT_MODEL.replace('/', '__')}.jsonl"
    chunks = pd.read_json(labels_path, lines=True)
    df = pd.concat([pd.read_csv(p) for p in sorted(CSV_DIR.glob("user_*.csv"))], ignore_index=True)
    created = pd.to_datetime(df["Created At"], format="mixed")
    week1 = set(zip(df.loc[created < WEEK1_END, "Conversation ID"], df.loc[created < WEEK1_END, "Message #"]))
    by_conv = dict(tuple(df.groupby("Conversation ID")))
    requests = {}
    for _, ch in chunks.iterrows():
        turns = sorted({t for c in COMPONENTS for t in (ch[c] or {}).get("turns", [])
                        if (ch["conversation_id"], t) in week1})
        if not turns:
            continue
        rows = chunk_conversation(by_conv[ch["conversation_id"]])[ch["chunk"]]
        numbers = [int(r["Message #"]) for r in rows]
        assert numbers == ch["turns"], f"chunking changed for {ch['chunk_id']}"
        senders = {int(r["Message #"]): ("User" if str(r["Model/Sender"]).upper() == "USER" else "Assistant")
                   for r in rows}
        prompt = PROMPT_TEMPLATE.format(
            targets=", ".join(f"{t} ({senders[t]})" for t in turns), first_turn=numbers[0], last_turn=numbers[-1],
            conversation_text="\n".join(format_turn(r) for r in rows))
        requests[ch["chunk_id"]] = {"conversation_id": ch["conversation_id"], "chunk": int(ch["chunk"]),
                                    "targets": turns, "senders": {t: senders[t] for t in turns}, "prompt": prompt}
    print(f"{len(requests)} chunk(s) with week-1 on-topic messages "
          f"({sum(len(r['targets']) for r in requests.values())} messages to annotate)")
    return requests


def clean_events(events: list, request: dict) -> list[dict]:
    """Keep well-formed events on target messages, with a stance valid for the sender."""
    out = []
    for e in events or []:
        try:
            turn = int(e["turn"])
        except (KeyError, TypeError, ValueError):
            continue
        dec, opt, stance = str(e.get("decision", "")), str(e.get("option", "")).lower(), str(e.get("stance", ""))
        sender = request["senders"].get(turn)
        valid = ASSISTANT_STANCES if sender == "Assistant" else USER_STANCES
        if sender and dec in DECISIONS and opt in DECISIONS[dec] and stance in valid:
            out.append({"turn": turn, "sender": sender, "decision": dec, "option": opt, "stance": stance,
                        "evidence": str(e.get("evidence", ""))[:300]})
    return out


def label_chunk(client, model: str, request: dict) -> dict:
    if model.startswith("gpt-"):  # OpenAI API (e.g. gpt-5.6-luna)
        response = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": request["prompt"]}],
            max_completion_tokens=16_000, reasoning_effort="low", response_format={"type": "json_object"})
    else:  # local vLLM server (Qwen)
        response = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": request["prompt"]}], max_tokens=MAX_TOKENS_RESPONSE,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    content = response.choices[0].message.content
    if content is None:
        raise ValueError("empty response (thinking used up the token budget)")
    raw = parse_response(content).get("events", [])
    return {"events": clean_events(raw, request), "n_raw_events": len(raw)}


def _env_key(name: str) -> str:
    """name from the environment, else from the repo's .env."""
    import os
    if os.environ.get(name):
        return os.environ[name]
    for line in (Path(__file__).parent.parent / ".env").read_text().splitlines():
        if line.strip().startswith(f"{name}="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit(f"{name} not set")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    requests = build_requests()
    if args.dry_run:
        return
    import openai

    out_path = OUTPUT_DIR / f"stance_labels_{args.model.replace('/', '__')}.jsonl"
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {json.loads(line)["chunk_id"] for line in f if line.strip()}
    todo = [cid for cid in requests if cid not in done][:args.limit]
    print(f"{len(done)} already labeled, {len(todo)} to go -> {out_path}")
    if args.model.startswith("gpt-"):
        client = openai.OpenAI(api_key=_env_key("OPENAI_API_KEY"), max_retries=5)
    else:
        client = openai.OpenAI(base_url=BASE_URL, api_key="not-needed")
    n_failed = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, open(out_path, "a") as out:
        futures = {pool.submit(label_chunk, client, args.model, requests[cid]): cid for cid in todo}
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
                                  "targets": req["targets"], **answer}) + "\n")
            out.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done", flush=True)
    if n_failed:
        print(f"{n_failed} chunk(s) failed; rerun to retry them")


if __name__ == "__main__":
    main()
