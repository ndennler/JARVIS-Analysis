"""
Classifies every partitioned conversation (llm_labels/data/user_csvs/) as
on-topic for the JARVIS Challenge or not, using the local Qwen3.5 model (see
llm_labels/llm_serving/serve_qwen.py). Some conversations — especially ones
started after January 30, 2026, the last day of the Challenge (see
parameters.py's JARVIS_CHALLENGE_LAST_DAY) — turn out to be
unrelated (other classes' homework, personal projects, unrelated general
questions), and this flags those so they can be excluded downstream.

Writes one row per conversation to
llm_labels/data/metadata/conversation_validity.csv:
  - conversation_id
  - is_valid (True/False)
  - topic — a brief description of what the conversation is actually about,
    populated only when is_valid is False (blank when True, since "about
    the JARVIS Challenge" already says what a valid one is about).

Conversation text is built the same way 02_calculate_AI_fluency.py/
04_calculate_JARVIS_score.py's format_conversation() does — both User and
Assistant turns, with any attached-file descriptions
(01_partition_conversations.py's "File Descriptions" column) appended
inline — truncated to MAX_CONV_TOKENS (keeping the earliest turns) for the
rare very long conversation.

Thinking is ON by default here (unlike describe_attachments.py) — this is
an actual judgment call across a whole conversation, not a quick perception
task, and the user asked for the thinking model specifically. Pass
--no-thinking to turn it off.

Incremental and resumable like every other llm_labels script: writes to the
output CSV as results come in, and skips any conversation_id already present
in it on a rerun — safe to Ctrl+C and restart.

Usage:
    python3 check_conversation_relevance.py
    python3 check_conversation_relevance.py --limit 20       # smoke-test a few first
    python3 check_conversation_relevance.py --concurrency 8
    python3 check_conversation_relevance.py --no-thinking
"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openai
import pandas as pd
import tiktoken

ROOT = Path(__file__).parent.parent
CSV_DIR = ROOT / "llm_labels" / "data" / "user_csvs"
OUTPUT_CSV = Path(__file__).parent / "data" / "metadata" / "conversation_validity.csv"

DEFAULT_MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4-thinking"
BASE_URL = "http://localhost:8000/v1"

MAX_CONV_TOKENS = 12_000  # kept well under the server's 32768 window, one call per conversation so no need to be as tight as 06_discover_features.py's 9000
MAX_TOKENS_RESPONSE = 6000  # generous — thinking + a short JSON answer; content=None (budget exhausted) has bitten this pipeline before, even at 3000

CSV_FIELDS = ["conversation_id", "is_valid", "topic"]

_enc = tiktoken.get_encoding("cl100k_base")

PROMPT_TEMPLATE = """\
You are looking at a conversation between a student and an AI assistant \
during the JARVIS Challenge, an engineering design competition where \
student teams design, build, and test a small turbojet engine over several \
weeks (January 5 - January 30, 2026 was the official judged period, though \
some students kept using the assistant after that).

Some conversations turn out to be unrelated to the JARVIS Challenge — e.g. \
help with unrelated coursework, a personal project, or general questions \
with no connection to engine design, testing, or the competition. This is \
more common in conversations that happened after January 30, 2026.

Determine whether this conversation is genuinely about the JARVIS \
Challenge (engine design, analysis, testing, competition logistics, \
teammates/scheduling for it, etc.).

- Set "is_valid" to true if the conversation is about the JARVIS Challenge, \
false otherwise.
- If "is_valid" is false, set "topic" to a brief (under 10 words) \
description of what the conversation is actually about instead. If \
"is_valid" is true, set "topic" to an empty string.

CONVERSATION:
{conversation_text}

Respond ONLY with a valid JSON object in exactly this structure — no \
explanation, markdown, or extra text:
{{"is_valid": true, "topic": ""}}\
"""

_client = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(base_url=BASE_URL, api_key="not-needed")
    return _client


def format_conversation(conv_df: pd.DataFrame) -> str:
    """Same convention as 02_calculate_AI_fluency.py/
    04_calculate_JARVIS_score.py's format_conversation() — full
    User+Assistant text with attachment descriptions appended inline —
    truncated (keeping the earliest turns) if it doesn't fit."""
    lines = []
    for _, row in conv_df.sort_values("Message #").iterrows():
        sender = "User" if str(row["Model/Sender"]).upper() == "USER" else "Assistant"
        turn = int(row["Message #"])
        text = str(row["Message"])
        descriptions = row.get("File Descriptions")
        if pd.notna(descriptions) and str(descriptions).strip():
            text = f"{text} {descriptions}"
        lines.append(f"[Turn {turn}] {sender}: {text}")

    full_text = "\n".join(lines)
    tokens = _enc.encode(full_text)
    if len(tokens) <= MAX_CONV_TOKENS:
        return full_text
    return _enc.decode(tokens[:MAX_CONV_TOKENS]) + "\n[... truncated ...]"


def load_conversation_pool() -> dict[str, pd.DataFrame]:
    """conversation_id -> that conversation's full row set, across every
    partitioned user CSV. Deduplicates defensively (conversation_id should
    already be globally unique, but this makes that assumption explicit
    rather than silently overwriting on a collision)."""
    pool: dict[str, pd.DataFrame] = {}
    for csv_path in sorted(CSV_DIR.glob("user_*.csv")):
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        for conv_id, conv_df in df.groupby("Conversation ID"):
            if conv_id in pool:
                print(f"  Warning: conversation_id {conv_id} appears in more than one user CSV — keeping the first")
                continue
            pool[conv_id] = conv_df
    return pool


def classify_conversation(model: str, conv_id: str, conv_df: pd.DataFrame, enable_thinking: bool) -> dict:
    from labeling_utils import parse_llm_response

    prompt = PROMPT_TEMPLATE.format(conversation_text=format_conversation(conv_df))
    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS_RESPONSE,
            extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        )
        content = response.choices[0].message.content
        if not content:
            return {"conversation_id": conv_id, "is_valid": "", "topic": "[empty response — possibly ran out of tokens]"}
        result = parse_llm_response(content)
        is_valid = bool(result["is_valid"])
        topic = "" if is_valid else str(result.get("topic", "")).strip()
        return {"conversation_id": conv_id, "is_valid": is_valid, "topic": topic}
    except Exception as e:
        return {"conversation_id": conv_id, "is_valid": "", "topic": f"[error: {e!r}]"}


def load_done_ids(retry_errors: bool) -> set[str]:
    """conversation_ids to skip. With retry_errors, rows whose topic marks
    them as a failed/empty call are excluded from "done" so they get
    reprocessed instead of permanently stuck — the row gets overwritten
    (well, a second row appended; see main()'s comment) once it succeeds."""
    if not OUTPUT_CSV.exists():
        return set()
    df = pd.read_csv(OUTPUT_CSV)
    if retry_errors:
        df = df[~df["topic"].fillna("").str.startswith("[")]
    return set(df["conversation_id"].astype(str))


def main():
    import sys
    sys.path.insert(0, str(ROOT / "llm_labels" / "data" / "metadata"))

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None, help="Only process this many conversations (smoke-testing).")
    parser.add_argument("--no-thinking", action="store_true", help="Disable thinking (on by default for this script).")
    parser.add_argument("--retry-errors", action="store_true", help="Reprocess conversations whose last attempt "
                         "errored or came back empty, instead of treating them as done.")
    args = parser.parse_args()

    pool = load_conversation_pool()
    done_ids = load_done_ids(args.retry_errors)
    pending = {cid: df for cid, df in pool.items() if cid not in done_ids}
    print(f"{len(pool)} conversation(s) total, {len(done_ids)} already classified, {len(pending)} pending")

    if args.limit:
        pending = dict(list(pending.items())[:args.limit])
        print(f"--limit set: processing only {len(pending)} conversation(s)")

    if not pending:
        print("Nothing to do.")
        return

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    if args.retry_errors and OUTPUT_CSV.exists():
        # Drop the stale error rows for whatever's about to be reprocessed,
        # so a retry replaces them instead of appending a duplicate row for
        # the same conversation_id.
        existing = pd.read_csv(OUTPUT_CSV)
        existing = existing[~existing["conversation_id"].astype(str).isin(pending.keys())]
        existing.to_csv(OUTPUT_CSV, index=False)
    write_header = not OUTPUT_CSV.exists()
    n_done, n_invalid, n_error = 0, 0, 0

    with open(OUTPUT_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool_exec:
            futures = {
                pool_exec.submit(classify_conversation, args.model, cid, df, not args.no_thinking): cid
                for cid, df in pending.items()
            }
            for future in as_completed(futures):
                row = future.result()
                writer.writerow(row)
                f.flush()
                n_done += 1
                if row["topic"].startswith("[error") or row["topic"].startswith("[empty"):
                    n_error += 1
                    print(f"  [{n_done}/{len(pending)}] ERROR {row['conversation_id']}: {row['topic']}", flush=True)
                elif row["is_valid"] is False:
                    n_invalid += 1
                    print(f"  [{n_done}/{len(pending)}] INVALID {row['conversation_id']}: {row['topic']}", flush=True)
                else:
                    print(f"  [{n_done}/{len(pending)}] valid {row['conversation_id']}", flush=True)

    print(f"\nDone. {n_done} conversation(s) processed, {n_invalid} flagged invalid, {n_error} error(s). Output: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
