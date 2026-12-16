"""
For each partitioned user CSV (see partition_conversations.py), sends each
conversation to an LLM and writes one JSON label file per conversation to
llm_labels/data/json_labels/<model>/. This script only produces those JSON
files — no CSV compilation happens here (see 03_compile_jsons.py for that).

Each of the 11 AI-fluency behaviors is scored with its own separate LLM call
rather than asking about all 11 at once — a single call judging 11 things
simultaneously is more error-prone, and per-behavior calls let --retry-failed
re-query just the behaviors that came back suspect instead of the whole
conversation, uniformly across every provider (previously only the local
qwen provider could do partial retry, since it was the only one making
per-behavior calls to begin with).

--provider selects which llm_labels/data/metadata/providers/<provider>_provider.py
implements the actual API call; --model is the model ID string passed
through to it (e.g. claude-sonnet-5, gpt-5.4-mini, or claude-haiku-4-5 via
--provider parley). Ignored by --provider qwen, which always loads the one
local Qwen3-32B model.

--provider anthropic and --provider openai are batch-only (BATCH_PROVIDERS
below) — they submit every pending (conversation, behavior) pair as one
Batch API job and block until it completes, since labels don't need to be
real-time and batch pricing is substantially cheaper than synchronous calls.
The other providers (qwen, parley, dummy) don't support batching, so they
still label behavior-by-behavior as they complete.
"""

from pathlib import Path
import argparse
import importlib
import json
import os
import sys
import pandas as pd
import tiktoken
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
METADATA_DIR = ROOT / "llm_labels" / "data" / "metadata"
sys.path.insert(0, str(METADATA_DIR))
sys.path.insert(0, str(METADATA_DIR / "providers"))
from labeling_utils import BEHAVIOR_PROMPTS, PROMPT_TEMPLATE

# ── Configuration ─────────────────────────────────────────────────────────────

CSV_DIR = ROOT / "llm_labels" / "data" / "user_csvs"
JSON_DIR = ROOT / "llm_labels" / "data" / "json_labels"

MAX_PROMPT_TOKENS = 272_000  # cloud API full-prompt limit
# qwen's context window is much smaller than the cloud APIs', so its limit is
# on conversation text length directly rather than full-prompt length.
LOCAL_PROVIDERS = {"qwen"}
LOCAL_MAX_CONV_TOKENS = 3_000

# vLLM's context window is server-configured (see llm_serving/serve_qwen.py's
# --max-model-len, default 32768) and enforced server-side — a full-prompt
# token count anywhere near MAX_PROMPT_TOKENS above gets rejected with a 400
# instead of silently truncated. Kept well under 32768 to leave headroom for
# tiktoken's cl100k_base being only an approximation of Qwen's real
# tokenizer (same approximation this file already makes for every other
# provider) plus room for the response. Override via VLLM_MAX_PROMPT_TOKENS
# if the server was launched with a different --max-model-len.
VLLM_MAX_PROMPT_TOKENS = int(os.environ.get("VLLM_MAX_PROMPT_TOKENS", 28_000))

# Providers routed through submit_batch() instead of a per-call call_llm()
# loop. anthropic/openai only support batch submission at all; vllm supports
# both (see data/metadata/providers/vllm_provider.py) but is routed through
# here anyway since submit_batch()'s concurrency is the whole point of
# running a local vLLM server — a one-at-a-time call_llm() loop against it
# gets none of that server's --max-num-seqs throughput.
BATCH_PROVIDERS = {"anthropic", "openai", "vllm"}

BEHAVIORS: list[str] = list(BEHAVIOR_PROMPTS.keys())
_enc = tiktoken.get_encoding("cl100k_base")

# ── Globals set by main() from argv ─────────────────────────────────────────────
PROVIDER: str = ""
MODEL_ID: str = ""
call_llm = None  # provider_module.call_llm

# --retry-failed: cached behaviors with "present": False are re-queried, since
# that's the fallback a parse failure leaves — True labels are always genuine
# and left untouched.
RETRY_FAILED = False
# --pids: restrict to specific PIDs.
PIDS: set[int] | None = None


# ── Core logic ────────────────────────────────────────────────────────────────

def format_conversation(conv_df: pd.DataFrame) -> str:
    """Convert a conversation's rows into a numbered text block. A message
    with one or more attachments gets 01_partition_conversations.py's
    pre-formatted "File Descriptions" value (e.g. "[Attached 2 files: 1.
    ..., 2. ...]") appended, so the model knows an attachment existed and
    roughly what it showed — previously this was silently invisible to it."""
    lines = []
    for _, row in conv_df.sort_values("Message #").iterrows():
        sender = "User" if str(row["Model/Sender"]).upper() == "USER" else "Assistant"
        turn = int(row["Message #"])
        text = str(row["Message"])
        descriptions = row.get("File Descriptions")
        if pd.notna(descriptions) and str(descriptions).strip():
            text = f"{text} {descriptions}"
        lines.append(f"[Turn {turn}] {sender}: {text}")
    return "\n".join(lines)


def create_prompt(conversation_text: str, behavior: str) -> str:
    """Build the prompt asking the LLM to label a single behavior."""
    return PROMPT_TEMPLATE.format(
        behavior_description=BEHAVIOR_PROMPTS[behavior],
        conversation_text=conversation_text,
    )


def _merge_single(a: dict, b: dict) -> dict:
    """OR two single-behavior results: present if either half is present,
    evidence combined. error=True propagates from either half — a merged
    "present" of True is still a genuine finding (the successful half found
    it), but the merge as a whole is incomplete coverage, worth surfacing
    the same as any other error."""
    merged = {
        "present": a["present"] or b["present"],
        "message_numbers": sorted(set(a["message_numbers"]) | set(b["message_numbers"])),
    }
    if a.get("error") or b.get("error"):
        merged["error"] = True
    return merged


def _over_token_limit(conv_df: pd.DataFrame, behavior: str) -> bool:
    """True if this conversation chunk needs to be split before calling the LLM."""
    if PROVIDER in LOCAL_PROVIDERS:
        return len(_enc.encode(format_conversation(conv_df))) > LOCAL_MAX_CONV_TOKENS
    prompt_limit = VLLM_MAX_PROMPT_TOKENS if PROVIDER == "vllm" else MAX_PROMPT_TOKENS
    return len(_enc.encode(create_prompt(format_conversation(conv_df), behavior))) > prompt_limit


def label_conversation(conv_df: pd.DataFrame, behavior: str) -> dict:
    """
    Score a single behavior on a single conversation via the LLM. If the
    conversation exceeds the token limit, splits it in half and ORs results.

    Returns {"present": bool, "message_numbers": list[int]}.
    """
    if _over_token_limit(conv_df, behavior) and len(conv_df) > 1:
        mid = len(conv_df) // 2
        return _merge_single(
            label_conversation(conv_df.iloc[:mid], behavior),
            label_conversation(conv_df.iloc[mid:], behavior),
        )
    prompt = create_prompt(format_conversation(conv_df), behavior)
    return _safe_call_llm(prompt, behavior)


def _safe_call_llm(prompt: str, behavior: str) -> dict:
    """call_llm(), but a parse failure or malformed response degrades to
    present=False, error=True instead of crashing the whole run — error=True
    so a failed call is never confused with a genuine negative label
    downstream (see _pending_retry_behaviors). The batch providers
    (anthropic/openai) already handle this per-item internally, and qwen
    self-protects too — this is the safety net for every other sync
    provider (parley, and any future one) that doesn't."""
    try:
        result = call_llm(MODEL_ID, prompt)
        if "present" not in result or "message_numbers" not in result:
            raise ValueError(f"missing expected keys: {result!r}")
        return result
    except (ValueError, KeyError, TypeError) as e:
        print(f"  Warning: call failed for behavior={behavior} ({e!r}) — marking as error", flush=True)
        return {"present": False, "message_numbers": [], "error": True}


def _prompts_for_conv(conv_df: pd.DataFrame, behavior: str) -> list[str]:
    """Batch-mode counterpart to label_conversation(): instead of calling the
    LLM immediately, returns the flat list of prompts a (conversation,
    behavior) pair needs (more than one if it had to be split for the token
    limit), for the caller to submit as part of one big batch and merge
    results from later."""
    if _over_token_limit(conv_df, behavior) and len(conv_df) > 1:
        mid = len(conv_df) // 2
        return _prompts_for_conv(conv_df.iloc[:mid], behavior) + _prompts_for_conv(conv_df.iloc[mid:], behavior)
    return [create_prompt(format_conversation(conv_df), behavior)]


def _pending_retry_behaviors(labels: dict[str, dict]) -> list[str]:
    """Behaviors worth re-querying: marked error=True by a failed call (see
    _safe_call_llm/_run_batch) and not already stamped "retried" by an
    earlier --retry-failed pass. Genuine present=False labels (no error
    flag) are left alone — they're real negatives, not failures, and with
    many behaviors legitimately absent on most conversations, retrying
    every False label would mostly re-query correct answers."""
    return [
        b for b in BEHAVIORS
        if labels.get(b, {}).get("error") and not labels.get(b, {}).get("retried")
    ]


def _behaviors_to_query(json_path: Path) -> tuple[dict | None, list[str]]:
    """Return (existing_labels_or_None, behaviors_needing_a_call).

    A conversation with no cached file is brand new: every behavior needs
    querying. A cached conversation is queried for any behavior missing
    from its cached labels entirely — e.g. one added to BEHAVIORS after
    this conversation was first labeled — regardless of --retry-failed,
    since that's a gap that was never queried at all, not a retry of a
    failed call. --retry-failed additionally re-queries its
    error=True-and-not-yet-retried behaviors (see _pending_retry_behaviors)
    — a failed call is marked error=True and defaults to present=False, but
    that default is never confused with a genuine negative, which has no
    error flag.
    """
    if not json_path.exists():
        return None, list(BEHAVIORS)
    with open(json_path) as f:
        existing = json.load(f)
    missing = [b for b in BEHAVIORS if b not in existing]
    if not RETRY_FAILED:
        return existing, missing
    return existing, missing + [b for b in _pending_retry_behaviors(existing) if b not in missing]


def _count_pending_behaviors(csv_paths: list[Path], model_json_dir: Path) -> int:
    """Total (conversation, behavior) units of work across every user CSV —
    used to size the progress bar for the synchronous (non-batch) providers.
    Counts one unit per behavior regardless of whether label_conversation()
    ends up splitting it into more than one LLM call (rare — only very long
    conversations) — a good-enough approximation for an ETA, not an exact
    call count."""
    total = 0
    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        user_id = int(df["user_id"].iloc[0])
        for conv_id, conv_df in df.groupby("Conversation ID"):
            json_path = model_json_dir / f"user{user_id}_{conv_id}.json"
            _, behaviors = _behaviors_to_query(json_path)
            total += len(behaviors)
    return total


def process_user(csv_path: Path, model_json_dir: Path, user_index: int = 0, total_users: int = 0, pbar: tqdm | None = None):
    """Label all conversations for one user, writing one JSON file per conversation."""
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    user_id = int(df["user_id"].iloc[0])
    conversations = list(df.groupby("Conversation ID"))
    total_convs = len(conversations)
    user_prefix = f"[User {user_index}/{total_users} | {csv_path.name}]" if total_users else f"[{csv_path.name}]"

    for conv_num, (conv_id, conv_df) in enumerate(conversations, start=1):
        json_path = model_json_dir / f"user{user_id}_{conv_id}.json"
        existing, behaviors = _behaviors_to_query(json_path)

        if not behaviors:
            status = "cached"
        elif existing is None:
            status = "labeling"
        else:
            status = f"retrying {len(behaviors)}/{len(BEHAVIORS)} behaviors"
        message = f"  {user_prefix} conv {conv_num}/{total_convs}: {conv_id}  ({status})"
        tqdm.write(message) if pbar is not None else print(message, flush=True)

        if not behaviors:
            continue

        is_retry = existing is not None
        labels = dict(existing) if existing else {}
        for behavior in behaviors:
            result = label_conversation(conv_df, behavior)
            if is_retry:
                result["retried"] = True
            labels[behavior] = result
            if pbar is not None:
                pbar.update(1)

        with open(json_path, "w") as f:
            json.dump(labels, f, indent=2)


def _run_batch(submit_batch, model_json_dir: Path):
    """
    Collect every pending (conversation, behavior) pair across all users and
    submit them all as one batch job via the provider's submit_batch(). A
    provider that has to split this into multiple sub-batches (e.g.
    openai_provider, chunking by token budget) reports each sub-batch's
    results as soon as it finishes via the on_chunk callback below, so JSONs
    get written incrementally instead of only once everything is done — a
    crash or interruption partway through a large run doesn't lose the
    results that already came back.

    A conversation is only written once every one of its pending behaviors
    (and every split-part of each) has resolved.
    """
    # pending[i] = (conv_id, conv_df, json_path, existing_labels_or_None, behaviors_to_query)
    pending: list[tuple[str, pd.DataFrame, Path, dict | None, list[str]]] = []
    for csv_path in _csv_paths():
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        user_id = int(df["user_id"].iloc[0])
        for conv_id, conv_df in df.groupby("Conversation ID"):
            json_path = model_json_dir / f"user{user_id}_{conv_id}.json"
            existing, behaviors = _behaviors_to_query(json_path)
            if not behaviors:
                continue
            pending.append((conv_id, conv_df, json_path, existing, behaviors))

    print(f"{len(pending)} conversation(s) to label", flush=True)
    if not pending:
        return

    # custom_id = "{conv_index}__{behavior}__{part_index}"
    all_prompts: dict[str, str] = {}
    group_part_ids: dict[tuple[int, str], list[str]] = {}
    custom_id_to_group: dict[str, tuple[int, str]] = {}
    for conv_index, (_, conv_df, _, _, behaviors) in enumerate(pending):
        for behavior in behaviors:
            prompts = _prompts_for_conv(conv_df, behavior)
            part_ids = [f"{conv_index}__{behavior}__{p}" for p in range(len(prompts))]
            group_part_ids[(conv_index, behavior)] = part_ids
            for cid, prompt in zip(part_ids, prompts):
                all_prompts[cid] = prompt
                custom_id_to_group[cid] = (conv_index, behavior)

    resolved: dict[str, dict] = {}
    written: set[int] = set()

    def _try_write(conv_index: int):
        if conv_index in written:
            return
        conv_id, conv_df, json_path, existing, behaviors = pending[conv_index]
        if not all(
            all(cid in resolved for cid in group_part_ids[(conv_index, b)])
            for b in behaviors
        ):
            return

        is_retry = existing is not None
        labels = dict(existing) if existing else {}
        for behavior in behaviors:
            part_ids = group_part_ids[(conv_index, behavior)]
            result = resolved[part_ids[0]]
            for cid in part_ids[1:]:
                result = _merge_single(result, resolved[cid])
            if is_retry:
                result = dict(result)
                result["retried"] = True
            labels[behavior] = result

        with open(json_path, "w") as f:
            json.dump(labels, f, indent=2)
        written.add(conv_index)

    pbar = tqdm(total=len(all_prompts), desc="Labeling", unit="call")

    def on_chunk(chunk_results: dict[str, dict]):
        resolved.update(chunk_results)
        pbar.update(len(chunk_results))
        affected = {custom_id_to_group[cid][0] for cid in chunk_results}
        for conv_index in affected:
            _try_write(conv_index)
        pbar.set_postfix(written=f"{len(written)}/{len(pending)}")

    submit_batch(MODEL_ID, all_prompts, on_chunk=on_chunk)
    pbar.close()

    # Any conversation not yet written at this point has at least one
    # behavior/part whose call failed — the provider's submit_batch() skips
    # failed custom_ids rather than putting anything in `resolved` for them,
    # so _try_write()'s "every part must be resolved" check would otherwise
    # block that conversation's JSON from EVER being written, silently, even
    # though the run has finished. Default any still-missing part to
    # present=False, error=True (same degradation _safe_call_llm() applies
    # for the synchronous providers) so a failed call costs one JSON write
    # instead of a permanently missing file — error=True keeps it distinct
    # from a genuine negative so --retry-failed re-queries it specifically.
    n_defaulted = 0
    for conv_index in range(len(pending)):
        if conv_index in written:
            continue
        _, _, _, _, behaviors = pending[conv_index]
        for behavior in behaviors:
            for cid in group_part_ids[(conv_index, behavior)]:
                if cid not in resolved:
                    resolved[cid] = {"present": False, "message_numbers": [], "error": True}
                    n_defaulted += 1
        _try_write(conv_index)

    note = f", {n_defaulted} call(s) marked error=True after failing" if n_defaulted else ""
    print(f"Wrote {len(written)}/{len(pending)} JSON file(s){note}", flush=True)


# ── Entry point ───────────────────────────────────────────────────────────────

def _model_dir_name(model_id: str) -> str:
    """Flatten a model ID into a single safe directory name. Parley model IDs
    are namespaced with a literal "/" (e.g. "google/gemini-3.5-flash") — used
    directly as a Path component, JSON_DIR / model_id would silently split on
    that "/" and create *nested* directories instead of one flat directory
    named after the model, breaking the exists()-based cache check against
    whatever's already on disk for that model."""
    return model_id.replace("/", "__")


def _csv_paths() -> list[Path]:
    paths = sorted(CSV_DIR.glob("user_*.csv"))
    if PIDS is not None:
        paths = [p for p in paths if int(p.stem.replace("user_", "")) in PIDS]
    return paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        required=True,
        choices=["anthropic", "openai", "qwen", "parley", "vllm", "dummy"],
        help=(
            "Which llm_labels/data/metadata/providers/<provider>_provider.py "
            "implements the API call. anthropic and openai are batch-only — "
            "they submit one Batch API job for everything pending and block "
            "until it completes (can take hours), which is substantially "
            "cheaper than real-time calls. vllm is also routed through batch "
            "submission (concurrent requests against a local vLLM server — "
            "see llm_serving/serve_qwen.py), which needs that server already "
            "running. qwen/parley/dummy label behavior-by-behavior instead."
        ),
    )
    parser.add_argument(
        "--model",
        required=True,
        help=(
            "Model ID passed to the provider, e.g. claude-sonnet-5 (anthropic), "
            "gpt-5.4-mini (openai), claude-haiku-4-5 (parley). Ignored by --provider qwen."
        ),
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help=(
            "Re-run cached behaviors that are present=False instead of trusting "
            "the cache, since that's also the fallback a failed/unparseable "
            "response leaves. Only the specific False-and-not-yet-retried "
            "behaviors are re-queried and merged back in — already-True labels "
            "are always left untouched."
        ),
    )
    parser.add_argument(
        "--pids",
        type=str,
        default=None,
        help="Comma-separated PIDs to restrict to, e.g. --pids 12,18,27.",
    )
    return parser.parse_args()


def main():
    global PROVIDER, MODEL_ID, call_llm, RETRY_FAILED, PIDS
    args = _parse_args()

    PROVIDER = args.provider
    MODEL_ID = args.model
    provider_module = importlib.import_module(f"{PROVIDER}_provider")
    RETRY_FAILED = args.retry_failed
    if args.pids:
        PIDS = {int(p.strip()) for p in args.pids.split(",") if p.strip()}

    model_json_dir = JSON_DIR / _model_dir_name(MODEL_ID)
    model_json_dir.mkdir(parents=True, exist_ok=True)

    if PROVIDER in BATCH_PROVIDERS:
        _run_batch(provider_module.submit_batch, model_json_dir)
    else:
        call_llm = provider_module.call_llm
        csv_paths = _csv_paths()
        total_users = len(csv_paths)
        total_pending = _count_pending_behaviors(csv_paths, model_json_dir)
        with tqdm(total=total_pending, desc="Labeling", unit="call") as pbar:
            for user_index, csv_path in enumerate(csv_paths, start=1):
                tqdm.write(f"\nUser {user_index}/{total_users}: {csv_path.name}")
                process_user(csv_path, model_json_dir, user_index, total_users, pbar)

    print("\nDone.")


if __name__ == "__main__":
    main()
