"""
For each partitioned user CSV (see 01_partition_conversations.py), sends each
conversation to an LLM and writes one JSON label file per conversation to
llm_labels/data/json_labels_request_type/<model>/ — one entry per request-
type category (see data/metadata/request_type_prompts.py), same
{present, message_numbers} shape as 02_calculate_AI_fluency.py's behavior
labels, and same one-call-per-category design (see that file's docstring for
why: per-category calls are more reliable than one call judging everything
at once, and they let --retry-failed re-query just the categories that came
back suspect instead of the whole conversation).

This script is a structural mirror of 02_calculate_AI_fluency.py — same
--provider/--model/--retry-failed/--pids flags, same batch-vs-sync provider
split, same caching/retry semantics — pointed at REQUEST_TYPE_PROMPTS
instead of BEHAVIOR_PROMPTS. See that file for detailed comments on any
piece of logic that isn't re-explained here.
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
from request_type_prompts import REQUEST_TYPE_PROMPTS, PROMPT_TEMPLATE

# ── Configuration ─────────────────────────────────────────────────────────────

CSV_DIR = ROOT / "llm_labels" / "data" / "user_csvs"
JSON_DIR = ROOT / "llm_labels" / "data" / "json_labels_request_type"

MAX_PROMPT_TOKENS = 272_000  # cloud API full-prompt limit
# qwen's context window is much smaller than the cloud APIs', so its limit is
# on conversation text length directly rather than full-prompt length.
LOCAL_PROVIDERS = {"qwen"}
LOCAL_MAX_CONV_TOKENS = 3_000

# vLLM's context window is server-configured (see llm_serving/serve_qwen.py's
# --max-model-len, default 32768) and enforced server-side — see
# 02_calculate_AI_fluency.py's identical constant for the full explanation.
VLLM_MAX_PROMPT_TOKENS = int(os.environ.get("VLLM_MAX_PROMPT_TOKENS", 28_000))

# Providers routed through submit_batch() instead of a per-call call_llm()
# loop. anthropic/openai only support batch submission at all; vllm supports
# both (see data/metadata/providers/vllm_provider.py) but is routed through
# here anyway since submit_batch()'s concurrency is the whole point of
# running a local vLLM server — a one-at-a-time call_llm() loop against it
# gets none of that server's --max-num-seqs throughput.
BATCH_PROVIDERS = {"anthropic", "openai", "vllm"}

CATEGORIES: list[str] = list(REQUEST_TYPE_PROMPTS.keys())
_enc = tiktoken.get_encoding("cl100k_base")

# ── Globals set by main() from argv ─────────────────────────────────────────────
PROVIDER: str = ""
MODEL_ID: str = ""
call_llm = None  # provider_module.call_llm

# --retry-failed: cached categories with "present": False are re-queried, since
# that's the fallback a failed/unparseable response leaves — True labels are
# always genuine and left untouched.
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


def create_prompt(conversation_text: str, category: str) -> str:
    """Build the prompt asking the LLM to classify a single request-type category."""
    return PROMPT_TEMPLATE.format(
        behavior_description=REQUEST_TYPE_PROMPTS[category],
        conversation_text=conversation_text,
    )


def _merge_single(a: dict, b: dict) -> dict:
    """OR two single-category results: present if either half is present,
    evidence combined."""
    return {
        "present": a["present"] or b["present"],
        "message_numbers": sorted(set(a["message_numbers"]) | set(b["message_numbers"])),
    }


def _over_token_limit(conv_df: pd.DataFrame, category: str) -> bool:
    """True if this conversation chunk needs to be split before calling the LLM."""
    if PROVIDER in LOCAL_PROVIDERS:
        return len(_enc.encode(format_conversation(conv_df))) > LOCAL_MAX_CONV_TOKENS
    prompt_limit = VLLM_MAX_PROMPT_TOKENS if PROVIDER == "vllm" else MAX_PROMPT_TOKENS
    return len(_enc.encode(create_prompt(format_conversation(conv_df), category))) > prompt_limit


def label_conversation(conv_df: pd.DataFrame, category: str) -> dict:
    """
    Classify a single category on a single conversation via the LLM. If the
    conversation exceeds the token limit, splits it in half and ORs results.

    Returns {"present": bool, "message_numbers": list[int]}.
    """
    if _over_token_limit(conv_df, category) and len(conv_df) > 1:
        mid = len(conv_df) // 2
        return _merge_single(
            label_conversation(conv_df.iloc[:mid], category),
            label_conversation(conv_df.iloc[mid:], category),
        )
    prompt = create_prompt(format_conversation(conv_df), category)
    return _safe_call_llm(prompt, category)


def _safe_call_llm(prompt: str, category: str) -> dict:
    """call_llm(), but a parse failure or malformed response degrades to
    present=False instead of crashing the whole run (see
    02_calculate_AI_fluency.py's _safe_call_llm for why this lives here rather
    than in each provider file)."""
    try:
        result = call_llm(MODEL_ID, prompt)
        if "present" not in result or "message_numbers" not in result:
            raise ValueError(f"missing expected keys: {result!r}")
        return result
    except (ValueError, KeyError, TypeError) as e:
        print(f"  Warning: call failed for category={category} ({e!r}) — treating as present=False", flush=True)
        return {"present": False, "message_numbers": []}


def _prompts_for_conv(conv_df: pd.DataFrame, category: str) -> list[str]:
    """Batch-mode counterpart to label_conversation(): instead of calling the
    LLM immediately, returns the flat list of prompts a (conversation,
    category) pair needs (more than one if it had to be split for the token
    limit), for the caller to submit as part of one big batch and merge
    results from later."""
    if _over_token_limit(conv_df, category) and len(conv_df) > 1:
        mid = len(conv_df) // 2
        return _prompts_for_conv(conv_df.iloc[:mid], category) + _prompts_for_conv(conv_df.iloc[mid:], category)
    return [create_prompt(format_conversation(conv_df), category)]


def _pending_retry_categories(labels: dict[str, dict]) -> list[str]:
    """Categories worth re-querying: present=False and not already stamped
    "retried" by an earlier --retry-failed pass."""
    return [
        c for c in CATEGORIES
        if not labels.get(c, {}).get("present") and not labels.get(c, {}).get("retried")
    ]


def _categories_to_query(json_path: Path) -> tuple[dict | None, list[str]]:
    """Return (existing_labels_or_None, categories_needing_a_call). Same
    semantics as 02_calculate_AI_fluency.py's _behaviors_to_query — including
    always querying any category missing from the cached labels entirely
    (e.g. one added to CATEGORIES after this conversation was first
    labeled), regardless of --retry-failed, since that's a gap that was
    never queried at all, not a retry. _pending_retry_categories already
    covers missing categories too when --retry-failed is set (it treats an
    absent key the same as present=False), so no separate merge is needed
    there."""
    if not json_path.exists():
        return None, list(CATEGORIES)
    with open(json_path) as f:
        existing = json.load(f)
    if not RETRY_FAILED:
        return existing, [c for c in CATEGORIES if c not in existing]
    return existing, _pending_retry_categories(existing)


def _count_pending_categories(csv_paths: list[Path], model_json_dir: Path) -> int:
    """Total (conversation, category) units of work across every user CSV —
    used to size the progress bar for the synchronous (non-batch) providers.
    See 02_calculate_AI_fluency.py's _count_pending_behaviors for why this is a
    good-enough approximation rather than an exact call count."""
    total = 0
    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        user_id = int(df["user_id"].iloc[0])
        for conv_id, conv_df in df.groupby("Conversation ID"):
            json_path = model_json_dir / f"user{user_id}_{conv_id}.json"
            _, categories = _categories_to_query(json_path)
            total += len(categories)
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
        existing, categories = _categories_to_query(json_path)

        if not categories:
            status = "cached"
        elif existing is None:
            status = "labeling"
        else:
            status = f"retrying {len(categories)}/{len(CATEGORIES)} categories"
        message = f"  {user_prefix} conv {conv_num}/{total_convs}: {conv_id}  ({status})"
        tqdm.write(message) if pbar is not None else print(message, flush=True)

        if not categories:
            continue

        is_retry = existing is not None
        labels = dict(existing) if existing else {}
        for category in categories:
            result = label_conversation(conv_df, category)
            if is_retry:
                result["retried"] = True
            labels[category] = result
            if pbar is not None:
                pbar.update(1)

        with open(json_path, "w") as f:
            json.dump(labels, f, indent=2)


def _run_batch(submit_batch, model_json_dir: Path):
    """Collect every pending (conversation, category) pair across all users
    and submit them all as one batch job. See 02_calculate_AI_fluency.py's
    _run_batch for the full explanation of incremental on_chunk writing and
    multi-part conversation handling — identical logic here, just keyed by
    category instead of behavior."""
    # pending[i] = (conv_id, conv_df, json_path, existing_labels_or_None, categories_to_query)
    pending: list[tuple[str, pd.DataFrame, Path, dict | None, list[str]]] = []
    for csv_path in _csv_paths():
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        user_id = int(df["user_id"].iloc[0])
        for conv_id, conv_df in df.groupby("Conversation ID"):
            json_path = model_json_dir / f"user{user_id}_{conv_id}.json"
            existing, categories = _categories_to_query(json_path)
            if not categories:
                continue
            pending.append((conv_id, conv_df, json_path, existing, categories))

    print(f"{len(pending)} conversation(s) to label", flush=True)
    if not pending:
        return

    # custom_id = "{conv_index}__{category}__{part_index}"
    all_prompts: dict[str, str] = {}
    group_part_ids: dict[tuple[int, str], list[str]] = {}
    custom_id_to_group: dict[str, tuple[int, str]] = {}
    for conv_index, (_, conv_df, _, _, categories) in enumerate(pending):
        for category in categories:
            prompts = _prompts_for_conv(conv_df, category)
            part_ids = [f"{conv_index}__{category}__{p}" for p in range(len(prompts))]
            group_part_ids[(conv_index, category)] = part_ids
            for cid, prompt in zip(part_ids, prompts):
                all_prompts[cid] = prompt
                custom_id_to_group[cid] = (conv_index, category)

    resolved: dict[str, dict] = {}
    written: set[int] = set()

    def _try_write(conv_index: int):
        if conv_index in written:
            return
        conv_id, conv_df, json_path, existing, categories = pending[conv_index]
        if not all(
            all(cid in resolved for cid in group_part_ids[(conv_index, c)])
            for c in categories
        ):
            return

        is_retry = existing is not None
        labels = dict(existing) if existing else {}
        for category in categories:
            part_ids = group_part_ids[(conv_index, category)]
            result = resolved[part_ids[0]]
            for cid in part_ids[1:]:
                result = _merge_single(result, resolved[cid])
            if is_retry:
                result = dict(result)
                result["retried"] = True
            labels[category] = result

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
    # category/part whose call failed — the provider's submit_batch() skips
    # failed custom_ids rather than putting anything in `resolved` for them,
    # so _try_write()'s "every part must be resolved" check would otherwise
    # block that conversation's JSON from EVER being written, silently, even
    # though the run has finished. Default any still-missing part to
    # present=False (same degradation _safe_call_llm() already applies for
    # the synchronous providers) so a failed call costs one false negative
    # instead of a permanently missing file.
    n_defaulted = 0
    for conv_index in range(len(pending)):
        if conv_index in written:
            continue
        _, _, _, _, categories = pending[conv_index]
        for category in categories:
            for cid in group_part_ids[(conv_index, category)]:
                if cid not in resolved:
                    resolved[cid] = {"present": False, "message_numbers": []}
                    n_defaulted += 1
        _try_write(conv_index)

    note = f", {n_defaulted} call(s) defaulted to present=False after failing" if n_defaulted else ""
    print(f"Wrote {len(written)}/{len(pending)} JSON file(s){note}", flush=True)


# ── Entry point ───────────────────────────────────────────────────────────────

def _model_dir_name(model_id: str) -> str:
    """Flatten a model ID into a single safe directory name (see
    02_calculate_AI_fluency.py's _model_dir_name for why this matters for
    Parley's "/"-namespaced model IDs)."""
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
        help="Which llm_labels/data/metadata/providers/<provider>_provider.py implements the API call.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model ID passed to the provider, e.g. claude-sonnet-5 (anthropic), gpt-5.4-mini (openai). "
             "Ignored by --provider qwen. For --provider vllm, needs llm_serving/serve_qwen.py already "
             "running (see that script's --help) and should match whatever --model it was launched with.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Re-run cached categories that are present=False instead of trusting the cache.",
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
        total_pending = _count_pending_categories(csv_paths, model_json_dir)
        with tqdm(total=total_pending, desc="Labeling", unit="call") as pbar:
            for user_index, csv_path in enumerate(csv_paths, start=1):
                tqdm.write(f"\nUser {user_index}/{total_users}: {csv_path.name}")
                process_user(csv_path, model_json_dir, user_index, total_users, pbar)

    print("\nDone.")


if __name__ == "__main__":
    main()
