"""
Compiles the per-conversation JSON label files a 04_calculate_JARVIS_score.py
run produced for one model (llm_labels/data/json_labels_request_type/<model>/)
into a single date-stamped CSV in llm_labels/data/outputs/. Safe to re-run —
it always rebuilds from whatever JSON files are on disk right now.

Structural mirror of 03_compile_ai_fluency_labels.py, pointed at
REQUEST_TYPE_PROMPTS instead of BEHAVIOR_PROMPTS, with one addition: for each
category, besides the boolean present/absent column and the semicolon-joined
message_numbers column, also writes a "<category>_count" column — the number
of occurrences (len(message_numbers)). NOTE: PROMPT_TEMPLATE instructs the
model to list at most the first 10 message numbers per category, so
message_numbers (and therefore count) is a hard cap at 10 — a count of
exactly 10 may mean "10 or more", not necessarily exactly 10.
"""

from pathlib import Path
from datetime import date
import argparse
import json
import sys
import pandas as pd

ROOT = Path(__file__).parent.parent
METADATA_DIR = ROOT / "llm_labels" / "data" / "metadata"
sys.path.insert(0, str(METADATA_DIR))
from request_type_prompts import REQUEST_TYPE_PROMPTS

CSV_DIR = ROOT / "llm_labels" / "data" / "user_csvs"
JSON_DIR = ROOT / "llm_labels" / "data" / "json_labels_request_type"
OUT_DIR = ROOT / "llm_labels" / "data" / "outputs"

CATEGORIES: list[str] = list(REQUEST_TYPE_PROMPTS.keys())


def _model_dir_name(model_id: str) -> str:
    """Matches 04_calculate_JARVIS_score.py's flattening of "/"-containing
    model IDs (e.g. Parley's "google/gemini-3.5-flash") into a flat directory name."""
    return model_id.replace("/", "__")


def build_conv_index() -> dict[tuple[int, str], pd.DataFrame]:
    """Return a dict mapping (user_id, conversation_id) -> that conversation's
    rows, from every partitioned user CSV (see 01_partition_conversations.py)."""
    index: dict[tuple[int, str], pd.DataFrame] = {}
    for csv_path in sorted(CSV_DIR.glob("user_*.csv")):
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        user_id = int(csv_path.stem.replace("user_", ""))
        for conv_id, conv_df in df.groupby("Conversation ID"):
            index[(user_id, conv_id)] = conv_df
    return index


def parse_json_filename(fname: str) -> tuple[int, str]:
    """'user1_CONVERSATION-ID.json' -> (1, 'CONVERSATION-ID')"""
    stem = fname.replace(".json", "")
    prefix, conv_id = stem.split("_", 1)
    user_id = int(prefix.replace("user", ""))
    return user_id, conv_id


def build_row(user_id: int, conv_id: str, conv_df: pd.DataFrame, labels: dict) -> dict:
    group_id = conv_df["team_id"].iloc[0]
    row = {
        "conversation_id": conv_id,
        "user_id": user_id,
        "group_id": int(group_id) if pd.notna(group_id) else None,
        "conversation_start": conv_df["Conversation Start"].iloc[0],
        "message_count": len(conv_df),
    }
    for category in CATEGORIES:
        result = labels.get(category, {"present": False, "message_numbers": []})
        message_numbers = result.get("message_numbers", [])
        row[category] = result.get("present", False)
        row[f"{category}_count"] = len(message_numbers)
        row[f"{category}_message_nums"] = ";".join(str(n) for n in message_numbers)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="Model ID whose JSON labels to compile, e.g. gpt-5.6-luna (same string passed to 04_calculate_JARVIS_score.py --model).",
    )
    args = parser.parse_args()

    model_json_dir = JSON_DIR / _model_dir_name(args.model)
    if not model_json_dir.exists():
        raise SystemExit(f"No JSON labels found at {model_json_dir}")

    conv_index = build_conv_index()
    json_files = sorted(model_json_dir.glob("*.json"))
    print(f"Found {len(json_files)} JSON files in {model_json_dir}")

    bad_parse = 0
    missing_conv = 0
    rows: list[dict] = []

    for json_path in json_files:
        user_id, conv_id = parse_json_filename(json_path.name)

        try:
            labels = json.loads(json_path.read_text())
        except json.JSONDecodeError as e:
            print(f"  Bad JSON ({json_path.name}): {e}")
            bad_parse += 1
            continue

        conv_df = conv_index.get((user_id, conv_id))
        if conv_df is None:
            print(f"  Missing CSV data for {json_path.name}")
            missing_conv += 1
            continue

        rows.append(build_row(user_id, conv_id, conv_df, labels))

    print(f"Bad JSON files:   {bad_parse}")
    print(f"Missing CSV data: {missing_conv}")

    if not rows:
        print("No rows to write.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    combined = pd.DataFrame(rows).sort_values(["user_id", "conversation_start"]).reset_index(drop=True)
    out_name = f"jarvis_score_labels_{_model_dir_name(args.model)}_{date.today():%Y-%m-%d}.csv"
    out_path = OUT_DIR / out_name
    combined.to_csv(out_path, index=False)
    print(f"\nWrote {len(combined)} rows → {out_path}")


if __name__ == "__main__":
    main()
