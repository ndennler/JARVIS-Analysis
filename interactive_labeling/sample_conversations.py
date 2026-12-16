"""
Randomly samples SAMPLES_PER_WEEK conversations from each week of the JARVIS
Challenge (weeks 1-4) and copies them into this folder, so that
labeling_app.py can run on its own without the rest of the pipeline.

Conversations come from 01_partition_conversations.py's per-user CSVs
(llm_labels/data/user_csvs/), so a sampled ID is the same day-split
conversation ID (including any "_partN" suffix) the LLM labels in
generated_metrics/jarvis_metric/ are keyed by — human and LLM labels can be
joined directly on conversation_id.

A conversation's week is the program week of its first message, using the
same anchor as parameters.py:
    week = ((timestamp - PROGRAM_START).days // 7) + 1

Only conversations with MIN_MESSAGES to MAX_MESSAGES messages (user and
assistant combined) are eligible: 2-message conversations are a single
question and answer with little to label, and very long ones are
impractical to read in full for every behavior.

Writes:
  - conversations/<conversation_id>.csv   one file per sampled conversation,
                                          the raw rows copied unchanged from
                                          its user CSV
  - sampled_conversations.csv             manifest: one row per sample
  - behaviors.json                        the engineering-behavior definitions
                                          (request_type_prompts.py), in order

Refuses to overwrite an existing sample (which would orphan any labels
already made against it) unless --force is given.

Usage:
    python3 sample_conversations.py
    python3 sample_conversations.py --seed 7 --force
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent
CSV_DIR = ROOT / "llm_labels" / "data" / "user_csvs"
sys.path.insert(0, str(ROOT / "llm_labels"))
sys.path.insert(0, str(ROOT / "llm_labels" / "data" / "metadata"))
from parameters import PROGRAM_START  # noqa: E402
from request_type_prompts import REQUEST_TYPE_PROMPTS  # noqa: E402

CONVERSATIONS_DIR = HERE / "conversations"
MANIFEST_CSV = HERE / "sampled_conversations.csv"
BEHAVIORS_JSON = HERE / "behaviors.json"

WEEKS = [1, 2, 3, 4]
SAMPLES_PER_WEEK = 10
MIN_MESSAGES = 3
MAX_MESSAGES = 40
DEFAULT_SEED = 42


def load_conversations() -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in sorted(CSV_DIR.glob("user_*.csv"))], ignore_index=True)
    df["Created At"] = pd.to_datetime(df["Created At"])
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per conversation: who, when, which week, how long."""
    summary = df.groupby("Conversation ID").agg(
        user_id=("user_id", "first"),
        team_id=("team_id", "first"),
        conversation_start=("Created At", "min"),
        message_count=("Message #", "size"),
        user_message_count=("Model/Sender", lambda s: (s.str.upper() == "USER").sum()),
    ).reset_index().rename(columns={"Conversation ID": "conversation_id"})
    summary["week"] = (summary["conversation_start"] - PROGRAM_START).dt.days // 7 + 1
    return summary


def behavior_title(description: str) -> str:
    """"## BEHAVIOR TO DETECT: Asks Clarification Questions" -> "Asks Clarification Questions"."""
    first_line = description.strip().splitlines()[0]
    return first_line.split(":", 1)[1].strip() if ":" in first_line else first_line.lstrip("# ").strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force", action="store_true", help="Replace an existing sample.")
    args = parser.parse_args()

    if MANIFEST_CSV.exists() and not args.force:
        sys.exit(f"{MANIFEST_CSV.name} already exists — pass --force to resample (labels made against the old sample won't match).")

    df = load_conversations()
    summary = summarize(df)
    summary = summary[summary["user_message_count"] > 0]
    summary = summary[summary["message_count"].between(MIN_MESSAGES, MAX_MESSAGES)]

    sampled = []
    for week in WEEKS:
        pool = summary[summary["week"] == week]
        if len(pool) < SAMPLES_PER_WEEK:
            sys.exit(f"Week {week} has only {len(pool)} conversations (need {SAMPLES_PER_WEEK}).")
        sampled.append(pool.sample(n=SAMPLES_PER_WEEK, random_state=args.seed + week))
        print(f"Week {week}: sampled {SAMPLES_PER_WEEK} of {len(pool)} eligible conversations "
              f"({MIN_MESSAGES}-{MAX_MESSAGES} messages)")
    manifest = pd.concat(sampled).sort_values(["week", "conversation_start"]).reset_index(drop=True)
    manifest.insert(0, "order", range(1, len(manifest) + 1))

    if CONVERSATIONS_DIR.exists():
        shutil.rmtree(CONVERSATIONS_DIR)
    CONVERSATIONS_DIR.mkdir()
    for conv_id in manifest["conversation_id"]:
        rows = df[df["Conversation ID"] == conv_id].sort_values("Message #").copy()
        rows["Created At"] = rows["Created At"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
        rows.to_csv(CONVERSATIONS_DIR / f"{conv_id}.csv", index=False)

    manifest["conversation_start"] = manifest["conversation_start"].dt.strftime("%Y-%m-%d %H:%M:%S")
    manifest.to_csv(MANIFEST_CSV, index=False)

    behaviors = [
        {"key": key, "title": behavior_title(description), "description": description.strip()}
        for key, description in REQUEST_TYPE_PROMPTS.items()
    ]
    BEHAVIORS_JSON.write_text(json.dumps(behaviors, indent=2))

    print(f"Wrote {len(manifest)} conversations to {CONVERSATIONS_DIR.relative_to(ROOT)}/, "
          f"{MANIFEST_CSV.name}, and {len(behaviors)} behaviors to {BEHAVIORS_JSON.name} (seed {args.seed})")


if __name__ == "__main__":
    main()
