"""
Partitions the raw JARVIS chat-messages xlsx into one CSV per user.

The xlsx has one sheet per user ("User <pid>"), plus Summary/Teams Summary
sheets that are skipped. A conversation (Conversation ID) that spans more
than one "day" — where a day runs from 6am to 6am the next day — is split
into multiple parts, suffixed _part1, _part2, ... in chronological order.
Conversations that stay within a single day keep their original Conversation
ID unchanged (no _partN suffix).

A day-boundary crossing with only a short gap either side (e.g. active at
5:59am and 6:02am) is still one continuous session, not two days of usage —
splitting there would be an artifact of the clock, not real user behavior.
GRACE_PERIOD_MINUTES suppresses the split in that case, merging the crossing
back into a single part; only crossings with a real pause become new parts.

Each row is also tagged with user_id and team_id. team_id comes from the xlsx's
"Teams Summary" sheet, matched by team name against a separate name-to-ID CSV.

Rows with one or more file attachments (a "File IDs" cell — comma-separated
if a message has more than one) get a new "File Descriptions" column: each
ID looked up against describe_attachments.py's
llm_labels/data/metadata/attachment_descriptions.csv output and joined back
together in the same order, comma-separated, so a downstream LLM prompt can
see what a student actually attached instead of just an opaque ID (or
nothing at all, previously). An ID with no matching row in that CSV (not
every attachment could be downloaded/described — see describe_attachments.py's
own error/skip accounting) gets the placeholder "[description unavailable]"
rather than silently dropping that attachment from the description.

A conversation (post day-splitting, so a specific "..._partN" counts on its
own) is filtered based on where its first message falls relative to
parameters.py's POST_CHALLENGE_DEADLINE (the day after the JARVIS Challenge
ended):
  - Before the deadline: always kept, regardless of check_conversation_
    relevance.py's verdict (or absence of one) — the challenge-window data
    is trusted as on-topic by construction.
  - On/after the deadline: kept only if check_conversation_relevance.py
    marked it is_valid=True in conversation_validity.csv. This is opt-in-
    to-include, not opt-in-to-exclude, so a part with no row in that CSV at
    all (relevance-checking hasn't seen it yet) is dropped, not kept — the
    intended order of operations is: run this script once, run
    check_conversation_relevance.py against its output, then run this
    script again so post-deadline parts actually get included.
"""

import re
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent.parent
XLSX_PATH = ROOT / "data" / "updated-jarvis-report.xlsx"
OUT_DIR = ROOT / "llm_labels" / "data" / "user_csvs"
TEAM_MAP_CSV = ROOT / "data" / "ID to TEAM Mapping - Sheet1 (2).csv"
ATTACHMENT_DESCRIPTIONS_CSV = ROOT / "llm_labels" / "data" / "metadata" / "attachment_descriptions.csv"
CONVERSATION_VALIDITY_CSV = ROOT / "llm_labels" / "data" / "metadata" / "conversation_validity.csv"

sys.path.insert(0, str(ROOT / "llm_labels"))
from parameters import POST_CHALLENGE_DEADLINE  # noqa: E402

DAY_START_HOUR = 6  # each day-bucket runs from 6:00 to the next day's 6:00
# Standard web/product-analytics session-inactivity threshold — a day-boundary
# crossing with a gap under this is treated as one continuous session.
GRACE_PERIOD_MINUTES = 30

USER_SHEET_RE = re.compile(r"^User\s+(\d+)$")


def normalize_team_name(name: str) -> str:
    """Fold the two data sources' differing team-name spellings (case,
    "&" vs "and", spaces vs hyphens — e.g. "Red & Blue" vs
    "Red-and-Blue") down to one comparable form."""
    name = name.replace("&", "and")
    name = re.sub(r"[\s\-]+", " ", name)
    return name.strip().lower()


def load_team_name_to_id() -> dict[str, int]:
    """Return a dict mapping normalize_team_name(team_name) -> team_id, from
    the survey-side "ID to TEAM Mapping" CSV — the numbering used everywhere
    else in this codebase (surveys, weekly scores, etc.)."""
    team_map = pd.read_csv(TEAM_MAP_CSV).dropna(subset=["team_id", "team_name"])
    return {
        normalize_team_name(row.team_name): int(row.team_id)
        for row in team_map.drop_duplicates(subset=["team_id"]).itertuples()
    }


def load_file_id_to_description() -> dict[str, str]:
    """Return a dict mapping file_id -> description, from
    describe_attachments.py's output. Empty dict (with a warning) if that
    script hasn't been run yet — File Descriptions just comes out all
    placeholders in that case, not a hard failure."""
    if not ATTACHMENT_DESCRIPTIONS_CSV.exists():
        print(f"  Warning: {ATTACHMENT_DESCRIPTIONS_CSV} not found — run describe_attachments.py first "
              "if you want File Descriptions populated. Continuing without it.")
        return {}
    descriptions = pd.read_csv(ATTACHMENT_DESCRIPTIONS_CSV, dtype=str)
    return dict(zip(descriptions["file_id"], descriptions["description"]))


def load_relevant_conversation_ids() -> set[str]:
    """Return the set of conversation_ids check_conversation_relevance.py
    marked is_valid=True. Empty set (with a warning) if that script hasn't
    been run yet — this only affects parts on/after POST_CHALLENGE_DEADLINE
    (see module docstring); pre-deadline parts never consult this set."""
    if not CONVERSATION_VALIDITY_CSV.exists():
        print(f"  Warning: {CONVERSATION_VALIDITY_CSV} not found — run check_conversation_relevance.py first "
              "if you want post-deadline conversations included. Continuing with none included.")
        return set()
    validity = pd.read_csv(CONVERSATION_VALIDITY_CSV, dtype={"conversation_id": str})
    return set(validity.loc[validity["is_valid"] == True, "conversation_id"])  # noqa: E712 (pandas bool column)


_MISSING_DESCRIPTION = "[description unavailable]"

# A message capped at exactly 32,767 characters (Excel's per-cell limit) is
# usually a large data dump pasted into the chat (e.g. a raw simulation
# output table) rather than organic conversation text — dense numeric/
# tabular content like that can tokenize far less efficiently than prose
# under a given model's real tokenizer. One such message measured ~16k
# tokens under tiktoken's cl100k_base approximation (what 02_calculate_
# AI_fluency.py/04_calculate_JARVIS_score.py/06_discover_features.py use to
# decide whether a conversation needs splitting before an API call) but
# ~33k under Qwen's real tokenizer via the local vllm provider — enough on
# its own, even fully isolated as a single-message prompt, to exceed that
# model's 32,768-token context window with no way to split around it
# further. A single 16k-char cap wasn't tight enough on its own, though:
# a conversation with *multiple* independently-capped giant messages can
# still land two of them in the same split chunk — cl100k_base estimates
# that pair as comfortably under budget (dense numeric text compresses
# efficiently under that tokenizer), so the splitter doesn't separate them
# further, but Qwen's real tokenizer counts them close to 1:1 char-to-token
# and blows past 32,768 anyway. Capping lower leaves enough margin that
# even two (or more) maximally-truncated messages compounding in one chunk
# still stay under that ceiling.
MAX_MESSAGE_CHARS = 8_000


def truncate_message(text) -> str:
    text = str(text)
    if len(text) <= MAX_MESSAGE_CHARS:
        return text
    return text[:MAX_MESSAGE_CHARS] + f"\n[... message truncated, {len(text)} characters total]"


def describe_file_ids(file_ids_cell, file_id_to_description: dict[str, str]) -> str:
    """"<id1>, <id2>" -> "[Attached 2 files: 1. <description 1>, 2. <description
    2>]", ready to append directly onto a message's text (see
    02_calculate_AI_fluency.py/04_calculate_JARVIS_score.py's
    format_conversation()) — numbered rather than just comma-joined since
    individual descriptions are full sentences that often contain their own
    commas, which would make plain comma-joining impossible to reliably
    split back apart downstream. NaN/blank cells (the vast majority — most
    messages have no attachment) pass through as "" rather than a spurious
    placeholder."""
    if pd.isna(file_ids_cell) or not str(file_ids_cell).strip():
        return ""
    file_ids = [f.strip() for f in str(file_ids_cell).split(",") if f.strip()]
    descriptions = [file_id_to_description.get(fid, _MISSING_DESCRIPTION) for fid in file_ids]
    noun = "file" if len(descriptions) == 1 else "files"
    numbered = ", ".join(f"{i}. {desc}" for i, desc in enumerate(descriptions, start=1))
    return f"[Attached {len(descriptions)} {noun}: {numbered}]"


def day_bucket(ts: pd.Timestamp) -> pd.Timestamp:
    """Return the 6am timestamp that starts this message's day-bucket."""
    bucket_date = ts.normalize()
    if ts.hour < DAY_START_HOUR:
        bucket_date -= pd.Timedelta(days=1)
    return bucket_date + pd.Timedelta(hours=DAY_START_HOUR)


def split_by_day(conv_df: pd.DataFrame) -> list[pd.DataFrame]:
    """Split one conversation's rows into day-bucketed parts, in chronological
    order, then re-merge any adjacent parts whose boundary crossing has a gap
    under GRACE_PERIOD_MINUTES. A conversation that ends up with no real
    (i.e. non-grace-period) day-boundary crossing returns a single-item list
    (i.e. is left unsplit)."""
    conv_df = conv_df.sort_values("Message #")
    buckets = conv_df["Created At"].apply(day_bucket)
    day_groups = [part for _, part in conv_df.groupby(buckets, sort=True)]

    merged = [day_groups[0]]
    for group in day_groups[1:]:
        gap_minutes = (group["Created At"].iloc[0] - merged[-1]["Created At"].iloc[-1]).total_seconds() / 60
        if gap_minutes <= GRACE_PERIOD_MINUTES:
            merged[-1] = pd.concat([merged[-1], group])
        else:
            merged.append(group)
    return merged


def load_pid_to_team(xl: pd.ExcelFile) -> dict[int, int]:
    """Return a dict mapping PID (int) -> team_id (int), matching the survey /
    "ID to TEAM Mapping" CSV's team_id numbering.

    Membership itself is parsed from the xlsx's own "Teams Summary" sheet
    (Team / Members columns) — the source of truth for who's actually grouped
    together in this conversation export, since the standalone mapping CSV
    disagrees with it for most PIDs and isn't even self-consistent with it.
    Each xlsx team's *name* (now reported directly, not an anonymous group
    number) is matched against the survey-side mapping via
    normalize_team_name() to get the team_id used everywhere else; an xlsx
    team whose name doesn't match any known survey team maps every one of
    its members to None."""
    team_name_to_id = load_team_name_to_id()
    teams_summary = pd.read_excel(xl, sheet_name="Teams Summary")
    pid_to_team: dict[int, int | None] = {}
    for _, row in teams_summary.iterrows():
        survey_team = team_name_to_id.get(normalize_team_name(str(row["Team"])))
        if survey_team is None:
            print(f"  Note: xlsx team {row['Team']!r} has no matching survey team_id")
        for member in row["Members"].split(","):
            pid = int(re.search(r"\d+", member).group())
            pid_to_team[pid] = survey_team
    return pid_to_team


def partition_user(
    df: pd.DataFrame, pid: int, team_id: int | None, relevant_conversation_ids: set[str],
) -> tuple[pd.DataFrame | None, int, int]:
    """Returns (out_df, n_parts_total, n_excluded) — n_parts_total counts
    every day-split part BEFORE filtering, so "extra parts from
    day-splitting" stays a measurement of day-splitting alone, independent
    of how many parts the relevance filter happens to remove afterward.
    out_df is None if every one of this user's conversations got filtered
    out (an empty CSV would be pointless and would break every downstream
    script's "if df.empty: skip" check anyway)."""
    rows = []
    n_parts_total = 0
    n_excluded = 0
    for conv_id, conv_df in df.groupby("Conversation ID", sort=False):
        parts = split_by_day(conv_df)
        for i, part in enumerate(parts, start=1):
            n_parts_total += 1
            part = part.copy()
            part["Conversation ID"] = conv_id if len(parts) == 1 else f"{conv_id}_part{i}"
            part_start = part["Created At"].iloc[0]
            if part_start >= POST_CHALLENGE_DEADLINE and part["Conversation ID"].iloc[0] not in relevant_conversation_ids:
                n_excluded += 1
                continue
            # Recompute Conversation Start: only the first row (by Message #) of
            # this part carries a value, matching the source file's convention —
            # a later part's first message wasn't the original conversation's
            # first message, so its Conversation Start was blank in the source.
            part["Conversation Start"] = pd.NaT
            part.iloc[0, part.columns.get_loc("Conversation Start")] = part["Created At"].iloc[0]
            rows.append(part)
    if not rows:
        return None, n_parts_total, n_excluded
    out_df = pd.concat(rows, ignore_index=True)
    out_df.insert(0, "user_id", pid)
    out_df.insert(1, "team_id", team_id)
    return out_df, n_parts_total, n_excluded


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    xl = pd.ExcelFile(XLSX_PATH)
    pid_to_team = load_pid_to_team(xl)
    file_id_to_description = load_file_id_to_description()
    relevant_conversation_ids = load_relevant_conversation_ids()
    print(f"Keeping all conversation parts before {POST_CHALLENGE_DEADLINE:%Y-%m-%d}; "
          f"on/after that date, keeping only the {len(relevant_conversation_ids)} part(s) "
          "confirmed relevant by check_conversation_relevance.py")

    user_sheets = [s for s in xl.sheet_names if USER_SHEET_RE.match(s)]
    print(f"Found {len(user_sheets)} user sheets (of {len(xl.sheet_names)} total)")

    total_excluded = 0
    for sheet in user_sheets:
        pid = int(USER_SHEET_RE.match(sheet).group(1))
        df = pd.read_excel(xl, sheet_name=sheet)
        if df.empty:
            print(f"  user_{pid}: no data, skipping")
            continue

        df["Message"] = df["Message"].apply(truncate_message)
        df["File Descriptions"] = df["File IDs"].apply(lambda cell: describe_file_ids(cell, file_id_to_description))

        if pid not in pid_to_team:
            print(f"  Warning: user_{pid} not found in the xlsx's Teams Summary sheet")
        team_id = pid_to_team.get(pid)
        if pid in pid_to_team and team_id is None:
            print(f"  Note: user_{pid} is in a conversation group with no mapped survey team_id")

        n_before = df["Conversation ID"].nunique()
        out_df, n_parts_total, n_excluded = partition_user(df, pid, team_id, relevant_conversation_ids)
        total_excluded += n_excluded
        split_count = n_parts_total - n_before  # day-splitting alone, independent of filtering

        out_path = OUT_DIR / f"user_{pid}.csv"
        if out_df is None:
            print(f"  user_{pid}: all {n_excluded} conversation part(s) excluded as post-deadline and not confirmed relevant — no CSV written")
            out_path.unlink(missing_ok=True)  # a stale CSV from before filtering existed would otherwise linger
            continue

        n_after = out_df["Conversation ID"].nunique()
        out_df.to_csv(out_path, index=False)
        notes = []
        if split_count:
            notes.append(f"{split_count} extra part(s) from day-splitting")
        if n_excluded:
            notes.append(f"{n_excluded} part(s) excluded as post-deadline and not confirmed relevant")
        note = f" ({', '.join(notes)})" if notes else ""
        print(f"  user_{pid}: {len(out_df)} messages, {n_before} -> {n_after} conversations{note}")

    print(f"\n{total_excluded} conversation part(s) excluded in total as post-deadline and not confirmed relevant")


if __name__ == "__main__":
    main()
