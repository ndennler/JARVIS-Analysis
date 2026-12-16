# Engineering-behavior hand labeling

Label 40 sampled conversations (10 per challenge week) for the 17 engineering
behaviors in `llm_labels/data/metadata/request_type_prompts.py`, one behavior
at a time, highlighting the text that shows each behavior.

## Run

```bash
python3 labeling_app.py          # then open http://localhost:8765
```

To compare against the LLM labels, start it with `--show-model-labels`. The
sidebar then shows, for the current behavior and conversation, whether each model
in `generated_metrics/jarvis_metric/` marked it present and in which messages
(click a message number to jump to it). Above the models it also lists every
other annotator's label (Present, Absent or Not labeled) and the messages they
highlighted, read from `labels/<name>_state.json` on each page load. This is off
by default so neither biases fresh hand labels.

Uses only the Python standard library. Enter your name. It is used in the
output file names, and you can resume later under the same name.

## Using it

- **Progress** page: overall count (out of 17 × 40 = 680), per-behavior progress,
  and a behavior × conversation grid. Click any row or cell to jump there.
- **Labeling** page: pick a behavior; its definition, examples and non-examples
  are shown in the sidebar. For each conversation:
  - Select text in a **user** message and click **Highlight** (or press `E`).
    Highlighting marks the behavior Present. A selection can span several messages.
  - `P` Present, `A` Absent (press twice to clear existing highlights), `U` clear the decision.
  - `→` / `←` next / previous conversation, `N` next unlabeled conversation.
  - Long assistant replies are collapsed. Click "Show full reply" to expand one.

Each change is saved to disk immediately (see the status in the top bar).

## Outputs

- `output/human_labels_engineering_<name>_<date>.csv`: `conversation_id` plus one
  True/False column per behavior, the same shape as
  `generated_metrics/human_labels/human_labels_NAME_DATE.csv`. A cell not yet
  labeled is left blank.
- `output/human_labels_engineering_<name>_<date>_evidence.csv`: one row per
  highlighted passage: `conversation_id, behavior, message_number, char_start,
  char_end, selected_text`. The offsets index into that message's `Message` text in
  `conversations/<conversation_id>.csv`.
- `labels/<name>_state.json`: the source of truth. The CSVs are regenerated from it
  on every save, and older-dated CSVs for the same name are replaced.

## The sample

`sample_conversations.py` built the sample from `llm_labels/data/user_csvs/` (seed 42).
It picked 10 conversations at random from each program week 1–4, where the week is
that of the conversation's first message (anchored at `PROGRAM_START` = 2026-01-05,
as in `parameters.py`). Only conversations with 3–40 messages were eligible:
2-message exchanges were skipped, and so were very long conversations. It wrote:

- `conversations/`: one CSV per sampled conversation, with its raw rows copied.
- `sampled_conversations.csv`: the manifest (order, IDs, user, team, week, size).
- `behaviors.json`: the behavior definitions shown in the interface.

Conversation IDs are the same day-split IDs (including `_partN`) as the LLM labels
in `generated_metrics/jarvis_metric/`, so you can join on `conversation_id` directly.
Re-sampling requires `--force`, and labels made against the old sample would no
longer line up.
