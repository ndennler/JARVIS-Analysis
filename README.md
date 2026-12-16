# JARVIS: data and code for the paper

De-identified data and code that reproduce the paper's figures and statistics.

```bash
pip install -r requirements.txt      # Python 3.12
python run_all.py                    # writes output/figures and output/stats (under a minute)
```

Each script in `code/` also runs on its own. `output/` holds the results of the last run.

## What reproduces what

| Paper | Script | Data |
|---|---|---|
| Figure 1, team overview | `code/fig1.py` | `teams.csv`, `team_members.csv`, `ai_trust.csv` |
| Figure 2, cumulative words (plot only) | `code/fig2.py` | `daily_words.csv` |
| Figure 3, engine-architecture choices | `code/fig3.py` | `week1_architecture_messages.csv`, `week1_ai_recommendations.csv`, `generalists_compressor_timeline.csv` |
| Figure 4, messages vs. weekly rating | `code/fig4.py` | `team_weeks.csv` |
| Figure 5, expertise and weekly rating | `code/fig5.py` | `teams.csv`, `team_weeks.csv` |
| Figure 6, AI fluency vs. engineering behaviors | `code/fig6.py` | `conversation_labels_*.csv` |
| Figure S3, engineering-behavior profiles | `code/fig7.py` | `conversation_labels_engineering.csv` |
| Engineering behaviors vs. weekly rating (not in the paper) | `code/fig_engineering_vs_weekly.py` | `conversation_labels_engineering.csv`, `team_weeks.csv` |
| Figure S1, human vs. LLM, AI fluency | `code/figA1.py` | `sample_segments_ai_fluency.csv` |
| Figure S2, human vs. LLM, engineering | `code/figA2.py` | `sample_labels_engineering.csv` |
| Correlations, mixed models, team comparisons | `code/stats_teams.py` | all team and conversation files |
| Kappa and ICC | `code/stats_agreement.py` | `sample_labels_*.csv`, `llm_label_pattern_counts.csv` |

## Data (`data/`)

Teams have pseudonyms; `team_id` is the same in every file. Conversation and segment ids are arbitrary: the two
`conversation_labels_*` files share ids, the sample and segment files have their own. Conversations are those started in the four-week program (5-30
January 2026) while the team was still taking part (n = 818).

| File | One row per | Columns |
|---|---|---|
| `teams.csv` | team | final rank, survey respondents, mean self-rated expertise (1-5) per domain, their mean (`engineering_composite`), AI-tools familiarity |
| `ai_trust.csv` | team | mean trust in AI and number of responses in the entry and exit surveys (the same question, 1-5) and the weekly survey (1-7). Figure 1 shows the mean of the three, with the weekly one rescaled to 1-5 |
| `team_members.csv` | member | discipline and class year |
| `team_weeks.csv` | team-week with a judge rating (19) | judges' mean rating (1-5), messages in conversations started that week, AI cost (USD) |
| `daily_words.csv` | team-day | cumulative words written by the students |
| `conversation_labels_ai_fluency.csv`, `conversation_labels_engineering.csv` | conversation x LLM labeler | team, program week, message count; per behavior, present (0/1) and `_count`, the number of messages it was flagged in |
| `llm_label_pattern_counts.csv` | behavior x pattern of the five models' labels | number of conversations with that pattern. Covers every labeled conversation, including those outside the 818: 945 for AI fluency (day-parts of long conversations counted separately), 645 for engineering (day-parts merged) |
| `sample_labels_engineering.csv`, `sample_labels_ai_fluency.csv` | hand-labeled conversation x rater | 0/1 labels from two human annotators and the five models |
| `sample_segments_ai_fluency.csv` | hand-labeled conversation segment (40) x rater | 0/1 labels from two human annotators and the five models |
| `week1_architecture_messages.csv` | team | week-1 messages discussing each component's architecture |
| `week1_ai_recommendations.csv` | team x decision x option | week-1 AI messages proposing or recommending the option |
| `generalists_compressor_timeline.csv` | message x option | hours since Monday 5 January, noon; who the AI was advising, or that a member wrote it |
| `survey_team_means.csv` | team | weekly-survey means (ease of use and usefulness, 4 items each; trust, 1 item) |
| `survey_reliability.csv` | survey scale | Cronbach's alpha |
| `hardware_tests.csv` | team that tested hardware | date and total cost |

Behaviors are defined in `docs/behavior_definitions.md`. The questions from all four surveys are in `docs/survey_questions.md`.

## What can't be recomputed from this repository

- The raw chats and individual survey responses are not shared because they could identify participants, which is not supported by the IRB. Survey answers are therefore supplied only as team averages, and chats only as de-identified labels and counts, some of them per conversation or per message.
- Figure 2's upper panel (design renders and test photographs) is not included in this repo.

## Labeling code

`llm_labels/` (conversation splitting, LLM labeling, engine-architecture labeling) and `interactive_labeling/` (the hand
labeling interface) show how the labels were made. They need the raw chats, so they can't be run from this repository.
The prompts are in `llm_labels/data/metadata/` (`labeling_utils.py` for AI fluency, `request_type_prompts.py` for the
engineering behaviors). Most examples in the engineering prompts quoted students, so all of them are replaced by
"[example withheld: student message]" there and in `interactive_labeling/behaviors.json`.

## Fonts

Figures use Palatino if it is installed, else a similar serif font. Team names use `code/fonts/P052SC-Roman.otf`, a
small-caps derivative of URW P052 (AGPL with font exception). If Ghostscript is installed, it is used to clean up the
PDFs' embedded fonts.

## License

- **Code:** [MIT License](LICENSE).
- **Data** (everything in `data/`): [Creative Commons Attribution 4.0 International (CC BY 4.0)](data/LICENSE). You may
  share and adapt the data if you give credit; please cite the paper.
- **Font** in `code/fonts/`: keeps its own license (see above).
