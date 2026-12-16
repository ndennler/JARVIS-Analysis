"""Loads the CSVs in data/ and derives the per-conversation and per-team measures used by every figure and test."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGURES = ROOT / "output" / "figures"
STATS = ROOT / "output" / "stats"

MODELS = ["claude-sonnet-4.5", "claude-sonnet-5", "gemma-4-26b", "gpt-5.6-luna", "qwen3.5-35b"]
ANNOTATORS = ["annotator_1", "annotator_2"]
TEAM_ORDER = [1, 3, 6, 5, 4, 2]  # final placement, 1st to 6th
OUTCOME = "judge_score"          # judges' mean weekly rating, 1-5

FLUENCY_LABELS = {
    "iterate_refine": "Builds on Previous Exchanges",
    "clarify_goal": "Clarifies Goal",
    "provide_examples": "Provides Examples",
    "specify_format": "Specifies Format",
    "set_interaction_terms": "Tells AI How to Interact",
    "tone_style": "Communicates Tone/Style",
    "identify_missing_context": "Flags Missing Context",
    "define_audience": "Defines Audience",
    "question_reasoning": "Questions AI's Reasoning",
    "consult_ai": "Consults AI on Approach",
    "check_facts": "Checks Facts",
}
FLUENCY = list(FLUENCY_LABELS)

# The 17 engineering behaviors, by subscale.
SUBSCALES = {
    "general_questions": ["clarification", "troubleshooting_question", "definition_request"],
    "requirements_interpretation": ["rule_interpretation_question", "requirement_clarification"],
    "coding_assistance": ["code_generation_request", "code_modification_request", "software_capability_question"],
    "analysis_and_modeling": ["calculation_request", "parameter_estimation_request",
                              "result_interpretation_question", "modeling_question", "product_specification_query"],
    "design_decisions": ["component_selection_request", "design_trade_off_question", "design_constraint_question",
                         "design_strategy_question"],
}
ENGINEERING = ["clarification", "troubleshooting_question", "definition_request", "rule_interpretation_question",
               "requirement_clarification",
               "code_generation_request", "code_modification_request", "software_capability_question",
               "calculation_request", "parameter_estimation_request", "result_interpretation_question",
               "modeling_question", "product_specification_query", "component_selection_request",
               "design_trade_off_question", "design_constraint_question", "design_strategy_question"]


def teams() -> pd.DataFrame:
    """One row per team in final placement order, with its mean weekly judge score."""
    t = pd.read_csv(DATA / "teams.csv")
    mean = team_weeks().groupby("team_id")[OUTCOME].mean().rename("mean_judge_score")
    return t.merge(mean, on="team_id").sort_values("final_rank").reset_index(drop=True)


def team_weeks() -> pd.DataFrame:
    return pd.read_csv(DATA / "team_weeks.csv")


def _conversations(name: str, behaviors: list[str]) -> pd.DataFrame:
    """One row per conversation: each behavior's 0/1 label and its number of flagged messages, averaged over the
    five models, and two rates per message: score_per_message (behaviors present / messages) and
    behaviors_per_message (flagged occurrences / messages)."""
    d = pd.read_csv(DATA / f"conversation_labels_{name}.csv")
    counts = [f"{b}_count" for b in behaviors]
    g = d.groupby("conversation")
    assert (g["model"].nunique() == len(MODELS)).all()
    c = g[["team_id", "week", "message_count"]].first().join(g[behaviors + counts].sum() / len(MODELS)).reset_index()
    c["total_score"] = c[behaviors].sum(axis=1)
    c["score_per_message"] = c["total_score"] / c["message_count"]
    c["behaviors_per_message"] = c[counts].sum(axis=1) / c["message_count"]
    return c


def fluency() -> pd.DataFrame:
    return _conversations("ai_fluency", FLUENCY)


def engineering() -> pd.DataFrame:
    """As fluency(), plus each subscale's two rates per message."""
    c = _conversations("engineering", ENGINEERING)
    for s, cols in SUBSCALES.items():
        c[f"{s}_per_message"] = c[cols].sum(axis=1) / c["message_count"]
        c[f"{s}_behaviors_per_message"] = c[[f"{b}_count" for b in cols]].sum(axis=1) / c["message_count"]
    return c


def team_rates(conversations: pd.DataFrame) -> pd.DataFrame:
    """Team mean and standard error of score_per_message, per 100 messages."""
    g = conversations.groupby("team_id")["score_per_message"]
    return pd.DataFrame({"mean": g.mean() * 100, "se": g.std(ddof=1) / np.sqrt(g.size()) * 100,
                         "n_conversations": g.size()})


def fluency_vs_engineering() -> pd.DataFrame:
    """Figure 6's values: one row per team in final placement order."""
    f, e = team_rates(fluency()), team_rates(engineering())
    t = f.rename(columns={"mean": "fluency", "se": "fluency_se"})
    t["engineering"], t["engineering_se"] = e["mean"], e["se"]
    return t.loc[TEAM_ORDER].reset_index()


def subscale_matrix() -> pd.DataFrame:
    """Figure S3's values: engineering behaviors per message (every flagged occurrence), subscale x team_id."""
    e = engineering()
    return pd.DataFrame({s: e.groupby("team_id")[f"{s}_behaviors_per_message"].mean() for s in SUBSCALES}).T


def sample_labels(scale: str) -> dict[str, pd.DataFrame]:
    """rater -> conversation x behavior 0/1 labels of the hand-labeled sample ("engineering" or "ai_fluency")."""
    d = pd.read_csv(DATA / f"sample_labels_{scale}.csv")
    cols = ENGINEERING if scale == "engineering" else FLUENCY
    return {r: g.set_index("conversation")[cols] for r, g in d.groupby("rater", sort=False)}


def segment_labels() -> dict[str, pd.DataFrame]:
    """rater -> segment x behavior 0/1 AI-fluency labels of the 40 hand-labeled conversation segments."""
    d = pd.read_csv(DATA / "sample_segments_ai_fluency.csv")
    return {r: g.set_index("segment")[FLUENCY] for r, g in d.groupby("rater", sort=False)}


def save_stats(df: pd.DataFrame, name: str):
    STATS.mkdir(parents=True, exist_ok=True)
    df.to_csv(STATS / name, index=False)
    print(f"Saved {(STATS / name).relative_to(ROOT)}")
