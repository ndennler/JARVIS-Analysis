"""
Figure S2: number of engineering behaviors marked present per conversation, mean of the two human annotators against mean
of the five LLM labelers, for 40 hand-labeled conversations: all 17 behaviors and each subscale. Points are jittered
for display only (fixed seed); r uses the exact values.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # files only, never a window
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

import release_data as rd

SUBSCALE_TITLES = {
    "general_questions": "General Questions",
    "requirements_interpretation": "Requirements Interpretation",
    "coding_assistance": "Coding Assistance",
    "analysis_and_modeling": "Analysis & Modeling",
    "design_decisions": "Design Decisions",
}

POINT_COLOR = "#2a78d6"  # subscale / per-behavior panels
# The overall-score panel's points, in a different hue so it reads as the
# headline panel rather than one more subscale (shared by Figure S1).
OVERALL_COLOR = "#EA580C"
JITTER_FRAC = 0.035  # max jitter, as a fraction of the axis range
JITTER_GRID_FRAC = 0.4  # ...and never more than this fraction of the grid step
JITTER_SEED = 0
INK = "#1F2937"
TITLE_FONTSIZE = 18
LABEL_FONTSIZE = 17
TICK_FONTSIZE = 15
STATS_FONTSIZE = 16


def draw_panel(ax, x: pd.Series, y: pd.Series, title: str, max_score: int, overall: bool,
               grid_step: float, rng: np.random.Generator, subtitle: str | None = None,
               font_scale: float = 1.0, stats_font_scale: float | None = None) -> dict:
    """One human-vs-LLM scatter. The overall panel gets OVERALL_COLOR and a
    bold title; subtitle defaults to "(N behaviors)". font_scale multiplies
    the title, tick and stats text sizes (Figure S1 uses larger text)."""
    ax.plot([0, max_score], [0, max_score], color="#9ca3af", linewidth=1.2, linestyle="--", zorder=1)
    jitter = min(JITTER_FRAC * max_score, JITTER_GRID_FRAC * grid_step)
    ax.scatter(x + rng.uniform(-jitter, jitter, len(x)), y + rng.uniform(-jitter, jitter, len(y)),
               s=60, color=OVERALL_COLOR if overall else POINT_COLOR, edgecolor="white", linewidth=0.8,
               alpha=0.65, zorder=3)

    # Correlation is undefined when either side is constant.
    if x.nunique() > 1 and y.nunique() > 1:
        r, p = pearsonr(x, y)
        rho, rho_p = spearmanr(x, y)
        p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        stats_text = f"r = {r:.2f}, {p_text}"  # rho is in the stats CSV, not on the figure
    else:
        r = p = rho = rho_p = float("nan")
        stats_text = "r undefined"
    # Lower right: LLMs label more than humans, so points sit on or above
    # the diagonal and that corner stays empty.
    ax.annotate(stats_text, xy=(0.97, 0.04), xycoords="axes fraction", ha="right", va="bottom",
                fontsize=STATS_FONTSIZE * (font_scale if stats_font_scale is None else stats_font_scale), color=INK,
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="#ccc", alpha=0.9))

    if subtitle is None:
        subtitle = f"({max_score} behavior{'s' if max_score != 1 else ''})"
    ax.set_title(f"{title}\n{subtitle}" if subtitle else title, fontsize=TITLE_FONTSIZE * font_scale,
                 fontweight="bold" if overall else "normal", color=OVERALL_COLOR if overall else INK)
    pad = max_score * 0.05
    ax.set_xlim(-pad, max_score + pad)
    ax.set_ylim(-pad, max_score + pad)
    ax.set_aspect("equal")
    if max_score == 1:  # a single behavior: averages of 0/1 labels
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
    else:
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.yaxis.get_major_locator().set_params(integer=True)
    ax.tick_params(labelsize=TICK_FONTSIZE * font_scale)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle="--", alpha=0.3)
    return {"scale": title, "n_behaviors": max_score, "n": len(x), "pearson_r": r, "pearson_p": p,
            "spearman_rho": rho, "spearman_p": rho_p, "human_avg_mean": x.mean(), "llm_avg_mean": y.mean(),
            "mean_diff_llm_minus_human": (y - x).mean()}


def main():
    labels = rd.sample_labels("engineering")
    humans, llms = {a: labels[a] for a in rd.ANNOTATORS}, {m: labels[m] for m in rd.MODELS}
    panels = [("Overall JARVIS Score", rd.ENGINEERING)] + [(SUBSCALE_TITLES[k], v) for k, v in rd.SUBSCALES.items()]
    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 4.5 * nrows), squeeze=False,
                             layout="constrained")
    # Extra room between panels (fractions of the figure), so a panel's
    # title clears the tick labels of the panel above it.
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.12, wspace=0.06, hspace=0.08)
    rows = []
    rng = np.random.default_rng(JITTER_SEED)
    grid_step = min(1 / len(humans), 1 / len(llms))  # finest step either average can take
    for i, (ax, (title, cols)) in enumerate(zip(axes.flat, panels)):
        human_avg = sum(df[cols].sum(axis=1) for df in humans.values()) / len(humans)
        llm_avg = sum(df[cols].sum(axis=1) for df in llms.values()) / len(llms)
        rows.append(draw_panel(ax, human_avg, llm_avg, title, len(cols), overall=(i == 0),
                               grid_step=grid_step, rng=rng))
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(f"Human average ({len(humans)} annotators)", fontsize=LABEL_FONTSIZE, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"LLM average ({len(llms)} models)", fontsize=LABEL_FONTSIZE, color=INK)

    rd.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(rd.FIGURES / "figA2.png", dpi=200, bbox_inches="tight")
    fig.savefig(rd.FIGURES / "figA2.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved output/figures/figA2.pdf (+ .png)")
    rd.save_stats(pd.DataFrame(rows), "figA2_stats.csv")


if __name__ == "__main__":
    main()
