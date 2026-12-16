"""
Figure S1: AI-fluency behaviors present per conversation segment (40 segments, one week of a conversation each), mean of
the two human annotators against mean of the five LLM labelers: all 11 behaviors and each one. Points are jittered for
display only (fixed seed); r uses the exact values.
"""

import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import release_data as rd
from figA2 import INK, JITTER_SEED, LABEL_FONTSIZE, draw_panel

# Larger text than Figure S2: twelve panels share the page width, so each
# prints smaller. Long panel titles wrap so they stay within their panel.
FONT_SCALE = 1.3
STATS_FONT_SCALE = 1.05  # the r/p box: kept near Figure S2's size so it doesn't cover the points
TITLE_WRAP = 24  # characters per title line


def main():
    labels = rd.segment_labels()
    human = sum(labels[a] for a in rd.ANNOTATORS) / len(rd.ANNOTATORS)
    llm = sum(labels[m] for m in rd.MODELS) / len(rd.MODELS)
    panels = [("Overall AI-Fluency Score", rd.FLUENCY, None)] + [(rd.FLUENCY_LABELS[b], [b], "") for b in rd.FLUENCY]
    ncols = 4
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 5.0 * nrows), squeeze=False,
                             layout="constrained")
    # Extra room between panels (fractions of the figure), so a panel's
    # title clears the tick labels of the panel above it.
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.12, wspace=0.06, hspace=0.08)
    rng = np.random.default_rng(JITTER_SEED)
    grid_step = min(1 / len(rd.ANNOTATORS), 1 / len(rd.MODELS))
    rows = []
    for i, (ax, (title, cols, subtitle)) in enumerate(zip(axes.flat, panels)):
        human_avg = human[cols].sum(axis=1).round(6)
        llm_avg = llm[cols].sum(axis=1).round(6)
        rows.append(draw_panel(ax, human_avg, llm_avg, textwrap.fill(title, TITLE_WRAP), len(cols),
                               overall=(i == 0), grid_step=grid_step, rng=rng, subtitle=subtitle,
                               font_scale=FONT_SCALE, stats_font_scale=STATS_FONT_SCALE))
        rows[-1]["scale"] = title  # unwrapped, for the stats CSV
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    # One shared label per axis (not one per panel), so the larger text fits.
    fig.supxlabel(f"Human average ({len(rd.ANNOTATORS)} annotators)", fontsize=LABEL_FONTSIZE * FONT_SCALE, color=INK)
    fig.supylabel(f"LLM average ({len(rd.MODELS)} models)", fontsize=LABEL_FONTSIZE * FONT_SCALE, color=INK)

    rd.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(rd.FIGURES / "figA1.png", dpi=200, bbox_inches="tight")
    fig.savefig(rd.FIGURES / "figA1.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved output/figures/figA1.pdf (+ .png)")
    rd.save_stats(pd.DataFrame(rows), "figA1_stats.csv")


if __name__ == "__main__":
    main()
