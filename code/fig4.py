"""
Figure 4: weekly judge rating against the messages a team sent that week, one panel per team. Every panel shows all
19 team-weeks (grey), the panel's team as numbered week bubbles joined by arrows, and the pooled regression line.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

import figure_style as st
from release_data import OUTCOME as OUTCOME_COL, team_weeks

# ---- geometry (pt, y down from the top of the page) ----
W, H = 529.91, 295.0               # page width; height down to just below the x-axis title
COL_X = (32.31, 203.31, 374.31)    # left edge of each panel column
ROW_Y = (21.22, 153.18)            # top edge of each panel row
PW, PH = 150.66, 110.67            # panel frame size
XMAX = 3000
DOT_D, BUB_D = 4.19, 8.38          # grey dot / week bubble diameters
ARROW_HEAD = (3.4, 1.8)            # arrowhead length, half-width (pt): 3/4 of the shared 4.5 x 2.4 head
GREY = "#BFBFBF"                   # dots and regression line
NAME_DX, NAME_DY = 8.75, 12.46     # team name: right edge left of the frame's right, baseline below its top
NOTE_DX, NOTE_DY = 5.9, 4.75       # "withdrew after week N": from the frame's left / above its bottom
XLABEL_Y, YLABEL_X, YLABEL_Y = 287.13, 8.15, 135.94  # axis titles (baseline / center)
# teams in the 3 x 2 grid: column k holds ranks 2k+1 (top) and 2k+2 (bottom)
GRID = {tid: (i // 2, i % 2) for i, tid in enumerate(st.TEAM_ORDER)}


def add_panel(fig, col, row):
    x0, y0 = COL_X[col], ROW_Y[row]
    ax = fig.add_axes([x0 / W, 1 - (y0 + PH) / H, PW / W, PH / H])
    ax.set_xlim(0, XMAX)
    ax.set_ylim(1, 5)
    ax.set_xticks([0, 1000, 2000, 3000], ["0", "1k", "2k", "3k"])
    ax.set_yticks([1, 2, 3, 4, 5], ["1", "2", "3", "4", "5"])
    st.box_axes(ax)
    ax.tick_params(axis="x", length=3.0, pad=2.0)
    ax.tick_params(axis="y", length=2.4, pad=2.0)
    ax.tick_params(which="minor", length=0)
    return ax, x0, y0


def text_pt(fig, x, y, s, **kw):
    """Text at page coordinates (pt, y down)."""
    fig.text(x / W, 1 - y / H, s, **kw)


def main():
    st.setup()
    df = team_weeks()
    fit = linregress(df["n_messages"].astype(float), df[OUTCOME_COL])
    last_week = df.groupby("team_id")["week"].max()
    final_week = int(df["week"].max())
    xl = np.array([df["n_messages"].min(), df["n_messages"].max()], float)

    fig = plt.figure(figsize=(W / 72, H / 72))
    for tid, (col, row) in GRID.items():
        ax, x0, y0 = add_panel(fig, col, row)
        ax.plot(xl, fit.intercept + fit.slope * xl, color=GREY, lw=0.5, zorder=1.5, solid_capstyle="butt")
        others = df[df["team_id"] != tid]
        ax.scatter(others["n_messages"], others[OUTCOME_COL], s=DOT_D ** 2, color=GREY, linewidths=0, zorder=2,
                   clip_on=False)
        t = df[df["team_id"] == tid].sort_values("week")
        # week to week: 1 pt dotted links with the arrowheads of the previous (2026-11-28) Figure 4
        pts = list(zip(t["n_messages"].astype(float), t[OUTCOME_COL].astype(float)))
        for a, b in zip(pts, pts[1:]):
            st.week_arrow(ax, a, b, st.TEAM_COLOR[tid], shrink=BUB_D / 2 + 1.2, zorder=4, lw=1.0, head=ARROW_HEAD)
        for _, r in t.iterrows():
            st.bubble(ax, r["n_messages"], r[OUTCOME_COL], tid, int(r["week"]), d=BUB_D, fontsize=7,
                      zorder=5 + int(r["week"]) * 0.01)

        text_pt(fig, x0 + PW - NAME_DX, y0 + NAME_DY, st.TEAM_NAME[tid], fontsize=st.LABEL_FS, ha="right",
                va="baseline", fontfamily=st.TEAM_FAMILY)
        if last_week[tid] < final_week:
            text_pt(fig, x0 + NOTE_DX, y0 + PH - NOTE_DY, f"withdrew after week {last_week[tid]}",
                    fontsize=st.TICK_FS, ha="left", va="baseline")

    text_pt(fig, COL_X[1] + PW / 2, XLABEL_Y, "messages sent that week", fontsize=st.LABEL_FS, ha="center",
            va="baseline")
    text_pt(fig, YLABEL_X, YLABEL_Y, "judge's mean rating  (1-5)", fontsize=st.LABEL_FS, ha="center",
            va="center", rotation=90)
    print(f"r = {fit.rvalue:.3f}, p = {fit.pvalue:.4f}, n = {len(df)}; last weeks: {last_week.to_dict()}")
    st.save(fig, "fig4")


if __name__ == "__main__":
    main()
