"""
Figure 5: engineering expertise at entry (left) and weekly judge scores (right), teams in final placement order.
Bubbles are weeks (number inside); the white gap in each band is the team's mean weekly score.
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import figure_style as st
from release_data import OUTCOME as OUTCOME_COL, team_weeks, teams

W, H = 453.7, 228.61                 # page, pt (y down below)
LX1, LX4 = 18.53, 165.47             # x of expertise 1 and 4 (left panel)
RX1, RX5 = 197.88, 445.21            # x of weekly score 1 and 5 (right panel)
TOP0, PITCH, BAND_H = 6.74, 31.99, 24.8  # first row's band top, row pitch, band height
BAND_EDGE = 2.0                      # white outline of bars and bands (also makes the mean gap 2 pt wide)
GRID_Y0, GRID_Y1, GRID_LW = 4.34, 195.90, 0.5
GRID_COLOR = "#A0A0A0"
AXIS_Y, TICK_LEN = 199.51, 2.86      # x-axis baselines with short upward ticks
TICK_Y, TITLE_Y = 209.45, 222.78     # baselines of tick labels and axis titles
NAME_X = 194.4                       # team names, right-aligned
RANK_X, RANK_FS = 22.08, 14
WEEK_Y0, WEEK_DY = 2.45, 6.58        # bubble centre below the band top: week 1, then each next week
BUBBLE_D, BUBBLE_FS = 10.48, 6.97
WHITE_BOX = dict(facecolor="white", edgecolor="none", pad=0.6)  # knocks the grid out behind labels


def xl(v):
    return LX1 + (v - 1) * (LX4 - LX1) / 3


def xr(v):
    return RX1 + (v - 1) * (RX5 - RX1) / 4


def text(ax, x, y, s, size=st.TICK_FS, ha="left", **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va="baseline", clip_on=False, **kw)


def band(ax, x0, x1, top, color, z=1):
    ax.add_patch(Rectangle((x0, top), x1 - x0, BAND_H, facecolor=color, edgecolor="white", lw=BAND_EDGE,
                           joinstyle="miter", zorder=z))


def x_axis(ax, xf, lo, hi, title):
    ax.add_line(Line2D([xf(lo), xf(hi)], [AXIS_Y, AXIS_Y], color="black", lw=0.5, solid_capstyle="butt"))
    for v in range(lo, hi + 1):
        ax.add_line(Line2D([xf(v)] * 2, [AXIS_Y, AXIS_Y - TICK_LEN], color="black", lw=0.5,
                           solid_capstyle="butt"))
        text(ax, xf(v), TICK_Y, str(v), ha="center")
    text(ax, (xf(lo) + xf(hi)) / 2, TITLE_Y, title, size=st.LABEL_FS, ha="center")


def main():
    st.setup()
    weeks, team = team_weeks(), teams()

    pad = 0.04 * 72  # save() crops to the content plus 0.04 in; the axes fills the page minus that pad
    fig = plt.figure(figsize=((W - 2 * pad) / 72, (H - 2 * pad) / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(pad, W - pad)
    ax.set_ylim(H - pad, pad)
    ax.axis("off")

    for i, row in team.iterrows():
        tid, top = int(row["team_id"]), TOP0 + i * PITCH
        tint, expertise, mean = st.TEAM_TINT[tid], row["engineering_composite"], row["mean_judge_score"]
        # left: expertise bar, rank, value
        band(ax, LX1, xl(expertise), top, tint)
        text(ax, RANK_X, top + 17.77, str(st.TEAM_RANK[tid]), size=RANK_FS, color="white", fontweight="bold",
             zorder=4)
        text(ax, xl(expertise) + 0.33, top + 16.0, f"{expertise:.2f}", bbox=WHITE_BOX, zorder=4)
        text(ax, NAME_X, top + 16.63, st.TEAM_NAME[tid], ha="right", bbox=WHITE_BOX, zorder=4,
             fontfamily=st.TEAM_FAMILY)
        # right: band split at the mean, weekly bubbles and arrows
        band(ax, RX1, xr(mean), top, tint)
        band(ax, xr(mean), RX5, top, tint)
        w = weeks[weeks["team_id"] == tid].sort_values("week")
        pts = [(xr(s), top + WEEK_Y0 + WEEK_DY * (int(wk) - 1), int(wk)) for s, wk in zip(w[OUTCOME_COL], w["week"])]
        for (x0, y0, _), (x1, y1, _) in zip(pts, pts[1:]):
            st.week_arrow(ax, (x0, y0), (x1, y1), st.TEAM_COLOR[tid], zorder=5)
        for x, y, wk in pts:
            st.bubble(ax, x, y, tid, wk, d=BUBBLE_D, fontsize=BUBBLE_FS, zorder=6)
        if tid == 3:  # key for the numbers, left of gearheads' week 3
            x3, y3, _ = next(p for p in pts if p[2] == 3)
            text(ax, x3 - BUBBLE_D / 2 - 2.6, y3 + 2.35, "week number =", ha="right", zorder=8)
        if tid == 2:  # key for the mean gap, in the apprentices' band
            text(ax, xr(mean) + 2.25, top + 16.46, "mean", color="white", fontweight="bold", zorder=8)

    # grid over the bars and bands
    for xs in ([xl(v) for v in range(1, 5)], [xr(v) for v in range(1, 6)]):
        for x in xs:
            ax.add_line(Line2D([x, x], [GRID_Y0, GRID_Y1], color=GRID_COLOR, lw=GRID_LW, zorder=3,
                               solid_capstyle="butt"))
    x_axis(ax, xl, 1, 4, "engineering expertise at entry (1–5)")
    x_axis(ax, xr, 1, 5, "weekly team performance")
    ax.text(10.38, TOP0 + (5 * PITCH + BAND_H) / 2, "ranking", fontsize=st.LABEL_FS, rotation=90,
            rotation_mode="anchor", ha="center", va="baseline", clip_on=False)
    st.save(fig, "fig5")


if __name__ == "__main__":
    main()
