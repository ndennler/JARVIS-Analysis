"""
Figure 6: each team's AI-fluency behaviors against its engineering behaviors, both per 100 messages (mean over the
team's conversations +/- 1 SE). Dashed lines are the medians of the six team means.
"""

import matplotlib.pyplot as plt

import figure_style as st
from release_data import fluency_vs_engineering

# label offset (points) and alignment per team_id
LABEL_POS = {
    1: (5, -6, "left", "top"),      # experts (below right: the corner label is above)
    3: (-6, 7, "right", "bottom"),   # gearheads
    6: (6, -17, "left", "top"),       # journeymen
    5: (6, -4, "left", "top"),       # vibe engineers
    4: (5, 7, "left", "bottom"),     # generalists
    2: (9, -3, "left", "top"),     # apprentices
}
MEDIAN_INK = "#8C8C8C"
CORNER_FS = 6.5  # quadrant names: a size under the medians' 8 pt, clear of the experts' error bar


def main():
    st.setup()
    t = fluency_vs_engineering()
    mx, my = t["fluency"].median(), t["engineering"].median()
    fig, ax = plt.subplots(figsize=(3.9, 3.3))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.15)
    st.box_axes(ax, grid=False)
    ax.set_xlim(15, 40)
    ax.set_ylim(32, 59)
    ax.set_xticks(range(15, 41, 5))
    ax.set_yticks(range(35, 56, 5))
    ax.tick_params(labelsize=st.TICK_FS + 1, length=4)
    ax.set_xlabel("AI Fluency Behaviors per 100 messages", fontsize=st.LABEL_FS + 1)
    ax.set_ylabel("Engineering Behaviors per 100 messages", fontsize=st.LABEL_FS + 1)

    ax.axvline(mx, color="#A0A0A0", lw=0.75, ls=(0, (4, 3)), zorder=1)
    ax.axhline(my, color="#A0A0A0", lw=0.75, ls=(0, (4, 3)), zorder=1)
    ax.text(mx, 32.5, f"median  {mx:.1f}", ha="center", va="bottom", fontsize=st.TICK_FS, color=MEDIAN_INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=1.5)
    ax.text(39.8, my - 0.4, f"median  {my:.1f}", ha="right", va="top", fontsize=st.TICK_FS, color=MEDIAN_INK,
            zorder=1.5)

    # quadrant names in the corners: 6 pt in from the sides
    for (fx, fy), (ha, va), text in (((0, 1), ("left", "top"), "low fluency\nhigh engineering"),
                                     ((1, 1), ("right", "top"), "high fluency\nhigh engineering"),
                                     ((0, 0), ("left", "bottom"), "low fluency\nlow engineering"),
                                     ((1, 0), ("right", "bottom"), "high fluency\nlow engineering")):
        ax.annotate(text, (fx, fy), xycoords="axes fraction", xytext=(6 if fx == 0 else -6, -4 if fy else 4),
                    textcoords="offset points", ha=ha, va=va, ma=ha, fontsize=CORNER_FS, style="italic",
                    color=MEDIAN_INK, linespacing=1.0, zorder=1.5)

    for _, r in t.iterrows():
        tid = int(r["team_id"])
        c = st.TEAM_COLOR[tid]
        ax.errorbar(r["fluency"], r["engineering"], xerr=r["fluency_se"], yerr=r["engineering_se"], fmt="none",
                    ecolor=c, elinewidth=0.75, capsize=3, capthick=0.75, zorder=2)
        st.bubble(ax, r["fluency"], r["engineering"], tid, st.TEAM_RANK[tid], d=st.BUBBLE_D * 1.35,
                  fontsize=st.TICK_FS + 1.5, zorder=4)
        dx, dy, ha, va = LABEL_POS[tid]
        ax.annotate(st.TEAM_NAME[tid], (r["fluency"], r["engineering"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va=va, fontsize=st.LABEL_FS, zorder=5,
                    fontfamily=st.TEAM_FAMILY)
    print(t[["team_id", "fluency", "fluency_se", "engineering", "engineering_se"]].round(2).to_string(index=False))
    print(f"medians: fluency {mx:.2f}, engineering {my:.2f}")
    st.save(fig, "fig6")


if __name__ == "__main__":
    main()
