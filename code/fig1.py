"""
Figure 1: team overview. One row per team in final placement order: members' discipline (years of study), mean
self-rated expertise at entry in nine engineering domains and their mean, AI-tools familiarity at entry, and trust in AI
(averaged over the entry, weekly and exit surveys).
Cells are colored on a yellow (1) - grey - green (4) scale.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Rectangle

import figure_style as st
import release_data as rd

# Page and layout, in points, y down; DX and DY shift everything but the headers.
PAGE_W, PAGE_H = 462.12, 291.70
DX, DY = 8.975, 0.09
ROW_Y0, ROW_PITCH, ROW_H = 14.39 + DY, 33.965, 28.14  # top of first row, row spacing, row height
BAND_X0, BAND_X1 = 10.25 + DX, 218.49 + DX            # gradient band (name + members boxes)
SPLIT_X = 79.49 + DX                                  # 2 pt white gap between name and members box
BUBBLE_X, BUBBLE_D = 8.75 + DX, 10.48
NAME_X = 70.0 + DX                                    # team names right-aligned here
MEMBER_COL_X = [106.48 + DX, 147.98 + DX, 189.48 + DX]  # member column centers
MEMBER_DY = (-2.67, 9.33)                             # member baselines relative to row center
CELL_W = 13.94
CELL_X = [223.05 + DX + 17.935 * j for j in range(9)] + [388.99 + DX, 418.02 + DX, 435.95 + DX]  # left edges
LABEL_Y = 219.35 + DY                                 # end of the rotated column labels' baseline
HEADER_Y = 8.79 + DY                                  # header baseline
BRACKET_Y, BRACKET_TICK_Y = 6.8 + DY, 12.16 + DY
RANK_X, MEMBERS_X = 2.80, 101.16                      # left ends of the "rank" and "members ..." headers

FS = 8
BUBBLE_FS = 7
BUBBLE_FONT = ["Arial", "Liberation Sans", "DejaVu Sans"]

# Color key (value -> cell color), 1.0 to 4.0 in steps of 0.2.
CELL_KEY = ["#FFF200", "#F9F03F", "#F6EE65", "#F1EA82", "#ECE69B", "#E7E3B2", "#E1DFC6", "#DBDBD9",
            "#CCD6CC", "#BCD1BF", "#ABCBB1", "#9AC5A3", "#86BF95", "#72B986", "#5BB278", "#41AB68"]
CELL_KEY_V = np.round(np.linspace(1.0, 4.0, len(CELL_KEY)), 1)

COURSE_ABBR = {"AeroAstro": "aero", "MechE": "MechE", "EECS": "EECS", "Materials": "MSE", "ChemE": "CHE"}
YEAR_OF_STUDY = {"Senior": 4, "Junior": 3, "Sophomore": 2}

# Columns of teams.csv, in display order, and their labels
COLUMN_LABEL = {
    "Computer Aided Design (CAD)": "computer aided design",
    "Turbomachinery": "turbomachinery",
    "Manufacturing": "manufacturing",
    "Coding and Controls": "coding & controls",
    "Thermodynamics": "thermodynamics",
    "Materials Engineering": "materials",
    "Geometric Dimensioning and Tolerancing": "dimensioning & tolerancing",
    "Structural Mechanics": "structures",
    "Assembly, Integration, and Testing": "assembly & testing",
    "engineering_composite": "mean",
    "AI Tools": "AI tools",
    "AI trust": "AI trust",
}
MEAN_KEY = "engineering_composite"

# Right-hand end of each row's gradient (white at the left end).
GRADIENT_END = {1: "#FDD691", 3: "#DAA08D", 6: "#BDE0F5", 5: "#A3B5D9", 4: "#D8D8D8", 2: "#AAAAAA"}
GRADIENT_STEP = 0.5  # pt


def fmt(v: float) -> str:
    return f"{v:.1f}"


def cell_color(v: float) -> tuple:
    """Cell color from the key, linearly interpolated at the value (clamped to 1-4)."""
    key = np.array([to_rgb(c) for c in CELL_KEY])
    return tuple(np.interp(np.clip(v, 1.0, 4.0), CELL_KEY_V, key[:, k]) for k in range(3))


def member_labels(members, tid: int) -> list[str]:
    m = members[members["team_id"] == tid]
    return [f"{COURSE_ABBR[c]} ({YEAR_OF_STUDY[y]})" for c, y in zip(m["discipline"], m["class_year"])]


def draw_gradient(ax, y0, end_color):
    """White -> end_color, left to right, as overlapping rects (each runs to the band's end)."""
    xs = np.arange(BAND_X0, BAND_X1, GRADIENT_STEP)
    end = np.array(to_rgb(end_color))
    rects, colors = [], []
    for x in xs:
        t = (x + GRADIENT_STEP / 2 - BAND_X0) / (BAND_X1 - BAND_X0)
        rects.append(Rectangle((x, y0), BAND_X1 - x, ROW_H))
        colors.append(1 - t * (1 - end))
    ax.add_collection(PatchCollection(rects, facecolors=colors, edgecolors="none", linewidths=0, zorder=1))


def ai_trust() -> pd.Series:
    """Team's trust in AI (1-5): mean of its entry-, exit- and weekly-survey averages (weekly is 1-7, rescaled)."""
    t = pd.read_csv(rd.DATA / "ai_trust.csv").set_index("team_id")
    return (t["entry_survey"] + t["exit_survey"] + (t["weekly_survey"] - 1) * 4 / 6 + 1) / 3


def main():
    st.setup()
    df = rd.teams()
    df["AI trust"] = df["team_id"].map(ai_trust())
    people = pd.read_csv(rd.DATA / "team_members.csv")
    keys = list(COLUMN_LABEL)

    # st.save() crops to the drawing plus a 0.04 in pad, which would include an axes spanning the
    # whole page; inset the axes by that pad so the saved page comes out at PAGE_W x PAGE_H.
    pad = 0.04 * 72
    fig = plt.figure(figsize=(PAGE_W / 72, PAGE_H / 72))
    ax = fig.add_axes([pad / PAGE_W, pad / PAGE_H, 1 - 2 * pad / PAGE_W, 1 - 2 * pad / PAGE_H])
    ax.set_xlim(pad, PAGE_W - pad)  # 1 data unit = 1 pt, y down from the top of the page
    ax.set_ylim(PAGE_H - pad, pad)
    ax.axis("off")
    txt = dict(fontsize=FS, color="black", clip_on=False)

    for i, row in df.iterrows():
        tid = row["team_id"]
        y0 = ROW_Y0 + i * ROW_PITCH
        yc = y0 + ROW_H / 2

        draw_gradient(ax, y0, GRADIENT_END[tid])
        ax.add_patch(Circle((BUBBLE_X, yc), BUBBLE_D / 2, facecolor=st.TEAM_COLOR[tid], edgecolor="black",
                            linewidth=1, zorder=4, clip_on=False))
        ax.text(BUBBLE_X, yc + 2.42, str(row["final_rank"]), ha="center", va="baseline", zorder=5,
                fontfamily=BUBBLE_FONT, **{**txt, "fontsize": BUBBLE_FS, "color": st.TEAM_TEXT[tid]})
        ax.text(NAME_X, yc + 2.86, st.TEAM_NAME[tid], ha="right", va="baseline", zorder=5,
                fontfamily=st.TEAM_FAMILY, **txt)

        members = member_labels(people, tid)
        for k, label in enumerate(members):  # column-major
            ax.text(MEMBER_COL_X[k // 2], yc + MEMBER_DY[k % 2], label, ha="center", va="baseline",
                    zorder=5, **txt)

        for x, key in zip(CELL_X, keys):
            v = row[key]
            ax.add_patch(Rectangle((x, y0), CELL_W, ROW_H, facecolor=cell_color(v), edgecolor="none",
                                   linewidth=0, zorder=2))
            ax.text(x + CELL_W / 2, yc + 2.75, fmt(v), ha="center", va="baseline", zorder=5, **txt)

    # white gap between the name and members boxes
    ax.plot([SPLIT_X, SPLIT_X], [ROW_Y0 - 4.1, ROW_Y0 + 5 * ROW_PITCH + ROW_H + 3.94], color="white", lw=2,
            solid_capstyle="butt", zorder=3, clip_on=False)

    # column labels, 45 degrees, ending just right of each cell's center
    for x, key in zip(CELL_X, keys):
        ax.text(x + CELL_W / 2 + 0.53, LABEL_Y, COLUMN_LABEL[key], rotation=45, rotation_mode="anchor",
                ha="right", va="baseline", fontweight="bold" if key == MEAN_KEY else "normal", **txt)

    # headers
    ax.text(RANK_X, HEADER_Y, "rank", ha="left", va="baseline", style="italic", **txt)
    ax.text(NAME_X, HEADER_Y, "team name", ha="right", va="baseline", style="italic", **txt)
    ax.text(MEMBERS_X, HEADER_Y, "members discipline (years of study)", ha="left", va="baseline", style="italic",
            **txt)

    def bracket(x0, x1, label, label_x, gap):
        """0.5 pt bracket over x0..x1 with an italic label centered at label_x in a gap of half-width gap."""
        kw = dict(color="black", lw=0.5, solid_capstyle="butt", solid_joinstyle="miter", clip_on=False)
        ax.plot([x0, x0, label_x - gap], [BRACKET_TICK_Y, BRACKET_Y, BRACKET_Y], **kw)
        ax.plot([label_x + gap, x1, x1], [BRACKET_Y, BRACKET_Y, BRACKET_TICK_Y], **kw)
        ax.text(label_x, HEADER_Y, label, ha="center", va="baseline", style="italic", **txt)

    bracket(CELL_X[0], CELL_X[9] + CELL_W, "engineering expertise", 315.63, 41.0)
    bracket(CELL_X[10] + 0.03, CELL_X[11] + CELL_W, "AI", 441.48, 4.85)

    st.save(fig, "fig1")


if __name__ == "__main__":
    main()
