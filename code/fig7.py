"""
Figure S3: engineering-behavior profiles of the two top teams over the five subscales, against the mean of all six
teams (green). Values are flagged behaviors per message averaged over a team's conversations; each axis runs from 0 to
the highest team's value rounded up to a multiple of 5 per 100 messages.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

import figure_style as st
from release_data import subscale_matrix

RADAR_ORDER = ["general_questions", "coding_assistance", "requirements_interpretation", "analysis_and_modeling",
               "design_decisions"]  # clockwise from 12 o'clock
AXIS_STEP = 5
DISPLAY_FACTOR = 100  # per 100 messages
TEAMS = [1, 3]  # experts, gearheads (team_id)

# Page and radar geometry, in points (y down from the top).
PAGE_W, PAGE_H = 371.08, 139.67
CENTERS = {1: (83.9, 68.2), 3: (287.2, 68.2)}
R_OUTER = 44.3
RINGS = [0.25, 0.5, 0.75]  # green rings; 1.0 is the black outer circle

OUTER_LW = 0.5
GUIDE_LW = 0.5
TEAM_LW = 1.5
MARKER_D = 4.2  # pt, filled team color, 1 pt white edge
MARKER_EDGE = 1.0
DASH = (2, 2)  # mean polygon edge, pt on / pt off
LINE_STEP = 8  # baseline-to-baseline of the two-line labels (8 pt leading)

AXIS_LABELS = {
    "general_questions": "general\nquestions",
    "coding_assistance": "coding\nbehaviors",
    "requirements_interpretation": "requirement\nclarifications",
    "analysis_and_modeling": "analysis\nbehaviors",
    "design_decisions": "design\nbehaviors",
}
# First line's baseline anchor relative to the radar center (dx, dy in pt,
# y down) and horizontal alignment.
LABEL_ANCHOR = {
    "general_questions": (0.1, -57.1, "center"),
    "coding_assistance": (46.2, -19.26, "left"),
    "requirements_interpretation": (26.27, 43.74, "left"),
    "analysis_and_modeling": (-28.72, 43.74, "right"),
    "design_decisions": (-46.3, -19.26, "right"),
}
TEAM_NAME_DY = 66.4  # baseline of the team name below the center

# Legend: green pentagon swatch + two-line text.
LEGEND_SWATCH = [(147.4, 9.6), (152.7, 18.2), (175.7, 16.4), (174.2, 7.1), (160.2, 3.7)]
LEGEND_TEXT_XY = (178.76, 8.84)  # first line's baseline, left-aligned

PAD_PT = 0.04 * 72  # figure_style.save()'s pad_inches, in points


def load_values():
    """(subscale x team_id matrix, scaled matrix, axis maxima per 100 messages, mean of the scaled values)"""
    matrix = subscale_matrix().loc[RADAR_ORDER]
    maxima = np.ceil(matrix.max(axis=1) * DISPLAY_FACTOR / AXIS_STEP) * AXIS_STEP
    scaled = matrix.div(maxima / DISPLAY_FACTOR, axis=0)
    return matrix, scaled, maxima, scaled.mean(axis=1)


def polar_to_pt(center, angles, radii):
    """(angle clockwise from 12 o'clock, radius as a fraction of the outer
    circle) -> page points (y down)."""
    cx, cy = center
    radii = np.asarray(radii, dtype=float) * R_OUTER
    return np.column_stack([cx + radii * np.sin(angles), cy - radii * np.cos(angles)])


def two_line_text(ax, x, y, text, ha, fontsize=st.TICK_FS):
    for i, line in enumerate(text.split("\n")):
        ax.text(x, y + i * LINE_STEP, line, ha=ha, va="baseline", fontsize=fontsize, color="black",
                clip_on=False)


def draw_radar(ax, tid, angles, values, reference, name):
    center = CENTERS[tid]
    color = st.TEAM_COLOR[tid]
    # Mean across all teams: filled, dashed green edge (under the grid).
    ax.add_patch(Polygon(polar_to_pt(center, angles, reference), closed=True, facecolor=st.GREEN_FILL,
                         edgecolor=st.GUIDE_GREEN, lw=GUIDE_LW, ls=(0, DASH), joinstyle="miter", zorder=1))
    for r in RINGS:
        ax.add_patch(Circle(center, r * R_OUTER, fill=False, edgecolor=st.GUIDE_GREEN, lw=GUIDE_LW, zorder=2))
    for a in angles:
        (x, y), = polar_to_pt(center, [a], [1.0])
        ax.plot([center[0], x], [center[1], y], color=st.GUIDE_GREEN, lw=GUIDE_LW, solid_capstyle="butt",
                zorder=2)
    ax.add_patch(Circle(center, R_OUTER, fill=False, edgecolor="black", lw=OUTER_LW, zorder=3))

    pts = polar_to_pt(center, angles, values)
    ax.add_patch(Polygon(pts, closed=True, fill=False, edgecolor=color, lw=TEAM_LW, joinstyle="miter", zorder=4))
    ax.plot(pts[:, 0], pts[:, 1], ls="none", marker="o", markersize=MARKER_D, markerfacecolor=color,
            markeredgecolor="white", markeredgewidth=MARKER_EDGE, zorder=5, clip_on=False)

    for subscale in RADAR_ORDER:
        dx, dy, ha = LABEL_ANCHOR[subscale]
        two_line_text(ax, center[0] + dx, center[1] + dy, AXIS_LABELS[subscale], ha)
    ax.text(center[0], center[1] + TEAM_NAME_DY, name, ha="center", va="baseline", fontsize=st.LABEL_FS,
            fontfamily=st.TEAM_FAMILY, color="black", clip_on=False)  # small caps


def main():
    st.setup()
    plt.rcParams["lines.scale_dashes"] = False  # dash lengths in pt, not multiples of the line width
    matrix, scaled, maxima, reference = load_values()

    print("\nAxis maxima (outer circle, behaviors per 100 messages): "
          + ", ".join(f"{s} {maxima[s]:g}" for s in RADAR_ORDER))
    print(f"\n{'subscale':30s}" + "".join(f"{st.TEAM_NAME[t]:>22s}" for t in TEAMS) + f"{'mean (scaled)':>16s}")
    for s in RADAR_ORDER:
        cells = "".join(f"{DISPLAY_FACTOR * matrix.at[s, t]:8.2f}/100 ({scaled.at[s, t]:.3f})"
                        for t in TEAMS)
        print(f"{s:30s}{cells}{reference[s]:16.3f}")

    angles = np.linspace(0, 2 * np.pi, len(RADAR_ORDER), endpoint=False)
    # save() crops to the drawn content plus PAD_PT on each side, so the
    # figure is the page minus that pad, showing page coordinates
    # PAD_PT .. PAGE - PAD_PT: the saved PDF is then exactly the page size.
    fig = plt.figure(figsize=((PAGE_W - 2 * PAD_PT) / 72, (PAGE_H - 2 * PAD_PT) / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(PAD_PT, PAGE_W - PAD_PT)
    ax.set_ylim(PAGE_H - PAD_PT, PAD_PT)  # y down
    ax.set_aspect("equal")
    ax.axis("off")

    for tid in TEAMS:
        draw_radar(ax, tid, angles, scaled[tid].values, reference.values, st.TEAM_NAME[tid])

    ax.add_patch(Polygon(LEGEND_SWATCH, closed=True, facecolor=st.GREEN_FILL, edgecolor=st.GUIDE_GREEN,
                         lw=GUIDE_LW, ls=(0, DASH), joinstyle="miter", clip_on=False))
    two_line_text(ax, *LEGEND_TEXT_XY, "mean across\nall teams", "left")

    st.save(fig, "fig7")


if __name__ == "__main__":
    main()
