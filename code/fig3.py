"""
Figure 3.
(A) Week-1 messages (students and AI) per team on the choice of compressor, turbine and combustor layout. The
    compressor (hatched) and turbine segments are split top/bottom into the shares of the AI's recommendations that
    were axial / radial (rare mixed-flow ones are left out), the combustor segment into annular / can / can-annular.
    The box around the compressor segment is the compressor the team chose.
(B) The Generalists' week-1 compressor discussion: the AI's recommendations to member A and to the other members, and
    the members' own mentions, with five key events. An AI message counts as a recommendation if it proposes or
    recommends the option; every message is drawn once per option. Text in quotation marks is verbatim.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle

import figure_style as st
from release_data import DATA

TEAM_ID = 4  # the Generalists, panel (B)
TEAM_CHOICE = {1: "centrifugal", 3: "centrifugal", 6: "centrifugal", 5: "centrifugal", 4: "axial",
               2: "centrifugal"}  # compressor each team chose
START = pd.Timestamp("2026-01-05 12:00")  # program day 1, noon = 0 in the timeline CSV's hours
END = pd.Timestamp("2026-01-09 18:00")
# rows of panel (B), as named in the timeline CSV
ROW = {"ai_to_member_A": "ai_a", "ai_to_members_B-E": "ai_other", "members_to_ai": "team"}

W, H = 488.62, 468.29  # page size, pt
FS, TITLE_FS = st.TICK_FS, st.LABEL_FS  # 8 pt text, 10 pt titles / axis title
GREY = "#787878"  # row separators, day lines, event boxes
OPT = {"axial": st.AXIAL, "centrifugal": st.RADIAL, "radial": st.RADIAL, "mixed-flow": st.MIXED}
# combustor-layout segment: split top to bottom by the AI's week-1 combustor-layout recommendations, in the
# figure's yellow / green / purple, under a dot pattern so it doesn't read as the (solid) turbine segment
COMB_LAYOUTS = [("annular", st.AXIAL), ("can", st.RADIAL), ("can-annular", st.MIXED)]
# red dots of a few sizes on a jittered 2 pt grid anchored to the page (fixed seed)
BUBBLE_RED = "#A60723"
BUBBLE_PITCH = 2.0
BUBBLE_D = ([1.0, 1.5, 0.52, 0.83, 1.17], [0.63, 0.31, 0.05, 0.005, 0.005])  # diameters (pt), shares

# ---- panel (A) geometry (pt, y down) ----
X0, X700 = 68.41, 479.70  # x of 0 and 700 messages
BAR_TOP0, BAR_STEP, BAR_H = 24.41, 33.964, 20.6
NAME_X = 54.54  # team names, right-aligned
TEXT_DY = 7.6  # baseline of the team name / total below the bar top
HATCH_STEP, HATCH_LW = 3.4, 0.3  # 45-degree hatch: horizontal spacing, line width
EDGE_LW = 0.25
BOX_LW, BOX_PAD_X, BOX_PAD_Y = 2.0, 3.0, 2.57
AXIS_Y, TICK_LEN = 222.67, 2.86
AXIS_TITLE = ("week-1 messages discussing the engine architecture", 273.31, 246.83)  # text, center x, baseline
LEG_X = (211.86, 315.69, 391.66)  # legend columns: compressor (+ "chosen"), turbine, combustor layout
LEG_Y, CHOSEN_Y = (25.79, 37.42, 49.04), (52.59, 64.22)  # tops of the legend keys
LEG_SQ, LEG_DX = (7.03, 6.19), 11.87  # key size; label x offset

# ---- panel (B) geometry ----
T0_X, T1_X = 55.91, 322.65  # x of START and END
ROW_X0, ROW_X1 = 4.53, 322.41  # row separators
ROW_LINES = (329.62, 365.30, 401.04)
DAY_LINE_Y = (302.42, 402.47)
DAY_LABEL_Y = 411.47
TRI_W, TRI_H = 6.39, 5.69
DOT_D = 5.66
MOMENT_D, MOMENT_FS = 9.05, 6.97
# bottom of the triangle per (row, option); centre of the circle per option in the team row (axial on top)
TRI_BOTTOM = {("ai_a", "axial"): 320.21, ("ai_a", "mixed-flow"): 324.32, ("ai_a", "centrifugal"): 328.43,
              ("ai_other", "axial"): 355.88, ("ai_other", "mixed-flow"): 359.995,
              ("ai_other", "centrifugal"): 364.11}
DOT_Y = {"axial": 382.24, "mixed-flow": 389.355, "centrifugal": 396.465}
MOMENT_Y = {"ai_a": 319.735, "ai_other": 354.565, "team": 390.735}  # numbered key-event circles
ROW_LABEL_X, ROW_LABEL_LEAD = 57.54, 9.0
ROW_LABELS = {"ai_a": (["from GenAI", "to member A"], 317.65),
              "ai_other": (["from GenAI to", "members B–E"], 353.62),
              "team": (["from members", "A–E to GenAI"], 388.95)}
# key events, in boxes right of the timeline: left edge (the number circle is centered on it), right edge,
# text x, font, line pitch, first baseline below the box top, bottom margin below the last baseline
EVENTS_X0, EVENTS_X1, EVENT_TEXT_X = 335.53, 485.19, 342.53
EVENT_FS, EVENT_LEAD, EVENT_TOP, EVENT_BOT = 7.0, 9.0, 9.07, 4.76
EVENTS_TOP = 281.77  # top of the first box (the bottom of the last is level with the (B) legend, below)
# key events 1-5: (hours since START, row); their markers sit left of the nearby messages
MOMENTS = [(10.95, "ai_a"), (30.87, "ai_other"), (31.73, "ai_a"), (55.5, "ai_a"), (78.88, "team")]
# their text
EVENT_TEXT = [
    "GenAI suggests “2-stage axial” to member A,\npartly as “more ‘impressive’ "
    "engineering.”",
    "To another member, GenAI says the physics\n“strongly favor simple, single-spool\n"
    "centrifugal-based cores.”",
    "To member A, GenAI again favors\n“Two-Stage Axial … despite higher risk.”",
    "Axial loading comes out “Impossible!”;\nGenAI suggests more axial stages, and\n"
    "member A picks three.",
    "The team records “Compressor Decision:\n… 3 Stage Axial.”",
]
# (B) legend
# extra offset of the second column (mixed-flow, key event), to clear "centrifugal"
LEG_B_COL2_DX = 15.0
LEG_B = {"tri": (61.665, 438.83), "tri_label": (70.97, 438.80), "dot": (61.66, 447.61),
         "dot_label": (70.16, 450.42), "opt_x": (177.81, 223.17 + LEG_B_COL2_DX), "opt_y": (433.17, 444.79),
         "opt_sq": 5.63, "opt_dx": 10.13, "key": (225.235 + LEG_B_COL2_DX, 447.565),
         "key_label": (233.80 + LEG_B_COL2_DX, 450.42)}
# key-event column: from EVENTS_TOP down to the bottom of the legend (its numbered "key event" circle)
EVENTS_Y = (EVENTS_TOP, LEG_B["key"][1] + MOMENT_D / 2)


def xm(v):
    """x (pt) of a message count."""
    return X0 + np.asarray(v, dtype=float) * (X700 - X0) / 700


def xt(t):
    """x (pt) of a timestamp."""
    return T0_X + (pd.Timestamp(t) - START) / (END - START) * (T1_X - T0_X)


def text(ax, x, y, s, size=FS, ha="left", **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va="baseline", color="black", clip_on=False, **kw)


def text_runs(ax, x, y, runs, size=FS):
    """Left-aligned text from consecutive (string, fontfamily or None) runs, e.g. a team name in small caps
    inside a sentence; each run starts where the previous one's advance ends."""
    renderer = ax.figure.canvas.get_renderer()
    for s, family in runs:
        t = text(ax, x, y, s, size=size, **({"fontfamily": family} if family else {}))
        bb = t.get_window_extent(renderer=renderer).transformed(ax.transData.inverted())
        x += bb.width


def rect(ax, x0, y0, x1, y1, color, lw=EDGE_LW, ec="black", z=2, **kw):
    r = Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=color, edgecolor=ec, lw=lw, zorder=z,
                  joinstyle="miter", **kw)
    ax.add_patch(r)
    return r


def clip_rect(ax, x0, y0, x1, y1):
    return Rectangle((x0, y0), x1 - x0, y1 - y0, transform=ax.transData, fill=False, lw=0)


def hatch(ax, x0, y0, x1, y1, z=3):
    """Thin black 45-degree lines (rising to the right) clipped to the rectangle; the pattern is anchored to
    the page so it lines up across bars."""
    c0 = np.floor((x0 + y0) / HATCH_STEP) * HATCH_STEP
    segs = [[(c - y1, y1), (c - y0, y0)] for c in np.arange(c0, x1 + y1 + HATCH_STEP, HATCH_STEP)]
    lc = LineCollection(segs, colors="black", linewidths=HATCH_LW, zorder=z, capstyle="butt")
    ax.add_collection(lc)  # before set_clip_path: add_collection would reset the clip to the axes
    lc.set_clip_path(clip_rect(ax, x0, y0, x1, y1))


def _bubble_field():
    """The red-dot field over the whole page: jittered grid, random sizes, fixed seed."""
    rng = np.random.default_rng(3389)
    gx, gy = np.meshgrid(np.arange(0, W, BUBBLE_PITCH), np.arange(0, H, BUBBLE_PITCH))
    xy = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(0, BUBBLE_PITCH, (gx.size, 2))
    d = rng.choice(BUBBLE_D[0], size=gx.size, p=np.array(BUBBLE_D[1]) / sum(BUBBLE_D[1]))
    return xy, d


BUBBLES = _bubble_field()


def bubbles(ax, x0, y0, x1, y1, z=3):
    """Red dots, clipped to the rectangle (dots on its edge are cut)."""
    xy, d = BUBBLES
    m = (xy[:, 0] > x0 - 1) & (xy[:, 0] < x1 + 1) & (xy[:, 1] > y0 - 1) & (xy[:, 1] < y1 + 1)
    sc = ax.scatter(xy[m, 0], xy[m, 1], s=d[m] ** 2, c=BUBBLE_RED, linewidths=0, zorder=z)
    sc.set_clip_path(clip_rect(ax, x0, y0, x1, y1))


def texture(ax, kind, x0, y0, x1, y1):
    {"hatch": hatch, "bubbles": bubbles}[kind](ax, x0, y0, x1, y1)
    rect(ax, x0, y0, x1, y1, "none", z=4)  # outline over the pattern's ends


def layout_shares(recs):
    """team_id -> [share per COMB_LAYOUTS option] of the AI's week-1 combustor-layout recommendations."""
    r = recs[recs["decision"] == "combustor_layout"].pivot_table(index="team_id", columns="option",
                                                                 values="messages", fill_value=0)
    r = r[[o for o, _ in COMB_LAYOUTS]]
    return r.div(r.sum(axis=1), axis=0).apply(list, axis=1).to_dict()


def combustor_segment(ax, x0, x1, top, shares):
    y = top
    for (_, color), sh in zip(COMB_LAYOUTS, shares):
        if sh > 0:
            rect(ax, x0, y, x1, y + sh * BAR_H, color)
        y += sh * BAR_H
    texture(ax, "bubbles", x0, top, x1, top + BAR_H)


def split_shares(recs, decision, axial, radial):
    """team_id -> axial share among the AI's axial + radial recommendations (mixed-flow left out)."""
    r = recs[recs["decision"] == decision].pivot_table(index="team_id", columns="option", values="messages", fill_value=0)
    return (r[axial] / (r[axial] + r[radial])).to_dict()


def stacked_segment(ax, x0, x1, top, axial_share, hatched):
    """Bar segment split into axial (top) and radial (bottom) by axial_share."""
    ysplit = top + axial_share * BAR_H
    if axial_share > 0:
        rect(ax, x0, top, x1, ysplit, st.AXIAL)
    if axial_share < 1:
        rect(ax, x0, ysplit, x1, top + BAR_H, st.RADIAL)
    if hatched:
        texture(ax, "hatch", x0, top, x1, top + BAR_H)


def panel_a(ax, t, recs):
    comp_ax = split_shares(recs, "compressor", "axial", "centrifugal")
    turb_ax = split_shares(recs, "turbine", "axial", "radial")
    comb = layout_shares(recs)
    text(ax, 2.53, 10.26, "(A) design-choice discussion broken out by design consideration", size=TITLE_FS)
    gen_top = None
    for i, row in t.iterrows():
        tid, top = row["team_id"], BAR_TOP0 + i * BAR_STEP
        c, tu, cb = row["compressor"], row["turbine"], row["combustor"]
        e1, e2, e3 = xm(c), xm(c + tu), xm(c + tu + cb)
        combustor_segment(ax, e2, e3, top, comb[tid])
        stacked_segment(ax, e1, e2, top, turb_ax[tid], hatched=False)
        stacked_segment(ax, X0, e1, top, comp_ax[tid], hatched=True)
        choice = TEAM_CHOICE[tid]
        ax.add_patch(Rectangle((X0 - BOX_PAD_X, top - BOX_PAD_Y), e1 - X0 + BOX_PAD_X, BAR_H + 2 * BOX_PAD_Y,
                               fill=False, edgecolor=OPT[choice], lw=BOX_LW, joinstyle="round", zorder=5))
        text(ax, NAME_X, top + TEXT_DY, st.TEAM_NAME[tid], ha="right", fontfamily=st.TEAM_FAMILY)
        text(ax, e3 + 3.55, top + TEXT_DY, f"{int(c + tu + cb)}")
        if tid == TEAM_ID:
            gen_top = top

    # x axis: baseline with short upward ticks every 100; bar length = all week-1 messages on the topic
    ax.add_line(Line2D([X0, X700], [AXIS_Y, AXIS_Y], color="black", lw=0.5, solid_capstyle="butt"))
    for v in range(0, 701, 100):
        ax.add_line(Line2D([xm(v)] * 2, [AXIS_Y, AXIS_Y - TICK_LEN], color="black", lw=0.5,
                           solid_capstyle="butt"))
        text(ax, xm(v), 232.08, str(v), ha="center")
    s, x, y = AXIS_TITLE
    text(ax, x, y, s, size=TITLE_FS, ha="center")

    # legend: three columns (compressor + "chosen" keys, turbine, combustor layout)
    comp = [("axial compressor", st.AXIAL, "hatch"), ("centrifugal compressor", st.RADIAL, "hatch")]
    turb = [("axial turbine", st.AXIAL, None), ("radial turbine", st.RADIAL, None)]
    combl = [(f"{o} combustor", c, "bubbles")
             for o, c in COMB_LAYOUTS]
    sw, sh = LEG_SQ
    for x, items in zip(LEG_X, (comp, turb, combl)):
        for (label, color, tex), y in zip(items, LEG_Y):
            rect(ax, x, y, x + sw, y + sh, color)
            if tex:
                texture(ax, tex, x, y, x + sw, y + sh)
            text(ax, x + LEG_DX, y + sh, label)
    for (label, color), y in zip((("axial compressor chosen", st.AXIAL), ("centrifugal compressor chosen", st.RADIAL)),
                                 CHOSEN_Y):
        rect(ax, LEG_X[0], y, LEG_X[0] + sw, y + sh, "white", lw=BOX_LW, ec=color)
        text(ax, LEG_X[0] + LEG_DX, y + sh, label)
    return gen_top


def connector(ax, gen_top):
    """From the Generalists' label line, left of their box, down to a bracket spanning panel (B)."""
    y0 = gen_top + 6.33
    style = dict(color=st.AXIAL, lw=1.0, solid_joinstyle="miter", solid_capstyle="butt", zorder=1)
    x_box = X0 - BOX_PAD_X
    ax.add_line(Line2D([x_box, 59.61, 59.61, 81.04, 81.04], [y0, y0, 254.91, 254.91, 269.13], **style))
    ax.add_line(Line2D([x_box, x_box, X700, X700], [277.94, 269.13, 269.13, 277.94], **style))


def timeline_events():
    ev = pd.read_csv(DATA / "generalists_compressor_timeline.csv")
    ev["row"] = ev["row"].map(ROW)
    ev["time"] = START + pd.to_timedelta(ev["hours_since_mon_noon"], unit="h")
    return ev


def triangle(ax, x, ybot, color, z=4, lw=0.5):
    ax.add_patch(Polygon([(x - TRI_W / 2, ybot), (x, ybot - TRI_H), (x + TRI_W / 2, ybot)], closed=True,
                         facecolor=color, edgecolor="black", lw=lw, joinstyle="miter", zorder=z))


def dot(ax, x, y, color, d=DOT_D, z=4, lw=0.5):
    ax.add_patch(Circle((x, y), d / 2, facecolor=color, edgecolor="black", lw=lw, zorder=z))


def number(ax, x, y, n, fs=MOMENT_FS):
    """Numbered key-event circle."""
    dot(ax, x, y, "white", d=MOMENT_D, z=6)
    ax.text(x, y, str(n), fontsize=fs, ha="center", va="center_baseline", zorder=7)


def event_list(ax):
    """Key events 1-5 in thin boxes right of the timeline, the number circle centered on each box's left
    edge; the boxes span EVENTS_Y with equal gaps."""
    lines = [s.split("\n") for s in EVENT_TEXT]
    heights = [EVENT_TOP + EVENT_LEAD * (len(ls) - 1) + EVENT_BOT for ls in lines]
    gap = (EVENTS_Y[1] - EVENTS_Y[0] - sum(heights)) / (len(heights) - 1)
    top = EVENTS_Y[0]
    for n, (ls, h) in enumerate(zip(lines, heights), start=1):
        for j, line in enumerate(ls):
            text(ax, EVENT_TEXT_X, top + EVENT_TOP + EVENT_LEAD * j, line, size=EVENT_FS)
        ax.add_patch(Rectangle((EVENTS_X0, top), EVENTS_X1 - EVENTS_X0, h, fill=False, edgecolor=GREY, lw=0.5,
                               zorder=5))
        number(ax, EVENTS_X0, top + h / 2, n, fs=EVENT_FS)
        top += h + gap


def panel_b(ax, ev):
    text_runs(ax, 2.53, 289.93, [("(B) timeline of the ", None), (st.TEAM_NAME[TEAM_ID], st.TEAM_FAMILY),
                                 ("' adoption of an axial compressor in week 1", None)], size=TITLE_FS)
    for y in ROW_LINES:
        ax.add_line(Line2D([ROW_X0, ROW_X1], [y, y], color=GREY, lw=0.5, zorder=1, solid_capstyle="butt"))
    for day in pd.date_range(START.normalize() + pd.Timedelta(days=1), END, freq="D"):
        ax.add_line(Line2D([xt(day)] * 2, DAY_LINE_Y, color=GREY, lw=0.5, zorder=1, solid_capstyle="butt"))
        text(ax, xt(day), DAY_LABEL_Y, f"{day:%a}, {day:%b}. {day.day}", ha="center")
    for lines, y in ROW_LABELS.values():
        for k, s in enumerate(lines):
            text(ax, ROW_LABEL_X, y + ROW_LABEL_LEAD * k, s, ha="right")

    for _, e in ev.iterrows():
        x, color = xt(e["time"]), OPT[e["option"]]
        if e["row"] == "team":
            dot(ax, x, DOT_Y[e["option"]], color)
        else:
            triangle(ax, x, TRI_BOTTOM[(e["row"], e["option"])], color)
    # numbered key events: left of the first marker of the event's cluster (same row, 1.5 h before to 1 h after)
    for n, (hours, row) in enumerate(MOMENTS, start=1):
        t = START + pd.Timedelta(hours=hours)
        near = ev[(ev["row"] == row) & (ev["time"] >= t - pd.Timedelta(hours=1.5))
                  & (ev["time"] <= t + pd.Timedelta(hours=1))]
        half = (DOT_D if row == "team" else TRI_W) / 2
        x = xt(near["time"].min() if len(near) else t) - half - 1.4 - MOMENT_D / 2
        number(ax, x, MOMENT_Y[row], n)
    event_list(ax)

    # legend
    L = LEG_B
    x, ybot = L["tri"]
    triangle(ax, x, ybot, "none")
    text(ax, *L["tri_label"], "AI recommends")
    dot(ax, *L["dot"], "none")
    text(ax, *L["dot_label"], "member mentions option")
    sq = L["opt_sq"]
    for (label, color), (x, y) in zip((("axial", st.AXIAL), ("centrifugal", st.RADIAL), ("mixed-flow", st.MIXED)),
                                      ((L["opt_x"][0], L["opt_y"][0]), (L["opt_x"][0], L["opt_y"][1]),
                                       (L["opt_x"][1], L["opt_y"][0]))):
        rect(ax, x, y, x + sq, y + sq, color, lw=0.5)
        text(ax, x + L["opt_dx"], y + sq, label)
    number(ax, *L["key"], 1)
    text(ax, *L["key_label"], "key event")


def main():
    st.setup()
    t = pd.read_csv(DATA / "week1_architecture_messages.csv").set_index("team_id").loc[st.TEAM_ORDER].reset_index()
    recs = pd.read_csv(DATA / "week1_ai_recommendations.csv")

    # save() crops to the content plus a 0.04 in pad; the figure (= the axes, which tight-bbox counts) is
    # that much smaller than the page so the saved PDF has the page size above
    pad = 0.04 * 72
    fig = plt.figure(figsize=((W - 2 * pad) / 72, (H - 2 * pad) / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(pad, W - pad)
    ax.set_ylim(H - pad, pad)  # y down, page coordinates as in the PDF
    ax.axis("off")
    gen_top = panel_a(ax, t, recs)
    connector(ax, gen_top)
    panel_b(ax, timeline_events())
    st.save(fig, "fig3")


if __name__ == "__main__":
    main()
