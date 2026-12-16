"""
Figure 2 (plot): cumulative words the students sent JARVIS per day, one line per team. Teams that withdrew stop at
their last active day. The paper's figure also has a panel of design renders and test photographs above this plot;
those images aren't data and aren't included here (test dates and costs are in data/hardware_tests.csv).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

import figure_style as st
from release_data import DATA

# --- geometry, points from the top-left of a 612 x 792 page (cropped when saved) ---
PAGE_W, PAGE_H = 612.0, 792.0
X_DAY0, X_DAY28 = 129.62, 411.98  # axes frame left/right = day 0 / day 28
Y_TOP, Y_BOTTOM = 268.85, 399.82  # axes frame top/bottom = 100,000 / 0 words
Y_MAX = 100_000
PT_PER_DAY = (X_DAY28 - X_DAY0) / 28
PT_PER_WORD = (Y_BOTTOM - Y_TOP) / Y_MAX

CURVE_LW = 1.0           # pt, as the traced curves
NAME_FS = 8              # inline curve labels
VALUE_FS = 7             # end values
VALUE_GAP_X = 3.0        # pt from a curve's end to its value (right-edge values)
VALUE_MIN_GAP = 7.75     # pt between stacked right-edge values (67,760 over 66,861)
VALUE_BOX_PAD = 1.65     # pt of white above/below an end value that crosses the frame
CAP_HEIGHT = 0.689       # Palatino (P052) cap height / font size: values are centered on their caps
# end values of curves that stop mid-plot (dropped-out teams): (dx, dy) pt from the end, dy up --
# (98,289 sits on the top axis line, 39,353 just right of the end)
MID_VALUE_OFFSET = {4: (2.2, 2.3), 2: (2.35, 1.4)}
# inline names: (team, day the label starts at, baseline offset above the curve in pt)
NAME_SPOTS = [
    (2, 1.3, 1.8),     # apprentices, up the day 1-4 rise (from where it's the top curve)
    (4, 8.95, 1.8),    # generalists, up the day 8-12 climb
    (5, 14.9, 1.8),    # vibe engineers
    (6, 15.95, 1.8),    # journeymen
    (3, 8.9, 1.8),     # gearheads
    (1, 22.8, 1.8),    # experts
]
SMOOTH_SIGMA = 7.0       # pt; the path the inline names follow is the curve smoothed this much

WEEK_LW = 0.5


def day_to_pt(day):
    return X_DAY0 + np.asarray(day, float) * PT_PER_DAY


def words_to_pt(words):
    """Words -> PDF y in points (from the top of the page)."""
    return Y_BOTTOM - np.asarray(words, float) * PT_PER_WORD


def pt_to_data(x_pt, y_pt):
    return (np.asarray(x_pt) - X_DAY0) / PT_PER_DAY, (Y_BOTTOM - np.asarray(y_pt)) / PT_PER_WORD


# ------------------------------------------------------------------ text along a curve
_T2P = TextToPath()
_FONT_FILE = None  # the font rcParams resolve to (P052 for Palatino), set in main()


def _advance(s: str, prop: FontProperties) -> float:
    """Advance width of s in points (kerning included)."""
    if not s:
        return 0.0
    w, _, _ = _T2P.get_text_width_height_descent(s, prop, ismath=False)
    return w


def _smoothed_path(x_pt, y_up):
    """Curve resampled every 0.25 pt of arc length, then Gaussian-smoothed (sigma SMOOTH_SIGMA pt),
    in points with y up. Returns (points, cumulative arc length)."""
    p = np.column_stack([x_pt, y_up])
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 0])
    p, s = p[keep], s[keep]
    su = np.arange(0, s[-1], 0.25)
    pu = np.column_stack([np.interp(su, s, p[:, 0]), np.interp(su, s, p[:, 1])])
    k = int(4 * SMOOTH_SIGMA / 0.25)
    w = np.exp(-0.5 * (np.arange(-k, k + 1) * 0.25 / SMOOTH_SIGMA) ** 2)
    w /= w.sum()
    padded = np.vstack([np.repeat(pu[:1], k, 0), pu, np.repeat(pu[-1:], k, 0)])
    ps = np.column_stack([np.convolve(padded[:, i], w, mode="valid") for i in range(2)])
    ss = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(ps, axis=0).T))])
    return ps, ss


def text_along_curve(ax, text, days, words, start_day, offset, color="black", fontsize=NAME_FS):
    """Set text letter by letter along the curve: the
    baseline runs `offset` pt above the curve (on its left-hand side, going right), parallel to
    the curve smoothed by SMOOTH_SIGMA, starting where the curve passes start_day; each letter is
    rotated to the baseline's local direction. Letters are spaced along that baseline, so they
    keep their normal spacing on the inside of a bend."""
    prop = FontProperties(fname=str(st.TEAM_FONT_FILE), size=fontsize)  # team names: small caps
    path, _ = _smoothed_path(day_to_pt(days), PAGE_H - words_to_pt(words))
    i0 = np.argmin(np.abs(path[:, 0] - day_to_pt(start_day)))
    tan = np.gradient(path, axis=0)
    tan /= np.hypot(*tan.T)[:, None]
    base = path + offset * np.column_stack([-tan[:, 1], tan[:, 0]])  # parallel curve (the baseline)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(base, axis=0).T))])
    for i, ch in enumerate(text):
        if ch == " ":
            continue
        sc = s[i0] + _advance(text[:i], prop) + _advance(ch, prop) / 2  # arc length at the letter's center
        j = min(np.searchsorted(s, sc), len(s) - 1)
        j0, j1 = max(j - 6, 0), min(j + 6, len(s) - 1)  # direction over ~3 pt of baseline
        ang = np.degrees(np.arctan2(*(base[j1] - base[j0])[::-1]))
        dx, dy = pt_to_data(np.interp(sc, s, base[:, 0]), PAGE_H - np.interp(sc, s, base[:, 1]))
        ax.text(dx, dy, ch, fontproperties=prop, color=color, rotation=ang, rotation_mode="anchor",
                ha="center", va="baseline", zorder=6, clip_on=False)


# ------------------------------------------------------------------ end values
def _spread(ys, min_gap):
    """Push sorted y positions (pt, increasing) apart to at least min_gap, keeping each cluster
    centered on its mean."""
    ys = list(ys)
    clusters = [[y] for y in ys]
    merged = True
    while merged:
        merged = False
        out = [clusters[0]]
        for c in clusters[1:]:
            prev = out[-1]
            prev_top = np.mean(prev) + (len(prev) - 1) * min_gap / 2
            c_bot = np.mean(c) - (len(c) - 1) * min_gap / 2
            if c_bot - prev_top < min_gap:
                out[-1] = prev + c
                merged = True
            else:
                out.append(c)
        clusters = out
    res = []
    for c in clusters:
        m = np.mean(c)
        res += [m + (i - (len(c) - 1) / 2) * min_gap for i in range(len(c))]
    return res


def value_label(ax, x_pt, y_center_pt, value):
    """End value, 7 pt, left edge at x_pt, its cap height centered on y_center_pt. Where it lies
    across the axes frame it gets a white box (1.8 pt left, 1.1 pt right,
    1.65 pt above the caps and below the baseline) that interrupts the frame line under it."""
    text = f"{value:,.0f}"
    prop = FontProperties(fname=_FONT_FILE, size=VALUE_FS)
    baseline = y_center_pt + CAP_HEIGHT * VALUE_FS / 2
    ax.text(*pt_to_data(x_pt, baseline), text, fontproperties=prop, ha="left", va="baseline", zorder=7,
            clip_on=False)
    x0, x1 = x_pt - 1.8, x_pt + _advance(text, prop) + 1.1
    y0, y1 = baseline - CAP_HEIGHT * VALUE_FS - VALUE_BOX_PAD, baseline + VALUE_BOX_PAD
    if x0 < X_DAY28 < x1 or y0 < Y_TOP < y1:
        (dx0, dx1), (dy1, dy0) = pt_to_data([x0, x1], [y0, y1])
        ax.add_patch(Rectangle((dx0, dy0), dx1 - dx0, dy1 - dy0, facecolor="white", edgecolor="none",
                               zorder=6.5, clip_on=False))


# ------------------------------------------------------------------ the plot
def draw_plot(daily) -> plt.Figure:
    fig = plt.figure(figsize=(PAGE_W / 72, PAGE_H / 72))
    ax = fig.add_axes([X_DAY0 / PAGE_W, 1 - Y_BOTTOM / PAGE_H,
                       (X_DAY28 - X_DAY0) / PAGE_W, (Y_BOTTOM - Y_TOP) / PAGE_H])
    st.box_axes(ax, grid=False)
    ax.set_xlim(0, 28)
    ax.set_ylim(0, Y_MAX)
    ax.xaxis.set_major_locator(MultipleLocator(7))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(FixedLocator(np.arange(0, Y_MAX + 1, 20_000)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    # ticks: 2.86 pt majors, 1 pt day minors on x, no minors on y
    ax.tick_params(which="major", length=2.86, width=0.5)
    ax.tick_params(which="minor", length=1.0, width=0.5)
    ax.tick_params(axis="x", which="major", pad=4.2)
    ax.tick_params(axis="y", which="major", pad=2.8)
    ax.tick_params(axis="y", which="minor", left=False, right=False)

    for day in (7, 14, 21):  # week lines
        ax.axvline(day, color=st.GUIDE_GREEN, lw=WEEK_LW, zorder=1)

    series = {}
    for tid in st.TEAM_ORDER:
        t = daily[daily["team_id"] == tid].sort_values("day")
        days, words = t["day"].to_numpy(float), t["cumulative_words"].to_numpy(float)
        series[tid] = (days, words)
        ax.plot(days, words, color=st.TEAM_COLOR[tid], lw=CURVE_LW, solid_joinstyle="round",
                solid_capstyle="butt", zorder=3, clip_on=False)

    for tid, start_day, offset in NAME_SPOTS:
        text_along_curve(ax, st.TEAM_NAME[tid], *series[tid], start_day, offset)

    last_day = max(d[-1] for d, _ in series.values())
    right = sorted(((words_to_pt(w[-1]), tid) for tid, (d, w) in series.items() if d[-1] == last_day),
                   key=lambda p: p[0])
    for y_c, (_, tid) in zip(_spread([y for y, _ in right], VALUE_MIN_GAP), right):
        value_label(ax, day_to_pt(last_day) + VALUE_GAP_X, y_c, series[tid][1][-1])
    for tid, (d, w) in series.items():
        if d[-1] != last_day:
            ox, oy = MID_VALUE_OFFSET.get(tid, (2.3, 1.5))
            value_label(ax, day_to_pt(d[-1]) + ox, words_to_pt(w[-1]) - oy, w[-1])

    # axis titles
    fig.text(((X_DAY0 + X_DAY28) / 2 + 1.8) / PAGE_W, 1 - 423.09 / PAGE_H, "time   (days)",
             fontsize=st.LABEL_FS, ha="center", va="baseline")
    fig.text(95.5 / PAGE_W, 1 - 331.82 / PAGE_H, "cumulative words sent", fontsize=st.LABEL_FS,
             rotation=90, rotation_mode="anchor", ha="center", va="baseline")
    return fig


def main():
    global _FONT_FILE
    st.setup()
    _FONT_FILE = findfont(FontProperties(family=plt.rcParams["font.family"]))
    daily = pd.read_csv(DATA / "daily_words.csv")
    st.save(draw_plot(daily), "fig2")


if __name__ == "__main__":
    main()
