"""Weekly judge rating against the team's engineering-behavior rate that week (mean over the conversations started that
week, per 100 messages), one numbered bubble per team-week, with the pooled regression line. Bubbles are moved sideways
just enough not to overlap; the line and statistics use the exact values (statistics: stats_teams.py)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import minimize
from scipy.stats import linregress

import figure_style as st
from release_data import OUTCOME, engineering, team_weeks, teams

INK = "#1F2937"
BUBBLE_D = 27.6  # pt


def load():
    e = engineering().groupby(["team_id", "week"])["score_per_message"].mean().mul(100).rename("eng_score")
    return team_weeks().merge(e.reset_index(), on=["team_id", "week"])


def spread(ax, xs, ys):
    """x positions with no two bubble centers closer than BUBBLE_D, moved as little as possible (least squares)."""
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    x0, y, dist, n = pts[:, 0], pts[:, 1], BUBBLE_D * ax.figure.dpi / 72, len(xs)
    pairs = [(i, j) if x0[i] <= x0[j] else (j, i) for i in range(n) for j in range(i + 1, n)
             if abs(y[i] - y[j]) < dist]
    gap = np.array([np.sqrt(dist ** 2 - (y[i] - y[j]) ** 2) for i, j in pairs])
    A = np.zeros((len(pairs), n))
    for k, (i, j) in enumerate(pairs):
        A[k, j], A[k, i] = 1, -1
    r = minimize(lambda x: ((x - x0) ** 2).sum(), x0, jac=lambda x: 2 * (x - x0), method="SLSQP",
                 constraints={"type": "ineq", "fun": lambda x: A @ x - gap, "jac": lambda x: A},
                 options={"maxiter": 1000})
    assert r.success, r.message
    return ax.transData.inverted().transform(np.column_stack([r.x, y]))[:, 0]


def main():
    st.setup()
    d, t = load(), teams()
    fig, ax = plt.subplots(figsize=(9.2, 8.2))
    ax.set_xlim(d["eng_score"].min() - 5, d["eng_score"].max() + 5)
    ax.set_ylim(0.85, 5.3)
    ax.tick_params(labelsize=15, colors=INK, top=False, right=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("JARVIS Engineering Behaviors per 100 Messages", fontsize=18, color=INK)
    ax.set_ylabel("Weekly Team Performance (1–5)", fontsize=18, color=INK)
    ax.set_title("Engineering behaviors vs. weekly performance", fontsize=18, fontweight="bold", color=INK, pad=12)
    fig.legend(handles=[Line2D([0], [0], marker="o", ls="None", ms=15, mfc=st.TEAM_COLOR[i], mec="white", label=n)
                        for i, n in zip(t["team_id"], t["team"])], loc="lower center", ncol=2, fontsize=15,
               title="Team (number in bubble = week)", title_fontsize=15)
    fig.tight_layout(rect=(0, 0.24, 1, 1))

    fit = linregress(d["eng_score"], d[OUTCOME])
    xl = np.array([d["eng_score"].min(), d["eng_score"].max()])
    ax.plot(xl, fit.intercept + fit.slope * xl, color="#6B7280", lw=1.8, ls="--", zorder=1)
    for x, (_, r) in zip(spread(ax, d["eng_score"].to_numpy(), d[OUTCOME].to_numpy()), d.iterrows()):
        tid = int(r["team_id"])
        ax.scatter(x, r[OUTCOME], s=BUBBLE_D ** 2, color=st.TEAM_COLOR[tid], edgecolor="white", lw=1.5, zorder=3)
        ax.text(x, r[OUTCOME], int(r["week"]), ha="center", va="center_baseline", fontsize=14, fontweight="bold",
                color=st.TEAM_TEXT[tid], zorder=4)
    ax.annotate(f"r = {fit.rvalue:.2f}, p = {fit.pvalue:.3f}, n = {len(d)}", (0.97, 0.03), xycoords="axes fraction",
                ha="right", va="bottom", fontsize=19, color=INK,
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="#D1D5DB"))
    st.save(fig, "fig_engineering_vs_weekly")


if __name__ == "__main__":
    main()
