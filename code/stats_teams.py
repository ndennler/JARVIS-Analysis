"""Every team-level and team-week statistic. Writes output/stats/*.csv."""
import warnings
from itertools import combinations, permutations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2, f_oneway, kruskal, mannwhitneyu, pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests

import release_data as rd
from fig_engineering_vs_weekly import load as engineering_team_weeks

Y = rd.OUTCOME
STATUS = {1: "Top-ranked", 3: "Top-ranked", 6: "Mid-ranked", 5: "Mid-ranked", 4: "Withdrew", 2: "Withdrew"}


def exact_spearman(x, y) -> dict:
    """Spearman rho with exact permutation p-values; one-sided = positive association (the pre-specified direction)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = spearmanr(x, y).statistic
    null = np.array([spearmanr(x, p).statistic for p in permutations(y)])
    return {"spearman_rho": rho, "p_one_sided": (null >= rho - 1e-12).mean(),
            "p_two_sided": (np.abs(null) >= abs(rho) - 1e-12).mean()}


def mixed(formula, d):
    """Linear mixed model, random intercept per team, maximum likelihood."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # few clusters: convergence warnings are expected
        return smf.mixedlm(formula, d, groups=d["team_id"]).fit(reml=False, method="powell")


def associations() -> pd.DataFrame:
    """Expertise, message volume, AI cost, engineering behaviors and survey ratings against performance."""
    team, weeks, rows = rd.teams(), rd.team_weeks(), []

    def add(analysis, test, n, estimate, p):
        rows.append({"analysis": analysis, "test": test, "n": n, "estimate": estimate, "p": p})

    expertise = team["engineering_composite"]
    for name, outcome in (("final placement", -team["final_rank"]), ("mean weekly rating", team["mean_judge_score"])):
        s = exact_spearman(expertise, outcome)
        add(f"expertise vs {name}", "Spearman rho, exact one-sided p", 6, s["spearman_rho"], s["p_one_sided"])
        add(f"expertise vs {name}", "Spearman rho, exact two-sided p", 6, s["spearman_rho"], s["p_two_sided"])
    d = weeks.merge(team[["team_id", "engineering_composite"]].rename(columns={"engineering_composite": "expertise"}))
    fit = mixed(f"{Y} ~ expertise", d)
    add("expertise vs weekly rating", "mixed model beta", len(d), fit.params["expertise"], fit.pvalues["expertise"])

    add("messages vs weekly rating", "Pearson r", len(weeks), *pearsonr(weeks["n_messages"], weeks[Y]))
    add("AI cost vs weekly rating", "Pearson r", len(weeks), *pearsonr(weeks["ai_cost_usd"], weeks[Y]))
    add("log10 AI cost vs weekly rating", "Pearson r", len(weeks), *pearsonr(np.log10(weeks["ai_cost_usd"]), weeks[Y]))

    e = engineering_team_weeks()
    e["between"] = e.groupby("team_id")["eng_score"].transform("mean")
    e["within"] = e["eng_score"] - e["between"]
    name = "engineering behaviors vs weekly rating"
    add(name, "Pearson r", len(e), *pearsonr(e["eng_score"], e[Y]))
    add(name, "Spearman rho", len(e), *spearmanr(e["eng_score"], e[Y]))
    fit = mixed(f"{Y} ~ eng_score", e)
    add(name, "mixed model beta", len(e), fit.params["eng_score"], fit.pvalues["eng_score"])
    fit = mixed(f"{Y} ~ within + between", e)
    add(name, "mixed model beta, within team", len(e), fit.params["within"], fit.pvalues["within"])
    add(name, "mixed model beta, between teams", len(e), fit.params["between"], fit.pvalues["between"])

    rates = rd.fluency_vs_engineering().merge(team[["team_id", "mean_judge_score"]])
    add("engineering behaviors vs mean weekly rating", "Spearman rho", 6,
        *spearmanr(rates["engineering"], rates["mean_judge_score"]))
    s = exact_spearman(rates["fluency"], rates["engineering"])
    add("AI fluency vs engineering behaviors", "Spearman rho, exact two-sided p", 6, s["spearman_rho"],
        s["p_two_sided"])

    survey = pd.read_csv(rd.DATA / "survey_team_means.csv").merge(team[["team_id", "final_rank", "mean_judge_score"]])
    for item in ("perceived_ease_of_use", "perceived_usefulness", "trust_outputs"):
        add(f"{item} vs mean weekly rating", "Spearman rho", 6, *spearmanr(survey[item], survey["mean_judge_score"]))
        add(f"{item} vs final placement", "Spearman rho", 6, *spearmanr(survey[item], -survey["final_rank"]))
    return pd.DataFrame(rows)


MEASURES = [  # (name, conversations, column)
    ("ai_fluency", "fluency", "score_per_message"),
    ("ai_fluency_behaviors_per_message", "fluency", "behaviors_per_message"),
    ("engineering", "engineering", "score_per_message"),
    ("engineering_behaviors_per_message", "engineering", "behaviors_per_message"),
    *[(f"engineering_{s}", "engineering", f"{s}_per_message") for s in rd.SUBSCALES],
]


def team_differences(data) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Differences between the six teams: ANOVA and Kruskal-Wallis, then pairwise Mann-Whitney U (BH-FDR)."""
    omnibus, pairs = [], []
    names = rd.teams().set_index("team_id")["team"]
    for name, source, col in MEASURES:
        g = {t: v.to_numpy() for t, v in data[source].groupby("team_id")[col]}
        f, pf = f_oneway(*g.values())
        h, ph = kruskal(*g.values())
        omnibus.append({"measure": name, "n_conversations": len(data[source]), "anova_f": f, "anova_p": pf,
                        "kruskal_h": h, "kruskal_p": ph})
        rows = [{"measure": name, "team_a": names[a], "team_b": names[b], "n_a": len(g[a]), "n_b": len(g[b]),
                 "mean_a": g[a].mean(), "mean_b": g[b].mean(),
                 **dict(zip(("u_stat", "p_value"), mannwhitneyu(g[a], g[b], alternative="two-sided")))}
                for a, b in combinations(sorted(g), 2)]
        p = pd.DataFrame(rows)
        p["q_value"] = multipletests(p["p_value"], method="fdr_bh")[1]
        pairs.append(p.sort_values("p_value"))
    return pd.DataFrame(omnibus), pd.concat(pairs)


def status_differences(data) -> pd.DataFrame:
    """Top-ranked, mid-ranked and withdrawn teams (two each): likelihood-ratio tests of mixed models with a random
    intercept per team. Pairwise p values are BH-FDR corrected within a measure."""
    rows = []
    for name, source, col in MEASURES[:4]:
        d = data[source][["team_id", col]].rename(columns={col: "score"})
        d["status"] = d["team_id"].map(STATUS)
        block = []
        for groups in (tuple(dict.fromkeys(STATUS.values())), *combinations(dict.fromkeys(STATUS.values()), 2)):
            s = d[d["status"].isin(groups)]
            lr = 2 * (mixed("score ~ C(status)", s).llf - mixed("score ~ 1", s).llf)
            block.append({"measure": name, "groups": " vs ".join(groups), "chi2": lr, "df": len(groups) - 1,
                          "p_value": chi2.sf(lr, len(groups) - 1)})
        block = pd.DataFrame(block)
        block.loc[1:, "q_value"] = multipletests(block.loc[1:, "p_value"], method="fdr_bh")[1]
        rows.append(block)
    return pd.concat(rows)


def main():
    pd.set_option("display.width", 200)
    a = associations()
    print(a.round(4).to_string(index=False))
    rd.save_stats(a, "performance_associations.csv")
    data = {"fluency": rd.fluency(), "engineering": rd.engineering()}
    omnibus, pairs = team_differences(data)
    print(omnibus.round(5).to_string(index=False))
    rd.save_stats(omnibus, "team_differences_omnibus.csv")
    rd.save_stats(pairs, "team_differences_pairwise.csv")
    rd.save_stats(status_differences(data), "status_group_differences.csv")
    rd.save_stats(rd.fluency_vs_engineering(), "fig6_team_means.csv")
    m = rd.subscale_matrix().mul(100).rename_axis("subscale").reset_index()
    rd.save_stats(m.rename(columns={t: f"team_{t}" for t in rd.TEAM_ORDER}), "fig7_subscale_rates_per_100_messages.csv")


if __name__ == "__main__":
    main()
