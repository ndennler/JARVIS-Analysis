"""Agreement between the labelers: LLM-LLM (kappa, ICC), human-human and human-LLM. Writes output/stats/agreement_*.csv.

icc_a is ICC(A,1), absolute agreement; icc_c is ICC(C,1), consistency."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score

import release_data as rd


def kappa(a, b) -> float:
    """Cohen's kappa; undefined (nan) if both raters give one and the same constant label."""
    return cohen_kappa_score(a, b) if len(set(a) | set(b)) > 1 else np.nan


def icc(ratings: np.ndarray) -> dict:
    """Two-way, single-rater ICCs of a target x rater matrix (McGraw & Wong): absolute agreement and consistency."""
    x = ratings.astype(float)
    n, k = x.shape
    rows, cols = x.mean(axis=1), x.mean(axis=0)
    ms_r = k * ((rows - x.mean()) ** 2).sum() / (n - 1)
    ms_c = n * ((cols - x.mean()) ** 2).sum() / (k - 1)
    ms_e = ((x - rows[:, None] - cols + x.mean()) ** 2).sum() / ((n - 1) * (k - 1))
    return {"icc_a": (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n),
            "icc_c": (ms_r - ms_e) / (ms_r + (k - 1) * ms_e)}


def llm_llm():
    """Over every labeled conversation, from the counts of each pattern of the five models' labels."""
    counts = pd.read_csv(rd.DATA / "llm_label_pattern_counts.csv")
    kappas, iccs = [], []
    for (scale, behavior), g in counts.groupby(["scale", "behavior"], sort=False):
        labels = g.loc[g.index.repeat(g["n_conversations"]), rd.MODELS]
        iccs.append({"scale": scale, "behavior": behavior, "n": len(labels), **icc(labels.to_numpy())})
        kappas += [{"scale": scale, "model_a": a, "model_b": b, "behavior": behavior, "n": len(labels),
                    "kappa": kappa(labels[a], labels[b]), "agreement": (labels[a] == labels[b]).mean()}
                   for a, b in combinations(rd.MODELS, 2)]
    kappas, iccs = pd.DataFrame(kappas), pd.DataFrame(iccs)
    macro = iccs.groupby("scale", as_index=False)[["icc_a", "icc_c"]].mean().assign(behavior="MACRO_AVERAGE")
    iccs = pd.concat([iccs, macro])
    macro = (kappas.groupby(["scale", "model_a", "model_b"], as_index=False)["kappa"].mean()
             .assign(behavior="MACRO_AVERAGE"))
    rd.save_stats(pd.concat([kappas, macro]), "agreement_llm_llm_kappa.csv")
    rd.save_stats(iccs, "agreement_llm_llm_icc.csv")
    print(iccs[iccs["behavior"] == "MACRO_AVERAGE"].round(3).to_string(index=False))


def pair_rows(scale, name_a, a, name_b, b) -> list[dict]:
    """Per-behavior, macro-average and pooled kappa on the conversations both raters labeled."""
    ids = a.index.intersection(b.index)
    a, b = a.loc[ids], b.loc[ids]
    base = {"scale": scale, "rater_a": name_a, "rater_b": name_b, "n": len(ids)}
    rows = [{**base, "behavior": c, "kappa": kappa(a[c], b[c]), "agreement": (a[c] == b[c]).mean(),
             "rater_a_rate": a[c].mean(), "rater_b_rate": b[c].mean()} for c in a.columns]
    x, y = a.to_numpy().ravel(), b.to_numpy().ravel()
    return rows + [{**base, "behavior": "MACRO_AVERAGE", "kappa": np.nanmean([r["kappa"] for r in rows])},
                   {**base, "behavior": "POOLED", "kappa": kappa(x, y), "agreement": (x == y).mean(),
                    "rater_a_rate": x.mean(), "rater_b_rate": y.mean()}]


def humans():
    rows, totals = [], []
    # "ai_fluency_segments" (40 week-long segments, as in Figure S1) is what the paper reports for AI fluency
    samples = {"ai_fluency_segments": rd.segment_labels(), **{s: rd.sample_labels(s) for s in ("ai_fluency", "engineering")}}
    for scale, labels in samples.items():
        one, two = (labels[a] for a in rd.ANNOTATORS)
        rows += pair_rows(scale, *[v for a in rd.ANNOTATORS for v in (a, labels[a])])
        for a in rd.ANNOTATORS:
            for m in rd.MODELS:
                rows += pair_rows(scale, a, labels[a], m, labels[m])
        models = [labels[m] for m in rd.MODELS]
        majority = (sum(models) / len(models) >= 0.5).astype(int)
        for a in rd.ANNOTATORS:
            rows += pair_rows(scale, a, labels[a], "llm_majority", majority)

        # totals per conversation: annotator vs annotator, and mean annotator vs mean model
        ids = one.index.intersection(two.index)
        t1, t2 = one.loc[ids].sum(axis=1), two.loc[ids].sum(axis=1)
        r, p = pearsonr(t1, t2)
        totals.append({"scale": scale, "comparison": "annotator_1 vs annotator_2", "n": len(ids), "pearson_r": r,
                       "p": p, "icc_a": icc(np.column_stack([t1, t2]))["icc_a"]})
        human = pd.concat([one, two]).groupby(level=0).mean().sum(axis=1)  # one annotator's labels where only one exists
        llm = (sum(models) / len(models)).sum(axis=1).loc[human.index]
        r, p = pearsonr(human, llm)
        totals.append({"scale": scale, "comparison": "mean annotator vs mean LLM", "n": len(human), "pearson_r": r,
                       "p": p})
    rows, totals = pd.DataFrame(rows), pd.DataFrame(totals)
    rd.save_stats(rows, "agreement_human_kappa.csv")
    by = (rows[(rows["rater_b"] == "llm_majority") & ~rows["behavior"].isin(["MACRO_AVERAGE", "POOLED"])]
          .groupby(["scale", "behavior"])["kappa"].mean().rename("mean_kappa").reset_index())
    rd.save_stats(by, "agreement_human_vs_llm_majority_by_behavior.csv")
    print("Annotator vs LLM majority, mean of the two annotators:")
    print(by.groupby("scale")["mean_kappa"].agg(["min", "max", "mean"]).round(3).to_string())
    rd.save_stats(totals, "agreement_human_totals.csv")
    print(rows[rows["behavior"].isin(["MACRO_AVERAGE", "POOLED"])].pivot(
        index=["scale", "rater_a", "rater_b"], columns="behavior", values="kappa").round(3).to_string())
    print(totals.round(3).to_string(index=False))


if __name__ == "__main__":
    llm_llm()
    humans()
