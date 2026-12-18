"""Ranking metrics, computed per job description and averaged.

Relevance is graded: Good Fit = 2, Potential Fit = 1, No Fit = 0.
A job description whose candidates are all No Fit has no right answer to rank, so it is
skipped (and counted) rather than scored as 0 or 1.
"""

import numpy as np
import pandas as pd


def dcg(rels, k):
    rels = np.asarray(rels, dtype=float)[:k]
    return float(((2 ** rels - 1) / np.log2(np.arange(2, len(rels) + 2))).sum())


def ndcg(rels_in_rank_order, k):
    ideal = dcg(sorted(rels_in_rank_order, reverse=True), k)
    return dcg(rels_in_rank_order, k) / ideal if ideal > 0 else np.nan


def reciprocal_rank(rels_in_rank_order, target=2):
    hits = np.flatnonzero(np.asarray(rels_in_rank_order) >= target)
    return 1.0 / (hits[0] + 1) if len(hits) else np.nan


def tie_breaker(n, seed=0):
    """Random order among equal scores, shared by every function here."""
    return np.random.default_rng([seed, 7919]).random(n)


def evaluate(df: pd.DataFrame, scores, seed: int = 0) -> dict:
    """df has columns jid and rel; scores is one number per row (higher = better fit).
    Ties are broken at random (fixed seed) so a constant score is not secretly favoured."""
    d = df[["jid", "rel"]].copy()
    d["s"] = np.asarray(scores, dtype=float)
    d["tie"] = tie_breaker(len(d), seed)
    out = {"ndcg@5": [], "ndcg@10": [], "mrr_good": [], "good_in_top5": []}
    n_jd = skipped = 0
    for _, g in d.groupby("jid"):
        n_jd += 1
        if g.rel.max() == 0:
            skipped += 1
            continue
        r = g.sort_values(["s", "tie"], ascending=False).rel.to_numpy()
        out["ndcg@5"].append(ndcg(r, 5))
        out["ndcg@10"].append(ndcg(r, 10))
        rr = reciprocal_rank(r)
        if not np.isnan(rr):
            out["mrr_good"].append(rr)
            out["good_in_top5"].append(float((r[:5] == 2).any()))
    res = {k: round(float(np.mean(v)), 4) for k, v in out.items()}
    res.update({"job_descriptions": n_jd, "skipped_all_no_fit": skipped})
    return res


def bootstrap_diff(df, a, b, metric="ndcg@10", n=1000, seed=0):
    """Resample job descriptions with replacement; 95% interval for metric(a) - metric(b).
    Ties are broken exactly as in `evaluate`."""
    k = int(metric.split("@")[1])
    d = df[["jid", "rel"]].copy()
    d["a"], d["b"] = np.asarray(a, float), np.asarray(b, float)
    d["tie"] = tie_breaker(len(d), seed)
    per = []
    for _, g in d.groupby("jid"):
        if g.rel.max() == 0:
            continue
        ra = g.sort_values(["a", "tie"], ascending=False).rel.to_numpy()
        rb = g.sort_values(["b", "tie"], ascending=False).rel.to_numpy()
        per.append(ndcg(ra, k) - ndcg(rb, k))
    per = np.array(per)
    rng = np.random.default_rng(seed)
    boots = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(n)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean_diff": round(float(per.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}
