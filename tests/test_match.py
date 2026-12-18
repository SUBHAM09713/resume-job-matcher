import numpy as np
import pandas as pd

from src.data import leak_free_split
from src.metrics import bootstrap_diff, evaluate, ndcg, reciprocal_rank


def test_ndcg_perfect_and_reversed():
    assert ndcg([2, 1, 0], 10) == 1.0
    assert ndcg([0, 1, 2], 10) < ndcg([2, 0, 1], 10) < 1.0
    assert np.isnan(ndcg([0, 0, 0], 10))


def test_reciprocal_rank():
    assert reciprocal_rank([0, 1, 2]) == 1 / 3
    assert np.isnan(reciprocal_rank([0, 1, 1]))


def toy(n_jd=30, per=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(n_jd):
        for k in range(per):
            rows.append({"jid": j, "rid": rng.integers(0, 60), "rel": int(rng.integers(0, 3))})
    return pd.DataFrame(rows)


def test_evaluate_oracle_beats_random_and_skips_empty():
    d = toy()
    d.loc[d.jid == 0, "rel"] = 0
    perfect = evaluate(d, d.rel)
    rand = evaluate(d, np.zeros(len(d)))
    assert perfect["ndcg@10"] == 1.0 and perfect["skipped_all_no_fit"] == 1
    assert rand["ndcg@10"] < 0.95


def test_leak_free_split_has_no_shared_jobs_or_resumes():
    d = toy(n_jd=50)
    fit, val = leak_free_split(d)
    assert not set(fit.jid) & set(val.jid)
    assert not set(fit.rid) & set(val.rid)
    assert len(val) > 0 and len(fit) > 0


def test_bootstrap_matches_evaluate_including_ties():
    d = toy(n_jd=40)
    d = d.sort_values("rel").reset_index(drop=True)  # file order worst-first, like a sorted dataset
    good = d.rel.to_numpy() + 0.0
    const = np.zeros(len(d))
    diff = bootstrap_diff(d, good, const)["mean_diff"]
    assert abs(diff - (evaluate(d, good)["ndcg@10"] - evaluate(d, const)["ndcg@10"])) < 1e-3
