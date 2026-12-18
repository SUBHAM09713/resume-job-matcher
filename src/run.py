"""Run every ranker on the leak-free validation set and the official test set.

Usage:  python -m src.run            (SMOKE=1 for a tiny end-to-end check)
Writes results/metrics.json and assets/ndcg.png.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import cross, rankers
from src.data import leak_free_split, load
from src.metrics import bootstrap_diff, evaluate

ROOT = Path(__file__).resolve().parent.parent
SMOKE = os.environ.get("SMOKE") == "1"


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train, test = load()
    fit, val = leak_free_split(train)
    if SMOKE:
        fit = fit.groupby("jid").head(4).head(200).reset_index(drop=True)
        val = val[val.jid.isin(val.jid.unique()[:6])].reset_index(drop=True)
        test = test[test.jid.isin(test.jid.unique()[:6])].reset_index(drop=True)
    info = {
        "train_pairs": len(train), "test_pairs": len(test),
        "fit_pairs": len(fit), "val_pairs": len(val),
        "val_job_descriptions": int(val.jid.nunique()), "test_job_descriptions": int(test.jid.nunique()),
        "test_resumes_seen_in_train": int(test.rid.isin(set(train.rid)).sum()),
        "test_resumes_seen_in_fit": int(test.rid.isin(set(fit.rid)).sum()),
        "val_resumes_seen_in_fit": int(val.rid.isin(set(fit.rid)).sum()),
        "label_share_test": test.label.value_counts(normalize=True).round(3).to_dict(),
    }
    print(info, flush=True)

    corpus_resumes = pd.unique(pd.concat([train.resume, test.resume]))
    corpus_all = list(corpus_resumes) + list(pd.unique(pd.concat([train.jd, test.jd])))
    scores = {"val": {}, "test": {}}
    for name, df in [("val", val), ("test", test)]:
        s = scores[name]
        s["random"] = np.zeros(len(df))
        # validation: only the leak-free fitting set is known; test: all training labels are
        s["resume_prior (ignores the job)"] = rankers.resume_prior(fit if name == "val" else train, df)
        s["BM25"] = rankers.bm25(df, corpus_resumes)
        s["TF-IDF cosine"] = rankers.tfidf_cosine(df, corpus_all)
        print(name, "lexical done", flush=True)

    for label, model, prefix in [("MiniLM-L6 embeddings", "sentence-transformers/all-MiniLM-L6-v2", ""),
                                 ("BGE-small embeddings", "BAAI/bge-small-en-v1.5",
                                  "Represent this sentence for searching relevant passages: ")]:
        for name, df in [("val", val), ("test", test)]:
            scores[name][label] = rankers.embedding_cosine(df, model, prefix, device=dev)
        print(label, "done", flush=True)

    tok, ce = cross.load(dev)
    for name, df in [("val", val), ("test", test)]:
        scores[name]["cross-encoder, not fine-tuned"] = cross.predict(tok, ce, df.jd, df.resume, dev)
    del ce
    torch.cuda.empty_cache()

    def on_epoch(ep, tok, model):
        return evaluate(val, cross.predict(tok, model, val.jd, val.resume, dev))["ndcg@10"]

    epochs = 1 if SMOKE else 3
    # A: trained on the leak-free fitting set, best epoch chosen on validation
    tok, ce, history, sec = cross.finetune(fit, dev, epochs=epochs, on_epoch=on_epoch,
                                           log=lambda r: print("ce_A", r, flush=True))
    for name, df in [("val", val), ("test", test)]:
        scores[name]["cross-encoder, fine-tuned (A: leak-free pairs)"] = cross.predict(tok, ce, df.jd, df.resume, dev)
    del ce
    torch.cuda.empty_cache()
    # B: trained on every training pair, fixed epochs (no leak-free validation is possible)
    full = train if not SMOKE else train.head(300)
    tok, ce, _, sec_b = cross.finetune(full, dev, epochs=epochs, log=lambda r: print("ce_B", r, flush=True))
    scores["test"]["cross-encoder, fine-tuned (B: all training pairs)"] = cross.predict(tok, ce, test.jd, test.resume, dev)

    results = {"data": info, "finetune": {"A_history": history, "A_train_sec": sec, "B_train_sec": sec_b,
                                          "B_epochs": epochs}, "val": {}, "test": {}}
    for name, df in [("val", val), ("test", test)]:
        for k, v in scores[name].items():
            results[name][k] = evaluate(df, v)
            print(name, k, results[name][k], flush=True)
    A, B = "cross-encoder, fine-tuned (A: leak-free pairs)", "cross-encoder, fine-tuned (B: all training pairs)"
    prior = "resume_prior (ignores the job)"
    results["comparisons"] = {}
    for other in ["BM25", "BGE-small embeddings", "MiniLM-L6 embeddings", "random"]:
        results["comparisons"][f"val: A minus {other}"] = bootstrap_diff(val, scores["val"][A], scores["val"][other])
    for other in ["BM25", "BGE-small embeddings", prior, A]:
        results["comparisons"][f"test: B minus {other}"] = bootstrap_diff(test, scores["test"][B], scores["test"][other])
    results["comparisons"]["test: prior minus BM25"] = bootstrap_diff(test, scores["test"][prior], scores["test"]["BM25"])
    # how much does each fine-tuned model's test ranking follow the job-blind resume prior?
    results["test_corr_with_prior"] = {k: round(float(np.corrcoef(scores["test"][k], scores["test"][prior])[0, 1]), 3)
                                       for k in [A, B, "BM25"]}

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    for name, df in [("val", val), ("test", test)]:
        rows = df[["jid", "rid", "rel"]].copy()
        for k, v in scores[name].items():
            rows[k] = np.asarray(v, dtype=float)
        if not SMOKE:
            rows.to_csv(out / f"scores_{name}.csv.gz", index=False)
    (out / ("metrics_smoke.json" if SMOKE else "metrics.json")).write_text(json.dumps(results, indent=2))
    if not SMOKE:
        from src.plots import ndcg_chart
        ndcg_chart(results, ROOT / "assets" / "ndcg.png")
    print("MATCH_DONE", flush=True)


if __name__ == "__main__":
    main()
