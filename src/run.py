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
        s["resume_prior (ignores the job)"] = rankers.resume_prior(fit, df)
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

    tok, ce, history, sec = cross.finetune(fit, dev, epochs=1 if SMOKE else 3, on_epoch=on_epoch,
                                           log=lambda r: print("ce", r, flush=True))
    for name, df in [("val", val), ("test", test)]:
        scores[name]["cross-encoder, fine-tuned"] = cross.predict(tok, ce, df.jd, df.resume, dev)

    results = {"data": info, "finetune": {"history": history, "train_sec": sec}, "val": {}, "test": {}}
    for name, df in [("val", val), ("test", test)]:
        for k, v in scores[name].items():
            results[name][k] = evaluate(df, v)
            print(name, k, results[name][k], flush=True)
    ft = "cross-encoder, fine-tuned"
    results["comparisons"] = {
        f"{name}: {ft} minus {other}": bootstrap_diff(df, scores[name][ft], scores[name][other])
        for name, df in [("val", val), ("test", test)]
        for other in ["BM25", "BGE-small embeddings", "resume_prior (ignores the job)"]}
    # does the fine-tuned model lean on resume identity? correlation of its test scores with the prior
    results["test_corr_finetuned_vs_prior"] = round(float(np.corrcoef(
        scores["test"][ft], scores["test"]["resume_prior (ignores the job)"])[0, 1]), 3)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / ("metrics_smoke.json" if SMOKE else "metrics.json")).write_text(json.dumps(results, indent=2))
    if not SMOKE:
        from src.plots import ndcg_chart
        ndcg_chart(results, ROOT / "assets" / "ndcg.png")
    print("MATCH_DONE", flush=True)


if __name__ == "__main__":
    main()
