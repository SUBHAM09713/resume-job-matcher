"""Resume / job-description pairs labelled No Fit, Potential Fit or Good Fit.

Source: cnamuangtoun/resume-job-description-fit on the Hugging Face Hub
(6,241 training pairs, 1,759 test pairs).

The task here is ranking: for one job description, order its candidate resumes so the
good fits come first. That is what a recruiter's screen does, so every metric is computed
per job description and then averaged.

Leakage note: the official test set shares no job descriptions with training, but 476 of its
477 resumes also appear in training. `leak_free_split` builds a validation set where both the
job descriptions AND the resumes are unseen, by dropping from the fitting set every pair whose
resume is in validation.
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE = ("https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit/"
        "resolve/refs%2Fconvert%2Fparquet/default/")
LABELS = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}
CACHE = Path(__file__).resolve().parent.parent / "data"


def load():
    CACHE.mkdir(exist_ok=True)
    out = []
    for split in ["train", "test"]:
        f = CACHE / f"{split}.parquet"
        if not f.exists():
            pd.read_parquet(BASE + f"{split}/0000.parquet").to_parquet(f)
        d = pd.read_parquet(f).rename(columns={"resume_text": "resume", "job_description_text": "jd"})
        d["rel"] = d["label"].map(LABELS).astype(int)
        out.append(d)
    tr, te = out
    ids = {t: i for i, t in enumerate(pd.unique(pd.concat([tr.resume, te.resume])))}
    jids = {t: i for i, t in enumerate(pd.unique(pd.concat([tr.jd, te.jd])))}
    for d in (tr, te):
        d["rid"] = d.resume.map(ids)
        d["jid"] = d.jd.map(jids)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def leak_free_split(train: pd.DataFrame, val_frac: float = 0.2, seed: int = 0):
    """Validation = all pairs of a random 20% of job descriptions.
    Fitting set = remaining pairs whose resume never appears in validation."""
    jds = train.jid.unique()
    rng = np.random.default_rng(seed)
    val_j = set(rng.choice(jds, int(len(jds) * val_frac), replace=False))
    val = train[train.jid.isin(val_j)]
    rest = train[~train.jid.isin(val_j)]
    fit = rest[~rest.rid.isin(set(val.rid))]
    return fit.reset_index(drop=True), val.reset_index(drop=True)
