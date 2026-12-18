"""Unsupervised and simple rankers. Each returns one score per (resume, jd) row."""

import re

import numpy as np
import pandas as pd

WORD = re.compile(r"[a-z0-9+#]+")


def tokens(text):
    return WORD.findall(text.lower())


def resume_prior(fit: pd.DataFrame, df: pd.DataFrame):
    """Ignores the job description entirely: the average label this resume got in the
    fitting set. Unseen resumes get the overall average. If this scores well, the benchmark
    is rewarding memory of resumes, not matching."""
    m = fit.groupby("rid").rel.mean()
    return df.rid.map(m).fillna(fit.rel.mean()).to_numpy()


def bm25(df: pd.DataFrame, corpus_resumes):
    """Job description as the query, resumes as documents. IDF comes from every distinct
    resume text (no labels used)."""
    from rank_bm25 import BM25Okapi
    texts = list(corpus_resumes)
    index = {t: i for i, t in enumerate(texts)}
    bm = BM25Okapi([tokens(t) for t in texts])
    out = np.zeros(len(df))
    for jd, g in df.groupby("jd"):
        s = bm.get_scores(tokens(jd))
        out[g.index] = s[[index[r] for r in g.resume]]
    return out


def tfidf_cosine(df: pd.DataFrame, corpus):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english", ngram_range=(1, 2))
    vec.fit(list(corpus))
    r = vec.transform(df.resume)
    j = vec.transform(df.jd)
    return np.asarray(r.multiply(j).sum(axis=1)).ravel()


def chunks(text, size=200):
    w = text.split()
    return [" ".join(w[i:i + size]) for i in range(0, max(len(w), 1), size)]


def embed_texts(model, texts, prefix="", batch_size=64):
    """Long texts are split into 200-word chunks (models read ~256-512 tokens); the text's
    vector is the normalised mean of its chunk vectors."""
    texts = list(texts)
    owner, parts = [], []
    for i, t in enumerate(texts):
        for c in chunks(t):
            owner.append(i)
            parts.append(prefix + c)
    e = model.encode(parts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    owner = np.array(owner)
    out = np.zeros((len(texts), e.shape[1]), dtype=np.float32)
    np.add.at(out, owner, e)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def embedding_cosine(df: pd.DataFrame, model_name: str, query_prefix: str = "", device=None):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name, device=device)
    res = pd.unique(df.resume)
    jds = pd.unique(df.jd)
    er = dict(zip(res, embed_texts(m, res)))
    ej = dict(zip(jds, embed_texts(m, jds, prefix=query_prefix)))
    return np.array([float(er[r] @ ej[j]) for r, j in zip(df.resume, df.jd)])
