"""Cross-encoder: reads the job description and the resume together and outputs one score.

Starts from cross-encoder/ms-marco-MiniLM-L6-v2 (trained for web search relevance) and is
fine-tuned on the labelled pairs. Target = label / 2 (0, 0.5, 1), binary cross-entropy on
the logit. Plain PyTorch.
"""

import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"


def load(device):
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE).to(device)
    return tok, model


def _batches(tok, jds, resumes, y=None, bs=16, max_len=512, shuffle=False, seed=0):
    idx = np.arange(len(jds))
    if shuffle:
        idx = np.random.default_rng(seed).permutation(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        # job description first; "longest_first" trims whichever side is longer
        enc = tok([jds[k] for k in j], [resumes[k] for k in j], truncation="longest_first",
                  max_length=max_len, padding=True, return_tensors="pt")
        if y is not None:
            enc["labels"] = torch.tensor(y[j], dtype=torch.float32)
        yield enc


@torch.no_grad()
def predict(tok, model, jds, resumes, device, bs=64):
    model.eval()
    out = []
    for enc in _batches(tok, list(jds), list(resumes), bs=bs):
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(**enc).logits.float().squeeze(-1).cpu().numpy())
    return np.concatenate(out)


def finetune(fit, device, epochs=3, lr=2e-5, bs=16, seed=0, on_epoch=None, log=print):
    """on_epoch(epoch, tok, model) is called after each epoch and may return a score;
    the weights from the best-scoring epoch are kept."""
    torch.manual_seed(seed)
    tok, model = load(device)
    jds, res = list(fit.jd), list(fit.resume)
    y = fit.rel.to_numpy() / 2.0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(jds) + bs - 1) // bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, best_state, history, t0 = -1.0, None, [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for i, enc in enumerate(_batches(tok, jds, res, y, bs=bs, shuffle=True, seed=seed + ep)):
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = enc.pop("labels")
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits.float(), labels)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if i % 100 == 0:
                log({"epoch": ep, "step": i, "loss": round(loss.item(), 4), "sec": round(time.time() - t0)})
        score = on_epoch(ep, tok, model) if on_epoch else ep
        history.append({"epoch": ep, "val_score": score})
        log({"epoch_done": ep, "val_score": score})
        if score > best:
            best = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return tok, model, history, round(time.time() - t0, 1)
