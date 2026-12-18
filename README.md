# Resume-job matcher: ranking candidates for a job, and a leak in the benchmark

![tests](https://github.com/SUBHAM09713/resume-job-matcher/actions/workflows/tests.yml/badge.svg)

Given a job description and a pile of resumes, rank the resumes so the good fits come first.
I compared seven rankers, from keyword search to a fine-tuned cross-encoder, on 8,000 resume–job
pairs labelled *Good Fit*, *Potential Fit* or *No Fit*.

The more useful finding is about the benchmark itself. **Its test set reuses 1,758 of its 1,759
resumes from training.** A ranker that never reads the job description, and only remembers how
each resume was labelled before, beats keyword search on the official test. I built a validation
set with new jobs *and* new resumes to measure what actually generalises.

## Data

[cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit):
6,241 training and 1,759 test pairs, with 642 distinct resumes and 351 distinct job descriptions.
Each resume is paired with about 10 jobs on average.

- **Official test:** 71 job descriptions not seen in training. But 476 of its 477 resumes appear in training.
- **Leak-free validation (mine, `src/data.py`):** all pairs of 56 randomly chosen training jobs.
  Every pair whose resume appears in validation is removed from the data used for fitting.
  Validation therefore has new jobs and new resumes. The cost: only **690** of 6,241 training pairs
  survive, because holding out a resume removes all ~10 of its pairs.

**Task and metric:** for each job, rank its candidate resumes. The main metric is NDCG@10 with
graded relevance (Good = 2, Potential = 1, No = 0), averaged over jobs. Jobs where every candidate
is No Fit have nothing to rank and are skipped (6 in validation, 10 in test). Ties are broken at
random, so a constant score is not quietly helped by the file order.

## Rankers

| ranker | what it does |
|---|---|
| random | baseline |
| **resume prior** | **ignores the job entirely**: scores each resume by its average label in the training data |
| BM25 | keyword search, job as the query |
| TF-IDF cosine | word-overlap similarity |
| MiniLM-L6 / BGE-small embeddings | pretrained sentence embeddings, cosine similarity. Long texts are split into 200-word chunks and averaged |
| cross-encoder, not fine-tuned | `ms-marco-MiniLM-L6-v2`, trained for web search, reads job + resume together |
| cross-encoder, fine-tuned **A** | the same model fine-tuned on the 690 leak-free pairs; best epoch chosen on validation |
| cross-encoder, fine-tuned **B** | the same model fine-tuned on all 6,241 training pairs (3 epochs, no leak-free validation possible) |

## Results

![NDCG@10 per ranker](assets/ndcg.png)

NDCG@10 (higher is better; 1.0 = perfect ranking):

| ranker | validation: new jobs **and** new resumes | official test: new jobs, seen resumes |
|---|---|---|
| random | 0.536 | 0.564 |
| **resume prior (ignores the job)** | 0.536 *(nothing to remember)* | **0.692** |
| BM25 | 0.717 | 0.625 |
| TF-IDF cosine | 0.735 | 0.655 |
| BGE-small embeddings | 0.731 | 0.682 |
| MiniLM-L6 embeddings | 0.735 | 0.706 |
| cross-encoder, not fine-tuned | 0.685 | 0.646 |
| **cross-encoder, fine-tuned A** (690 leak-free pairs) | **0.781** | 0.705 |
| cross-encoder, fine-tuned B (all 6,241 pairs) | – | **0.745** |

Paired bootstrap over job descriptions (1,000 resamples), 95% intervals for the NDCG@10 difference:

| comparison | difference | 95% interval |
|---|---|---|
| validation: fine-tuned A vs BM25 | +0.065 | +0.007 to +0.124 |
| validation: fine-tuned A vs MiniLM embeddings | +0.046 | +0.002 to +0.085 |
| validation: fine-tuned A vs BGE embeddings | +0.050 | +0.001 to +0.100 |
| test: resume prior vs BM25 | +0.067 | −0.005 to +0.140 |
| test: fine-tuned B vs resume prior | +0.053 | −0.004 to +0.111 |
| test: fine-tuned B vs fine-tuned A | +0.040 | −0.005 to +0.087 |

## What this shows

1. **The benchmark rewards remembering resumes.** The resume prior never looks at the job.
   It scores 0.536 on validation, the same as random, because those resumes are new. On the
   official test, where it has seen every resume before, it scores 0.692. That is ahead of BM25
   (0.625) and TF-IDF (0.655). The interval for that lead just touches zero, so it ties or beats them.
   A high score on this test set does not by itself show a model can match resumes to jobs.

2. **Fine-tuning helps, measured honestly.** On new jobs *and* new resumes, the cross-encoder
   fine-tuned on just 690 pairs is the best ranker (0.781). It beats BM25 by 0.065, and both
   embedding models by about 0.05, with intervals that exclude zero, if only narrowly. With so few
   leak-free pairs, that is a modest but real gain.

3. **Off-the-shelf relevance is not job fit.** The same cross-encoder *before* fine-tuning
   (trained for web search) is worse than plain BM25 (0.685 vs 0.717). Knowing that a passage
   answers a query is a different skill from judging whether a person fits a role.

4. **The model trained on everything partly learns the leak.** Model B tops the official test
   (0.745), but its lead over the job-blind prior is not significant (+0.053, interval includes
   zero). Its test scores also correlate 0.36 with the prior, against 0.13 for model A and 0.02 for
   BM25. So some of what B learned is "which resumes tend to be good", not "which resume fits this job".

5. **Embeddings travel better than keywords.** From validation to test, BM25 drops 0.09 and
   TF-IDF 0.08, while MiniLM drops 0.03. Whatever differs between the validation and test jobs,
   matching on meaning held up better than matching on exact words.

## Limitations

- One training run per cross-encoder. Seed-to-seed variation was not measured.
- The dataset has no card, so how the labels were made (people, rules or a model) and how
  *Good* was told apart from *Potential* fit is unknown.
- Model A learned from 690 pairs. Its edge over embeddings would likely grow with more leak-free
  data, but I can't show that here.
- Resumes and job descriptions are truncated to 512 tokens together in the cross-encoder. Embeddings
  read everything, chunked.

## Run it

```bash
pip install -r requirements.txt
python -m src.run      # downloads the data, ~12 min on a 4 GB GPU (SMOKE=1 for a quick check)
pytest -q
```

Writes `results/metrics.json`, per-row scores in `results/scores_*.csv.gz`, and the chart.

```
src/data.py      loading, leak-free validation split
src/metrics.py   NDCG, MRR, paired bootstrap over job descriptions
src/rankers.py   resume prior, BM25, TF-IDF, embeddings
src/cross.py     cross-encoder fine-tuning and scoring (plain PyTorch)
src/run.py       everything above, end to end
```
