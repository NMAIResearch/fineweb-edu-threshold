#!/usr/bin/env python3
"""The paper's word tests (marginal_test.py) again, on the crawls of 2024 and 2025.

    python word_tests_new.py        writes results/word_tests_new.json

Same features and model as marginal_test.py: single-word TF-IDF (min_df 5, at most 60,000 words,
sublinear), logistic regression, five-fold stratified cross-validation, area under the ROC curve.
Groups come from the text samples of sample_new.py (24 kept-only and 24 cut-only row groups per crawl):
  BOUNDARY  score exactly 2.5 (cut) against 2.515625 (kept, one bfloat16 step higher)
  NULL      the same pair with shuffled labels
  BAND      kept with score below 3.0 against score 3.0 or more (random rows of the length sample)
  CONTROL   score 2.0 or less against 4.0 or more
Each comparison uses equal group sizes, the smaller group's size, at most 15,000.
"""
# Written with assistance from Claude, a model of Anthropic.
import os
import json, pathlib
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

HERE = pathlib.Path(__file__).resolve().parent
S = pathlib.Path(os.environ.get("FINEWEB_EDU_WORK") or pathlib.Path(__file__).resolve().parent / "work")
SEED, CAP = 20260801, 15_000
T = pd.concat([pd.read_parquet(f) for f in sorted((S / "data/new").glob("*.texts.parquet"))], ignore_index=True).drop_duplicates("text")
rng = np.random.default_rng(SEED)
G = {"tie_2.5_cut": T[T.score == 2.5], "next_2.515625_kept": T[T.score == 2.515625],
     "band": T[T.in_length_sample & (T.int_score >= 3) & (T.score < 3)], "above": T[T.in_length_sample & (T.score >= 3)],
     "low_2.0_or_less": T[T.score <= 2.0], "high_4.0_or_more": T[T.score >= 4.0]}


def auc(a, b, shuffle=False):
    n = min(len(G[a]), len(G[b]), CAP)
    xa = G[a].text.to_numpy()[rng.choice(len(G[a]), n, replace=False)].tolist(); xb = G[b].text.to_numpy()[rng.choice(len(G[b]), n, replace=False)].tolist()
    y = np.r_[np.zeros(n), np.ones(n)]
    if shuffle: y = rng.permutation(y)
    pipe = make_pipeline(TfidfVectorizer(lowercase=True, min_df=5, max_features=60_000, strip_accents="unicode", sublinear_tf=True), LogisticRegression(max_iter=2000, C=1.0))
    sc = cross_val_score(pipe, xa + xb, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="roc_auc", n_jobs=5)
    return {"n_per_group": int(n), "auc": float(sc.mean()), "sd": float(sc.std())}


res = {"available": {k: int(len(v)) for k, v in G.items()},
       "crawls": int(T.crawl.nunique()),
       "boundary": auc("tie_2.5_cut", "next_2.515625_kept"),
       "null_shuffled": auc("tie_2.5_cut", "next_2.515625_kept", shuffle=True),
       "band": auc("band", "above"),
       "control": auc("low_2.0_or_less", "high_4.0_or_more")}
(HERE / "results").mkdir(exist_ok=True); (HERE / "results/word_tests_new.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
