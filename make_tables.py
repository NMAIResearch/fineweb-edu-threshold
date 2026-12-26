#!/usr/bin/env python3
"""Write the small tables that reproduce.py reads, from the work folder of the full path.

    python make_tables.py [OUT]          OUT defaults to this script's folder

Needs numpy, pandas, pyarrow and tokenizers. The work folder is FINEWEB_EDU_WORK, or ./work beside this script.
It reads:
  work/data/frozen/            full_scores.parquet and full_tokenised_sample.parquet (the frozen files of the
                               crawls of 2013 to 2023, from the Zenodo record)
  work/data/new/               the samples of the crawls of 2024 and 2025 written by sample_new.py
  work/data/score2_files.json  the file list written by list_files.py
  results/                     beside this script: classifier_rows.parquet (classifier_tests.py) and
                               word_tests_new.json (word_tests_new.py)
It asks the Hugging Face data set viewer for the page counts of FineWeb, FineWeb-Edu-score-2 and FineWeb-Edu,
and reads the confusion matrix from the classifier's model card at its commit of 17 November 2024.
The tables hold numbers and the data set's own file and row-group addresses only, no text of any page.
"""
# Written with assistance from Claude, a model of Anthropic.
import csv, json, os, pathlib, re, sys, urllib.request
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
S = pathlib.Path(os.environ.get("FINEWEB_EDU_WORK") or HERE / "work")
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
REVISION = "284663cbb2dabf9bda30d8f8cc49601251ee1631"
UA = {"User-Agent": "research-reader/1.0"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def write(name, head, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    print(f"{name}: {len(rows)} rows, {(OUT / name).stat().st_size:,} bytes")


f32 = lambda v: np.float32(v)
# 1. page counts per crawl, from the data set viewer (exact, from the files' own metadata)
size = {}
for key, ds in (("fineweb", "fineweb"), ("score2", "fineweb-edu-score-2"), ("edu", "fineweb-edu")):
    saved = S / "pages" / {"fineweb": "viewer_size_fineweb.json", "score2": "viewer_size_score2.json", "edu": "viewer_size_fineweb_edu.json"}[key]
    d = json.loads(saved.read_bytes() if saved.exists() else get(f"https://datasets-server.huggingface.co/size?dataset=HuggingFaceFW/{ds}"))
    assert d.get("partial") is False, ds
    size[key] = {c["config"]: c["num_rows"] for c in d["size"]["configs"] if c["config"].startswith("CC-MAIN")}
crawls = sorted(size["score2"])
write("pages_by_crawl.csv", ["crawl", "fineweb_pages", "score2_pages", "fineweb_edu_pages"], [[c, size["fineweb"][c], size["score2"][c], size["edu"][c]] for c in crawls])

# 2. the crawls of 2013 to 2023: counts per crawl from the frozen file of scores
old = pd.read_parquet(S / "data/frozen/full_scores.parquet"); old["dump"] = old["dump"].astype(str)
s = old.score.to_numpy(np.float32); isc = old.int_score.to_numpy(); tok = old.token_count.to_numpy(np.int64)
old = old.assign(kept=isc >= 3, band=(isc >= 3) & (s < 3.0), above=s >= 3.0, tie=s == f32(2.5), lo=s == f32(2.484375), hi=s == f32(2.515625),
                 tk=tok, tk_kept=np.where(isc >= 3, tok, 0), tk_band=np.where((isc >= 3) & (s < 3.0), tok, 0))
g = old.groupby("dump").agg(pages=("score", "size"), kept=("kept", "sum"), band=("band", "sum"), above=("above", "sum"), tie=("tie", "sum"), lo=("lo", "sum"), hi=("hi", "sum"),
                            tk=("tk", "sum"), tk_kept=("tk_kept", "sum"), tk_band=("tk_band", "sum"))
cols = ["crawl", "pages", "kept", "kept_below_3", "score_3_or_more", "at_2_5", "at_2_484375", "at_2_515625", "gpt2_tokens", "gpt2_tokens_kept", "gpt2_tokens_kept_below_3"]
write("older_crawls_scores.csv", cols, [[c, *map(int, r)] for c, r in g[["pages", "kept", "band", "above", "tie", "lo", "hi", "tk", "tk_kept", "tk_band"]].iterrows()])

# 3. the length sample of the older crawls (188,000 pages): lengths in the classifier's tokens, markers taken off
sm = pd.read_parquet(S / "data/frozen/full_tokenised_sample.parquet")
write("older_crawls_lengths.csv", ["crawl", "score", "int_score", "text_tokens"], [[d, repr(float(sc)), int(i), int(b) - 2] for d, sc, i, b in zip(sm.dump.astype(str), sm.score, sm.int_score, sm.bert_tokens)])

# 4 and 5. the crawls of 2024 and 2025: strata and the row groups read
L = json.loads((S / "data/score2_files.json").read_text()); strata, groups = [], []
for c in crawls:
    f = S / "data/new" / f"{c}.strata.json"
    if not f.exists(): continue
    info = json.loads(f.read_text()); design = info.get("design", "one stage: all files")
    for st, n in info["rows_by_stratum"].items(): strata.append([c, st, n, "two stages" if design.startswith("two") else "all files"])
    d = pd.read_parquet(S / "data/new" / f"{c}.numbers.parquet"); sc = d.score.to_numpy(np.float32); ii = d.int_score.to_numpy(); tk = d.token_count.to_numpy(np.int64)
    d = d.assign(kept=ii >= 3, band=(ii >= 3) & (sc < 3.0), above=sc >= 3.0, tie=sc == f32(2.5), lo=sc == f32(2.484375), hi=sc == f32(2.515625),
                 tk=tk, tk_kept=np.where(ii >= 3, tk, 0), tk_band=np.where((ii >= 3) & (sc < 3.0), tk, 0),
                 even=np.round(np.clip(sc, 0, 5)).astype(int) == ii, up=np.floor(np.clip(sc, 0, 5) + 0.5).astype(int) == ii, bf16=(sc.view(np.uint32) & 0xFFFF) == 0)
    a = d.groupby(["stratum", "file", "group"]).agg(pages=("score", "size"), kept=("kept", "sum"), band=("band", "sum"), above=("above", "sum"), tie=("tie", "sum"), lo=("lo", "sum"), hi=("hi", "sum"),
                                                    tk=("tk", "sum"), tk_kept=("tk_kept", "sum"), tk_band=("tk_band", "sum"), even=("even", "sum"), up=("up", "sum"), bf16=("bf16", "sum")).reset_index()
    files = L["files"][c]
    groups += [[c, files[int(r.file)][0], int(r.group), r.stratum, *(int(getattr(r, k)) for k in ("pages", "kept", "band", "above", "tie", "lo", "hi", "tk", "tk_kept", "tk_band", "even", "up", "bf16"))] for r in a.itertuples()]
write("newer_crawls_strata.csv", ["crawl", "stratum", "pages", "design"], strata)
write("newer_crawls_row_groups.csv", ["crawl", "file", "row_group", "stratum", "pages", "kept", "kept_below_3", "score_3_or_more", "at_2_5", "at_2_484375", "at_2_515625",
                                      "gpt2_tokens", "gpt2_tokens_kept", "gpt2_tokens_kept_below_3", "half_to_even_agrees", "half_up_agrees", "bfloat16_values"], groups)

# 6. the length sample of the newer crawls (30,720 pages), counted with the classifier's tokenizer
from tokenizers import Tokenizer
tk_path = S / "hf/hub/models--HuggingFaceFW--fineweb-edu-classifier/snapshots" / REVISION / "tokenizer.json"
if not tk_path.exists():
    from huggingface_hub import hf_hub_download
    hf_hub_download("HuggingFaceFW/fineweb-edu-classifier", "tokenizer.json", revision=REVISION, cache_dir=str(S / "hf/hub"))
tokz = Tokenizer.from_file(str(tk_path)); tokz.no_truncation(); tokz.no_padding(); rows = []
for c in crawls:
    f = S / "data/new" / f"{c}.texts.parquet"
    if not f.exists(): continue
    t = pd.read_parquet(f); t = t[t.in_length_sample]; files = L["files"][c]
    lens = [len(e.ids) - 2 for e in tokz.encode_batch(t.text.tolist())]
    rows += [[c, files[int(fi)][0], int(gr), st, repr(float(sc)), int(ii), int(n)] for fi, gr, st, sc, ii, n in zip(t.file, t.group, t.stratum, t.score, t.int_score, lens)]
write("newer_crawls_lengths.csv", ["crawl", "file", "row_group", "stratum", "score", "int_score", "text_tokens"], rows)

# 7. the classifier tests (float32 on a processor), one row per page, numbers only
R = HERE / "results"; ct = pd.read_parquet(R / "classifier_rows.parquet")
write("classifier_tests.csv", ["test", "group", "crawl", "published_score", "float32_first_window", "float32_last_window", "text_tokens"],
      [[r.test, r.group, r.crawl, repr(float(r.published)), repr(float(r.f32_first)), "" if pd.isna(r.f32_last) else repr(float(r.f32_last)), "" if pd.isna(r.len) else int(r.len)] for r in ct.itertuples()])

# 8. the word tests on the crawls of 2024 and 2025 (results of word_tests_new.py)
wt = json.loads((R / "word_tests_new.json").read_text())
write("word_tests.csv", ["comparison", "pages_per_group", "auc", "sd_across_folds"],
      [[k, wt[k]["n_per_group"], round(wt[k]["auc"], 6), round(wt[k]["sd"], 6)] for k in ("boundary", "null_shuffled", "band", "control")])

# 10. pages per score value: each crawl's sampled file (2013 to 2023) or each kind of row group read (2024 and 2025)
rows = [[c, "file", repr(float(v)), int(n)] for (c, v), n in old.groupby(["dump", "score"]).size().items()]
for c in crawls:
    f = S / "data/new" / f"{c}.numbers.parquet"
    if not f.exists(): continue
    d = pd.read_parquet(f, columns=["score", "stratum"])
    rows += [[c, st, repr(float(v)), int(n)] for (st, v), n in d.groupby(["stratum", "score"]).size().items()]
write("score_counts.csv", ["crawl", "part", "score", "pages_read"], rows)

# 9. the confusion matrix of the classifier's model card (46,867 held-out pages)
card = get(f"https://huggingface.co/HuggingFaceFW/fineweb-edu-classifier/raw/{REVISION}/README.md").decode("utf-8") if not (S / "pages/card_classifier.md").exists() else (S / "pages/card_classifier.md").read_text(encoding="utf-8")
block = card.split("**Confusion matrix**", 1)[1].split("y_pred", 1)[0]
M = [[int(v) for v in re.findall(r"\d+", l)] for l in block.splitlines() if len(re.findall(r"\d+", l)) == 6]
assert len(M) == 6 and sum(map(sum, M)) == 46867
write("card_confusion_matrix.csv", ["llama_rating", *[f"classifier_class_{k}" for k in range(6)]], [[k, *M[k]] for k in range(6)])
