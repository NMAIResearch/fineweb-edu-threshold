#!/usr/bin/env python3
"""Work out the figures of the paper from the enclosed tables and compare them with the printed ones.

    python3 reproduce.py

Python 3 and its standard library only; run it in the folder that holds the CSV tables. It ends with one line that
says whether all figures agree, and with exit status 1 if any does not.

Not covered, because the tables cannot hold them: the figures read in sources (the model card's F1 of 82%, the
counts of rated pages, the study's figures, the cards' wording), the length of the rating prompt (it needs the
text of the published ratings), and the word tests, whose areas under the curve are results of word_tests_new.py
and are only compared with the text here.
"""
# Written with assistance from Claude, a model of Anthropic.
import csv, math, random, statistics, sys

R = lambda name: list(csv.DictReader(open(name, encoding="utf-8")))
CHECKS = []


def check(label, got, printed, digits=1):
    ok = round(got, digits) == round(printed, digits) if isinstance(printed, float) else got == printed
    CHECKS.append((ok, label, got, printed))
    shown = f"{got:.{digits}f}" if isinstance(printed, float) else f"{got}"
    print(f"  {label}: {shown}" + ("" if ok else f"   DIFFERENT, the paper prints {printed}"))


print("Rules: a page is kept if its score, rounded half to even, is 3 or more; kept only by rounding means a score above 2.5 and below 3.0;"
      " the classifier reads the first 510 tokens of text.")


def decide(x):      # the published rule: int(round(clip(score, 0, 5))) >= 3, Python rounds half to even
    return int(round(max(0.0, min(float(x), 5.0)))) >= 3


pct = lambda a, b: a / b * 100
year = lambda crawl: int(crawl.split("-")[2])

# ---------------------------------------------------------------- page counts, all 110 crawls (exact)
P = {r["crawl"]: {k: int(v) for k, v in r.items() if k != "crawl"} for r in R("pages_by_crawl.csv")}
fw, s2, edu = (sum(p[k] for p in P.values()) for k in ("fineweb_pages", "score2_pages", "fineweb_edu_pages"))
check("crawls", len(P), 110)
check("pages in FineWeb, billion", fw / 1e9, 25.9)
check("pages in FineWeb-Edu, billion", edu / 1e9, 1.53, 2)
check("FineWeb-Edu as % of FineWeb's pages", pct(edu, fw), 5.9)
check("left out, % of FineWeb's pages", 100 - pct(edu, fw), 94.1)

# ---------------------------------------------------------------- crawls of 2013 to 2023: one file each
O = {r["crawl"]: {k: int(v) for k, v in r.items() if k != "crawl"} for r in R("older_crawls_scores.csv")}
tot = lambda k: sum(o[k] for o in O.values())
check("older crawls", len(O), 94)
check("pages in the 94 files", tot("pages"), 84005795)
# one method for every group of crawls: each crawl counts with its exact kept and cut pages, its sample gives the shares within them
kept_c = lambda c: P[c]["fineweb_edu_pages"]; cut_c = lambda c: P[c]["score2_pages"] - P[c]["fineweb_edu_pages"]
o_s2 = sum(P[c]["score2_pages"] for c in O); o_edu = sum(kept_c(c) for c in O)
o_band = sum(O[c]["kept_below_3"] / O[c]["kept"] * kept_c(c) for c in O)
o_tk = sum(O[c]["gpt2_tokens_kept"] / O[c]["kept"] * kept_c(c) for c in O); o_tb = sum(O[c]["gpt2_tokens_kept_below_3"] / O[c]["kept"] * kept_c(c) for c in O)
check("older: kept below 3, % of kept", pct(o_band, o_edu), 57.2)
check("older: tokens of those, % of kept tokens", pct(o_tb, o_tk), 56.0)
check("older: kept at 3.0 or more, % of kept", pct(o_edu - o_band, o_edu), 42.8)
check("older: cut, % of score-2 pages", pct(o_s2 - o_edu, o_s2), 78.4)
check("older: kept only by rounding, % of pages", pct(o_band, o_s2), 12.4)
check("older: 3.0 or more, % of pages", pct(o_edu - o_band, o_s2), 9.2)
diff = [abs(pct(o["kept"], o["pages"]) - pct(P[c]["fineweb_edu_pages"], P[c]["score2_pages"])) for c, o in O.items()]
check("older files against the census: largest difference, points, rounded up", math.ceil(round(max(diff), 6) * 10) / 10, 1.1)
check("older files against the census: mean difference, points", statistics.mean(diff), 0.16, 2)

# ---------------------------------------------------------------- crawls of 2024 and 2025: strata and row groups
N = {}
for r in R("newer_crawls_strata.csv"): N[(r["crawl"], r["stratum"])] = int(r["pages"])
G = R("newer_crawls_row_groups.csv")
for g in G:
    for k in list(g):
        if k not in ("crawl", "file", "stratum"): g[k] = int(g[k])
KEYS = ["pages", "kept", "kept_below_3", "score_3_or_more", "at_2_5", "at_2_484375", "at_2_515625", "gpt2_tokens", "gpt2_tokens_kept", "gpt2_tokens_kept_below_3"]


def estimate(groups):
    """per crawl and stratum: the sample's shares times the stratum's exact pages"""
    cells = {}
    for g in groups: cells.setdefault((g["crawl"], g["stratum"]), []).append(g)
    est = {}
    for (c, s), gs in cells.items():
        n = sum(g["pages"] for g in gs); e = est.setdefault(c, dict.fromkeys(KEYS, 0.0))
        for k in KEYS: e[k] += sum(g[k] for g in gs) / n * N[(c, s)]
    return est


E = estimate(G); new = lambda k: sum(e[k] for e in E.values())
check("newer crawls", len(E), 16)
check("scores read in the newer crawls", sum(g["pages"] for g in G), 45039444)
check("row groups read", len(G), 45067)
check("newer: rounding half to even gives every int_score", sum(g["half_to_even_agrees"] for g in G), 45039444)
check("newer: every score is a bfloat16 value", sum(g["bfloat16_values"] for g in G), 45039444)
check("newer: kept below 3, % of kept", pct(new("kept_below_3"), new("kept")), 55.8)
check("newer: tokens of those, % of kept tokens", pct(new("gpt2_tokens_kept_below_3"), new("gpt2_tokens_kept")), 54.4)
check("newer: kept at 3.0 or more, % of kept", pct(new("score_3_or_more"), new("kept")), 44.2)
check("newer: cut, % of pages", pct(new("pages") - new("kept"), new("pages")), 76.3)
check("newer: kept only by rounding, % of pages", pct(new("kept_below_3"), new("pages")), 13.2)
check("newer: 3.0 or more, % of pages", pct(new("score_3_or_more"), new("pages")), 10.5)
check("newer: pages at 2.5, million", new("at_2_5") / 1e6, 6.3)
check("newer: one step below, million", new("at_2_484375") / 1e6, 6.4)
check("newer: one step above, million", new("at_2_515625") / 1e6, 6.2)
one_stage = sorted({r["crawl"] for r in R("newer_crawls_strata.csv") if r["design"] == "all files"})
check("crawls read across all files", len(one_stage), 5)
for c in one_stage:
    kept_meta = N[(c, "kept")] + sum(g["kept"] for g in G if g["crawl"] == c and g["stratum"] == "mixed")
    check(f"{c}: kept pages from the metadata equal FineWeb-Edu's count", kept_meta, P[c]["fineweb_edu_pages"])
# interval: files first in the crawls sampled in two stages, then row groups within the drawn files (all files elsewhere)
design = {r["crawl"]: r["design"] for r in R("newer_crawls_strata.csv")}
rng = random.Random(20261224); by = {}
for g in G: by.setdefault(g["crawl"], {}).setdefault(g["file"], {}).setdefault(g["stratum"], []).append(g)
draws = []
for _ in range(300):
    kept = band = 0.0
    for c in sorted(by):
        files = sorted(by[c]); fpick = [files[rng.randrange(len(files))] for _ in files] if design[c] == "two stages" else files
        for s in ("kept", "cut", "mixed"):
            gs = [g for fl in fpick for g in by[c][fl].get(s, [])]
            if not gs: continue
            pick = [gs[rng.randrange(len(gs))] for _ in gs]; f = N[(c, s)] / sum(g["pages"] for g in pick)
            kept += sum(g["kept"] for g in pick) * f; band += sum(g["kept_below_3"] for g in pick) * f
    draws.append(band / kept * 100)
draws.sort()
check("newer: 95% interval of the 55.8%, low end", draws[int(0.025 * 299)], 55.8)
check("newer: 95% interval of the 55.8%, high end", draws[math.ceil(0.975 * 299)], 55.9)

# ---------------------------------------------------------------- lengths
def trunc(rows, w=None):
    w = w or [1.0] * len(rows); L = [r[0] for r in rows]; W = sum(w)
    cut = sum(wi for wi, l in zip(w, L) if l > 510) / W * 100; read = sum(wi * min(l, 510) for wi, l in zip(w, L)) / sum(wi * l for wi, l in zip(w, L)) * 100
    o = sorted(range(len(L)), key=lambda i: L[i]); acc = 0.0
    for i in o:
        acc += w[i]
        if acc / W >= 0.5: med = L[i]; break
    return cut, read, med


OL = [(int(r["text_tokens"]), float(r["score"]), int(r["int_score"]), r["crawl"]) for r in R("older_crawls_lengths.csv")]
check("older length sample, pages", len(OL), 188000)
def by_crawl(rows):     # each sampled page stands for the kept or cut pages of its crawl: exact count over sampled pages
    nk, nc = {}, {}
    for r in rows: d = nk if r[2] >= 3 else nc; d[r[3]] = d.get(r[3], 0) + 1
    return [kept_c(r[3]) / nk[r[3]] if r[2] >= 3 else cut_c(r[3]) / nc[r[3]] for r in rows]


ow = by_crawl(OL); osel = lambda f: ([r for r in OL if f(r)], [w for r, w in zip(OL, ow) if f(r)])
a = trunc(*osel(lambda r: True)); k = trunc(*osel(lambda r: r[2] >= 3)); b = trunc(*osel(lambda r: r[2] >= 3 and r[1] < 3)); u = trunc(*osel(lambda r: r[1] >= 3))
check("older: all pages longer than 510 tokens, %", a[0], 54.3); check("older: kept, %", k[0], 58.4); check("older: kept only by rounding, %", b[0], 57.0); check("older: 3.0 or more, %", u[0], 60.3)
check("older: kept text read, %", k[1], 42.0); check("older: median length of kept pages", k[2], 611)
NL = [(int(r["text_tokens"]), float(r["score"]), int(r["int_score"]), r["crawl"], r["stratum"]) for r in R("newer_crawls_lengths.csv")]
check("newer length sample, pages", len(NL), 30720)
wt = by_crawl(NL)
sel = lambda f: ([r for r in NL if f(r)], [w for r, w in zip(NL, wt) if f(r)])
a = trunc(*sel(lambda r: True)); k = trunc(*sel(lambda r: r[2] >= 3)); b = trunc(*sel(lambda r: r[2] >= 3 and r[1] < 3)); u = trunc(*sel(lambda r: r[1] >= 3))
check("newer: all pages longer than 510 tokens, %", a[0], 60.3); check("newer: kept, %", k[0], 66.5); check("newer: kept only by rounding, %", b[0], 64.5); check("newer: 3.0 or more, %", u[0], 68.9)
check("newer: kept text read, %", k[1], 42.6, 1); check("newer: median length of kept pages", k[2], 725)
nk = len(sel(lambda r: r[2] >= 3)[0]); check("newer: binomial interval of the 66.5%, points", 1.96 * math.sqrt(k[0] / 100 * (1 - k[0] / 100) / nk) * 100, 0.7)

# ---------------------------------------------------------------- every crawl, weighted by its exact counts; the years
crawl_band, crawl_tie, crawl_hi, crawl_trunc, crawl_read = {}, {}, {}, {}, {}
for c, o in O.items():
    crawl_band[c] = pct(o["kept_below_3"], o["kept"]); crawl_tie[c] = o["at_2_5"] / o["pages"]; crawl_hi[c] = o["at_2_515625"] / o["pages"]
    t = trunc([r for r in OL if r[3] == c and r[2] >= 3]); crawl_trunc[c], crawl_read[c] = t[0], t[1]
for c, e in E.items():
    crawl_band[c] = pct(e["kept_below_3"], e["kept"]); crawl_tie[c] = e["at_2_5"] / e["pages"]; crawl_hi[c] = e["at_2_515625"] / e["pages"]
    t = trunc([r for r in NL if r[3] == c and r[2] >= 3]); crawl_trunc[c], crawl_read[c] = t[0], t[1]
W_edu = lambda d, cs: sum(d[c] * P[c]["fineweb_edu_pages"] for c in cs) / sum(P[c]["fineweb_edu_pages"] for c in cs)
band_all = W_edu(crawl_band, P); ties = sum(crawl_tie[c] * P[c]["score2_pages"] for c in P); hi = sum(crawl_hi[c] * P[c]["score2_pages"] for c in P)
check("all crawls: kept below 3, %", band_all, 57.0); check("all crawls: kept below 3, million", band_all / 100 * edu / 1e6, 869.0, 0)
check("all crawls: pages at exactly 2.5, million", ties / 1e6, 38.3); check("all crawls: pages at 2.5, % of score-2 pages", pct(ties, s2), 0.55, 2)
check("ties as % of a kept set rounded half up", pct(ties, edu + ties), 2.4)
AL = OL + [r[:4] for r in NL]; aw = by_crawl(AL); ka = trunc([r for r in AL if r[2] >= 3], [w for r, w in zip(AL, aw) if r[2] >= 3])
check("all crawls: kept longer than 510 tokens, %", ka[0], 59.8); check("all crawls: kept text read, %", ka[1], 42.0, 0)
years = sorted({year(c) for c in P}); Y = {}
for y in years:
    cs = [c for c in P if year(c) == y]
    Y[y] = (len(cs), pct(sum(P[c]["fineweb_edu_pages"] for c in cs), sum(P[c]["fineweb_pages"] for c in cs)), W_edu(crawl_band, cs), W_edu(crawl_trunc, cs))
TABLE = {2013: (2, 5.0, 56.8, 54.5), 2014: (8, 5.2, 56.3, 55.6), 2015: (10, 5.4, 56.5, 55.4), 2016: (9, 5.5, 56.7, 54.4), 2017: (12, 5.2, 57.0, 54.7), 2018: (12, 5.5, 57.8, 56.9),
         2019: (12, 5.8, 57.7, 59.8), 2020: (9, 5.9, 57.6, 58.8), 2021: (9, 6.0, 57.8, 62.3), 2022: (6, 6.3, 57.4, 64.0), 2023: (5, 6.7, 56.9, 63.3), 2024: (10, 7.2, 55.9, 66.1), 2025: (6, 7.2, 55.7, 67.0)}
for y, want in TABLE.items():
    check(f"year {y}: crawls", Y[y][0], want[0])
    for got, w, name in zip(Y[y][1:], want[1:], ("kept % of FineWeb", "kept below 3", "kept longer than 510 tokens")): check(f"year {y}: {name}", got, w)
check("lowest yearly share below 3", min(v[2] for v in Y.values()), 55.7); check("highest yearly share below 3", max(v[2] for v in Y.values()), 57.8)
xs = [year(c) for c in P]; ys = [pct(P[c]["fineweb_edu_pages"], P[c]["fineweb_pages"]) for c in P]
check("Pearson r of the kept share with the year, 110 crawls", statistics.correlation(xs, ys), 0.91, 2)

# ---------------------------------------------------------------- the classifier tests (float32, processor)
T = R("classifier_tests.csv")
g = lambda test, group: [r for r in T if r["test"] == test and r["group"] == group]
tie = g("T1", "tie_2.5"); f = [float(r["float32_first_window"]) for r in tie]
check("tied pages scored", len(tie), 400); check("tied pages above 2.5", sum(x > 2.5 for x in f), 122); check("tied pages below 2.5", sum(x < 2.5 for x in f), 278); check("tied pages at 2.5", sum(x == 2.5 for x in f), 0)
check("binomial interval of the 30.5%, points", 1.96 * math.sqrt(0.305 * 0.695 / 400) * 100, 4.5)
lo = g("T1", "below_2.484375"); hi_ = g("T1", "above_2.515625")
check("one step below, pages", len(lo), 150); check("one step below, still below 2.5", sum(float(r["float32_first_window"]) < 2.5 for r in lo), 150)
check("one step above, pages", len(hi_), 150); check("one step above, still above 2.5", sum(float(r["float32_first_window"]) > 2.5 for r in hi_), 142)
below = sum(float(r["float32_first_window"]) < 2.5 for r in hi_); check("one step above, now below 2.5", below, 8)
check("tied pages that would pass at the test's rate, million", ties / 1e6 * 122 / 400, 12.0, 0); check("pages one step above that would be cut at the test's rate, million", hi / 1e6 * below / 150, 2.0, 0)
K, C = g("T2", "kept"), g("T2", "cut")
first = lambda r: float(r["float32_first_window"]); last = lambda r: float(r["float32_last_window"]); n_tok = lambda r: int(r["text_tokens"])
lost = [r for r in K if decide(first(r)) and not decide(last(r))]
check("long kept pages scored", len(K), 300); check("long kept pages cut if judged by their end", len(lost), 120); check("the same, %", pct(len(lost), 300), 40.0, 0)
check("binomial interval of the 40%, points", 1.96 * math.sqrt(0.4 * 0.6 / 300) * 100, 5.5)
check("median score of the first window", statistics.median(first(r) for r in K), 2.94, 2); check("median score of the last window", statistics.median(last(r) for r in K), 2.70, 2)
ov = [r for r in K if n_tok(r) < 1020]; nov = [r for r in K if n_tok(r) >= 1020]
check("pages whose windows overlap", len(ov), 159); check("of those, cut by their end", sum(r in lost for r in ov), 46)
check("pages whose windows do not overlap", len(nov), 141); check("of those, cut by their end", sum(r in lost for r in nov), 74); check("the same, %", pct(sum(r in lost for r in nov), len(nov)), 52.0, 0)
bandK = [r for r in K if float(r["published_score"]) < 3.0]; aboveK = [r for r in K if float(r["published_score"]) >= 3.0]
check("kept only by rounding: pages", len(bandK), 160); check("kept only by rounding: cut by their end", sum(r in lost for r in bandK), 86)
check("3.0 or more: pages", len(aboveK), 140); check("3.0 or more: cut by their end", sum(r in lost for r in aboveK), 34)
check("higher of both scores keeps all kept pages", sum(decide(max(first(r), last(r))) for r in K), 300)
higher = sum(decide(max(first(r), last(r))) for r in C); by_last = sum(decide(last(r)) for r in C)
check("long cut pages scored", len(C), 300); check("long cut pages kept by the higher score", higher, 20); check("the same, %", pct(higher, 300), 6.7)
check("of those, kept through their last window", by_last, 19)
check("binomial interval of the 6.7%, points", 1.96 * math.sqrt(20 / 300 * (1 - 20 / 300) / 300) * 100, 2.8)
changed = sum(decide(first(r)) != decide(float(r["published_score"])) for r in K + C)
check("published decisions changed by scoring the first window again", changed, 1)
d = [float(r["published_score"]) - first(r) for r in T]
check("pages with a published and a float32 score", len(d), 1300); check("published minus float32, mean", statistics.mean(d), 0.003, 3); check("published minus float32, standard deviation", statistics.stdev(d), 0.007, 3)

# ---------------------------------------------------------------- the model card's table
M = [[int(r[f"classifier_class_{k}"]) for k in range(6)] for r in R("card_confusion_matrix.csv")]
tp = sum(M[i][j] for i in range(3, 6) for j in range(3, 6)); fp = sum(M[i][j] for i in range(3) for j in range(3, 6)); fn = sum(M[i][j] for i in range(3, 6) for j in range(3)); tn = sum(map(sum, M)) - tp - fp - fn
check("held-out pages", sum(map(sum, M)), 46867); check("rated 3 or more by Llama", tp + fn, 4339); check("of those kept", tp, 2679); check("of those kept, %", pct(tp, tp + fn), 62.0, 0)
check("kept by the classifier", tp + fp, 3513); check("of those rated below 3", fp, 834); check("of those rated below 3, %", pct(fp, tp + fp), 24.0, 0)
f1k, f1c = 2 * tp / (2 * tp + fp + fn) * 100, 2 * tn / (2 * tn + fp + fn) * 100
check("F1, kept pages, %", f1k, 68.0, 0); check("F1, cut pages, %", f1c, 97.0, 0); check("F1, average, %", (f1k + f1c) / 2, 83.0, 0)
c3 = sum(M[i][3] for i in range(6)); c3hi = sum(M[i][3] for i in range(3, 6))
check("pages in class 3", c3, 3025); check("of those rated 3 or more by Llama", c3hi, 2199); check("the same, %", pct(c3hi, c3), 73.0, 0)

# ---------------------------------------------------------------- the word tests (results of word_tests_new.py, compared only)
Wt = {r["comparison"]: r for r in R("word_tests.csv")}
for k, auc, n in (("boundary", 0.495, 2890), ("null_shuffled", 0.486, 2890), ("band", 0.750, 6792), ("control", 0.995, 8436)):
    check(f"word test {k}: AUC", float(Wt[k]["auc"]), auc, 3); check(f"word test {k}: pages per group", int(Wt[k]["pages_per_group"]), n)

bad = [c for c in CHECKS if not c[0]]
print(f"reproduce.py: {len(CHECKS) - len(bad)} of {len(CHECKS)} figures of the paper agree" + ("." if not bad else "; the lines marked DIFFERENT do not."))
sys.exit(1 if bad else 0)
