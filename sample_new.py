#!/usr/bin/env python3
"""Sample the crawls that the paper's first sample left out (2024 and 2025), fairly.

    python sample_new.py CRAWL [CRAWL ...]

In these crawls each file holds its documents grouped by int_score: row groups (1,000
documents each) with only cut documents (int_score 2), row groups with only kept documents
(int_score 3 or more), and a few mixed ones. One file is therefore no fair sample. This
script reads every file's footer, sorts the row groups into those three strata by their
int_score statistics, and then reads:

  numbers  token_count, score, int_score of ALL mixed row groups, 8% of the kept-only
           and 4% of the cut-only row groups (seeded); each row carries its weight;
  texts    24 kept-only and 24 cut-only row groups per crawl (seeded); from each, 40 random
           rows for the length sample, and every row at the scores the word and tie tests
           use (2.484375, 2.5, 2.515625, 4.0 or more) plus 100 random rows at 2.0 or less.

Exact counts of rows per stratum come from the footers. Where read_footers.py has saved a
crawl's footers already, the strata are taken from there and only 24 files, drawn at random,
are opened (two stages: files, then 30% of their kept-only and 15% of their cut-only row
groups); every row group of a stratum then has the same chance to be read, and the weight
is the stratum's row groups divided by the row groups read. This keeps the download small. Byte ranges are fetched directly
(one request per row group) and decoded by pyarrow from a sparse in-memory copy of the file.
Writes data/new/CRAWL.numbers.parquet, CRAWL.texts.parquet and CRAWL.strata.json.
"""
# Written with assistance from Claude, a model of Anthropic.
import os
import io, json, pathlib, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, requests

S = pathlib.Path(os.environ.get("FINEWEB_EDU_WORK") or pathlib.Path(__file__).resolve().parent / "work")
LIST = json.loads((S / "data/score2_files.json").read_text())
OUT = S / "data/new"; OUT.mkdir(parents=True, exist_ok=True)
SEED, KEPT_SHARE, CUT_SHARE, TEXT_GROUPS, ROWS_PER_TEXT_GROUP, LOW_PER_GROUP, FILES_TWO_STAGE = 20261224, 0.08, 0.04, 24, 40, 100, 24
NUM = ["token_count", "score", "int_score"]
UA = {"User-Agent": "research-reader/1.0"}
local = threading.local(); FETCHED = [0]; LOCK = threading.Lock()


def session():
    if not hasattr(local, "s"): local.s = requests.Session()
    return local.s


def get(url, start, length):
    for k in range(6):
        try:
            r = session().get(url, headers={**UA, "Range": f"bytes={start}-{start + length - 1}"}, timeout=120)
            if r.status_code == 206 and len(r.content) == length:
                with LOCK: FETCHED[0] += length
                return r.content
            raise IOError(f"status {r.status_code}, {len(r.content)} bytes")
        except Exception as e:
            time.sleep(1.5 * (k + 1)); err = e
    raise SystemExit(f"range failed after 6 tries: {err}")


def cdn(path):
    r = session().get(f"https://huggingface.co/datasets/{LIST['repo']}/resolve/{LIST['commit']}/{path}", headers=UA, allow_redirects=False, timeout=60)
    return r.headers["Location"] if r.status_code in (301, 302, 303, 307, 308) else r.url


class Sparse(io.RawIOBase):
    """a file of known size of which only some byte ranges are present"""
    def __init__(self, size, parts): self.size, self.parts, self.pos = size, sorted(parts), 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off; return self.pos
    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0: return 0
        for start, data in self.parts:
            if start <= self.pos and self.pos + n <= start + len(data):
                b[:n] = data[self.pos - start:self.pos - start + n]; self.pos += n; return n
        raise IOError(f"range {self.pos}+{n} was not fetched")


def footer(path, size):
    url = cdn(path); tail = get(url, size - 8, 8); flen = int.from_bytes(tail[:4], "little")
    foot = get(url, size - 8 - flen, flen + 8)
    return url, [(size - 8 - flen, foot)], pq.read_metadata(Sparse(size, [(size - 8 - flen, foot)]))


def ranges(md, groups, cols):
    names = [md.schema.column(i).name for i in range(md.num_columns)]; out = []
    for g in groups:
        rg = md.row_group(g); cs = [rg.column(names.index(c)) for c in cols]
        a = min(c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset for c in cs)
        b = max((c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset) + c.total_compressed_size for c in cs)
        out.append((g, a, b - a))
    return out


def run(crawl):
    t0 = time.time(); files = LIST["files"][crawl]; k = sorted(LIST["files"]).index(crawl); rng = np.random.default_rng(SEED + k)
    saved = S / "data/footers" / f"{crawl}.json"; strata = {"cut": [], "kept": [], "mixed": []}
    if saved.exists():      # strata from the saved footers; open only 24 random files
        F = json.loads(saved.read_text())["files"]; assert [f["path"] for f in F] == [p for p, _ in files]
        for fi, f in enumerate(F):
            for g, (n, _, _, lo, hi, _, _) in enumerate(f["groups"]):
                strata["cut" if hi < 3 else "kept" if lo >= 3 else "mixed"].append((fi, g, n))
        chosen = set(int(i) for i in rng.choice(len(files), FILES_TWO_STAGE, replace=False)); share = {"kept": 0.30, "cut": 0.15}
        with ThreadPoolExecutor(24) as ex: got = dict(zip(sorted(chosen), ex.map(lambda fi: footer(*files[fi]), sorted(chosen))))
        heads = [got.get(fi) for fi in range(len(files))]; design = f"two-stage: {FILES_TWO_STAGE} of {len(files)} files"
    else:                   # all footers
        with ThreadPoolExecutor(32) as ex: heads = list(ex.map(lambda f: footer(*f), files))
        for fi, (_, _, md) in enumerate(heads):
            names = [md.schema.column(i).name for i in range(md.num_columns)]; j = names.index("int_score")
            for g in range(md.num_row_groups):
                st = md.row_group(g).column(j).statistics; lo, hi = st.min, st.max
                strata["cut" if hi < 3 else "kept" if lo >= 3 else "mixed"].append((fi, g, md.row_group(g).num_rows))
        chosen = set(range(len(files))); share = {"kept": KEPT_SHARE, "cut": CUT_SHARE}; design = "one stage: all files"
    rows = {s: sum(x[2] for x in v) for s, v in strata.items()}
    pick = {"mixed": [(x, 1.0) for x in strata["mixed"] if x[0] in chosen]}
    pick["mixed"] = [(x, len(strata["mixed"]) / max(1, len(pick["mixed"]))) for x, _ in pick["mixed"]]
    for s in ("kept", "cut"):
        pool = [x for x in strata[s] if x[0] in chosen]; n = max(1, round(len(pool) * share[s])); idx = rng.choice(len(pool), n, replace=False)
        pick[s] = [(pool[i], len(strata[s]) / n) for i in sorted(idx)]
    textpick = {}
    for s in ("kept", "cut"):
        pool = [x for x in strata[s] if x[0] in chosen]; textpick[s] = [pool[i] for i in sorted(rng.choice(len(pool), TEXT_GROUPS, replace=False))]

    def numbers(job):
        fi, items = job; url, parts, md = heads[fi]; rs = ranges(md, [x[0][1] for x in items], NUM)
        parts = parts + [(a, get(url, a, n)) for _, a, n in rs]
        t = pq.ParquetFile(Sparse(files[fi][1], parts)).read_row_groups([x[0][1] for x in items], columns=NUM)
        w = np.concatenate([np.full(x[0][2], x[1]) for x in items]); st = np.concatenate([np.full(x[0][2], x[2]) for x in items])
        g = np.concatenate([np.full(x[0][2], x[0][1]) for x in items])
        return t.append_column("weight", pa.array(w)).append_column("stratum", pa.array(st)).append_column("file", pa.array(np.full(len(w), fi))).append_column("group", pa.array(g))

    jobs = {}
    for s, v in pick.items():
        for (x, w) in v: jobs.setdefault(x[0], []).append((x, w, s))
    with ThreadPoolExecutor(48) as ex: num = pa.concat_tables(list(ex.map(numbers, sorted(jobs.items()))))
    pq.write_table(num, OUT / f"{crawl}.numbers.parquet")

    def texts(job):
        s, (fi, g, n) = job; url, parts, md = heads[fi]; (gg, a, ln), = ranges(md, [g], ["text"] + NUM)
        t = pq.ParquetFile(Sparse(files[fi][1], parts + [(a, get(url, a, ln))])).read_row_group(g, columns=["text"] + NUM).to_pandas()
        r = np.random.default_rng(SEED * 1000 + fi * 1000 + g); t["file"], t["group"], t["stratum"] = fi, g, s
        t["in_length_sample"] = False; t.loc[r.choice(len(t), min(ROWS_PER_TEXT_GROUP, len(t)), replace=False), "in_length_sample"] = True
        special = t.score.isin([2.484375, 2.5, 2.515625]) | (t.score >= 4.0)
        low = t.index[t.score <= 2.0]; lowpick = set(r.choice(low, min(LOW_PER_GROUP, len(low)), replace=False)) if len(low) else set()
        t["in_low_sample"] = t.index.isin(list(lowpick))
        return t[t.in_length_sample | special | t.in_low_sample]

    with ThreadPoolExecutor(24) as ex: tx = list(ex.map(texts, [(s, x) for s in ("kept", "cut") for x in textpick[s]]))
    import pandas as pd
    tx = pd.concat(tx, ignore_index=True); tx["crawl"] = crawl; tx.to_parquet(OUT / f"{crawl}.texts.parquet")
    info = {"crawl": crawl, "files": len(files), "rows_by_stratum": rows, "groups_by_stratum": {s: len(v) for s, v in strata.items()},
            "number_groups_read": {s: len(v) for s, v in pick.items()}, "text_groups_read": {s: len(v) for s, v in textpick.items()},
            "rows_in_strata": int(sum(rows.values())), "design": design, "commit": LIST["commit"], "seed": SEED + k}
    (OUT / f"{crawl}.strata.json").write_text(json.dumps(info, indent=1))
    print(crawl, info["rows_by_stratum"], "number rows", num.num_rows, "text rows", len(tx), f"{FETCHED[0] / 2**30:.2f} GiB fetched so far", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]: run(c)
