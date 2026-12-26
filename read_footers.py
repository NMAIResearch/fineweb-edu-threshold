#!/usr/bin/env python3
"""Read the footer of every parquet file of the named crawls (metadata only, no text).

    python read_footers.py CRAWL [CRAWL ...]

For each file: rows, row groups, and for each row group the rows, the min and max of
score and int_score, and the byte range of the three number columns (token_count,
score, int_score), which lie side by side at the end of each row group.
Writes data/footers/CRAWL.json in the work folder.
"""
# Written with assistance from Claude, a model of Anthropic.
import os
import json, pathlib, sys, time
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

S = pathlib.Path(os.environ.get("FINEWEB_EDU_WORK") or pathlib.Path(__file__).resolve().parent / "work")
LIST = json.loads((S / "data/score2_files.json").read_text())
NUM = ("token_count", "score", "int_score")
fs = HfFileSystem()


def footer(path):
    for k in range(5):
        try:
            with fs.open("datasets/" + LIST["repo"] + "@" + LIST["commit"] + "/" + path, "rb", block_size=2**20) as f:
                md = pq.ParquetFile(f).metadata
            break
        except Exception as e:
            print("retry", k, path, type(e).__name__, str(e)[:100], flush=True); time.sleep(2 * (k + 1))
    else:
        raise SystemExit("footer failed: " + path)
    names = [md.schema.column(i).name for i in range(md.num_columns)]
    idx = {n: names.index(n) for n in NUM}
    groups = []
    for g in range(md.num_row_groups):
        rg = md.row_group(g); cols = {n: rg.column(i) for n, i in idx.items()}
        start = min(c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset for c in cols.values())
        end = max((c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset) + c.total_compressed_size for c in cols.values())
        st = {n: (cols[n].statistics.min, cols[n].statistics.max) if cols[n].statistics and cols[n].statistics.has_min_max else (None, None) for n in ("score", "int_score")}
        groups.append([rg.num_rows, st["score"][0], st["score"][1], st["int_score"][0], st["int_score"][1], start, end - start])
    return {"path": path, "rows": md.num_rows, "groups": groups, "columns": names}


for crawl in sys.argv[1:]:
    t = time.time(); paths = [p for p, _ in LIST["files"][crawl]]
    with ThreadPoolExecutor(16) as ex:
        out = list(ex.map(footer, paths))
    (S / "data/footers").mkdir(parents=True, exist_ok=True)
    (S / "data/footers" / f"{crawl}.json").write_text(json.dumps({"commit": LIST["commit"], "files": out}))
    print(crawl, len(out), "files", sum(o["rows"] for o in out), "rows", round(time.time() - t), "s", flush=True)
