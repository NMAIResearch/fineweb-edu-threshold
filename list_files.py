#!/usr/bin/env python3
"""List every parquet file of FineWeb-Edu-score-2 as it stands today, crawl by crawl.

Writes data/score2_files.json in the work folder: {crawl: [[path, bytes], ...]} and the
commit the listing was read at. Reads only the repository's file tree (Hugging Face API).
"""
# Written with assistance from Claude, a model of Anthropic.
import os
import json, pathlib, time, urllib.request

REPO = "HuggingFaceFW/fineweb-edu-score-2"
S = pathlib.Path(os.environ.get("FINEWEB_EDU_WORK") or pathlib.Path(__file__).resolve().parent / "work")
AGENT = {"User-Agent": "research-reader/1.0"}


def get(url):
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
                return json.loads(r.read()), r.headers
        except Exception as e:
            print("retry", k, type(e).__name__, str(e)[:80], flush=True)
            time.sleep(3 * (k + 1))
    raise SystemExit("listing failed: " + url)


def tree(path):
    out, url = [], f"https://huggingface.co/api/datasets/{REPO}/tree/main/{path}?expand=false"
    while url:
        page, headers = get(url)
        out += page
        link = headers.get("Link") or ""
        url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return out


commit = get(f"https://huggingface.co/api/datasets/{REPO}/commits/main")[0][0]
crawls = sorted(x["path"].split("/")[-1] for x in tree("data") if x["type"] == "directory")
files = {}
for c in crawls:
    files[c] = sorted([x["path"], x.get("size", 0)] for x in tree(f"data/{c}") if x["path"].endswith(".parquet"))
    print(c, len(files[c]), round(sum(s for _, s in files[c]) / 2**30, 1), "GiB", flush=True)
(S / "data").mkdir(parents=True, exist_ok=True)
(S / "data/score2_files.json").write_text(json.dumps({"repo": REPO, "commit": commit["id"], "commit_date": commit["date"],
                                                    "listed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files}, indent=0))
print("crawls", len(files), "files", sum(map(len, files.values())), "GiB", round(sum(s for v in files.values() for _, s in v) / 2**30))
