#!/usr/bin/env python3
"""Two tests with the published classifier, run on the processor in full precision (float32).

    python classifier_tests.py        writes results/classifier_tests.json and results/classifier_rows.parquet

Documents come from the samples of the 2024 and 2025 crawls (sample_new.py); seeds are fixed.
T1  the tie: documents whose published score is exactly 2.5 (cut by round-half-to-even), and their
    neighbours one bfloat16 step below (2.484375, cut) and above (2.515625, kept), scored again in
    float32 on the same first 510 tokens. Where would they fall without the coarse number format?
T2  the window: long documents (more than 510 tokens of text) from the length sample, kept and cut,
    scored on their first 510 tokens (what the filter reads) and on their last 510 tokens. How often
    would the decision change if the filter read the end instead, or the higher of the two, as the
    makers' later PDF corpus does? The first-window rescoring also shows how often float32 alone
    changes a published decision, the noise floor for the comparison.
The decision rule is the published one: int(round(clip(score, 0, 5))) >= 3, round half to even.
"""
# Written with assistance from Claude, a model of Anthropic.
import os
import json, pathlib, time
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
S = pathlib.Path(os.environ.get("FINEWEB_EDU_WORK") or pathlib.Path(__file__).resolve().parent / "work")
REVISION = "284663cbb2dabf9bda30d8f8cc49601251ee1631"      # fineweb-edu-classifier, commit of 17 November 2024
if not (S / "hf/hub/models--HuggingFaceFW--fineweb-edu-classifier/snapshots" / REVISION).is_dir():
    from huggingface_hub import snapshot_download
    snapshot_download("HuggingFaceFW/fineweb-edu-classifier", revision=REVISION, cache_dir=str(S / "hf/hub"))
MODEL = S / "hf/hub/models--HuggingFaceFW--fineweb-edu-classifier/snapshots" / REVISION
SEED, CONTENT, N_TIE, N_NEIGH, N_WIN = 20261224, 510, 400, 150, 300
torch.set_num_threads(14); torch.manual_seed(SEED)
tok = AutoTokenizer.from_pretrained(MODEL); model = AutoModelForSequenceClassification.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id


def decide(x): return np.round(np.clip(np.asarray(x, np.float64), 0, 5)).astype(int) >= 3


def score(id_lists, batch=16):
    """float32 scores for lists of text token ids (without markers), at most 510 each"""
    order = np.argsort([len(x) for x in id_lists]); out = np.zeros(len(id_lists), np.float32)
    with torch.inference_mode():
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]; seqs = [[CLS] + list(id_lists[j][:CONTENT]) + [SEP] for j in idx]; m = max(map(len, seqs))
            ids = torch.tensor([q + [PAD] * (m - len(q)) for q in seqs]); att = (ids != PAD).long()
            for k, q in enumerate(seqs): att[k, :len(q)] = 1
            out[idx] = model(input_ids=ids, attention_mask=att, token_type_ids=torch.zeros_like(ids)).logits.squeeze(-1).float().numpy()
    return out


t0 = time.time()
T = pd.concat([pd.read_parquet(f) for f in sorted((S / "data/new").glob("*.texts.parquet"))], ignore_index=True)
rng = np.random.default_rng(SEED); res, rows = {"model_dir_commit": MODEL.name, "torch": torch.__version__, "threads": torch.get_num_threads()}, []

# check: the tokenizer cuts as the published script does (truncation=True at 512 with the markers)
probe = T.text.iloc[0]; a = tok(probe, truncation=True)["input_ids"]; b = tok(probe, add_special_tokens=False)["input_ids"]
assert a == [CLS] + b[:CONTENT] + [SEP] or (len(b) <= CONTENT and a == [CLS] + b + [SEP])

# T1
for lab, val, n in (("tie_2.5", 2.5, N_TIE), ("below_2.484375", 2.484375, N_NEIGH), ("above_2.515625", 2.515625, N_NEIGH)):
    pool = T[T.score == val].drop_duplicates("text"); d = pool.iloc[np.sort(rng.choice(len(pool), min(n, len(pool)), replace=False))]
    ids = [tok(x, add_special_tokens=False)["input_ids"] for x in d.text]; f32 = score(ids)
    res[f"T1_{lab}"] = {"available": int(len(pool)), "scored": int(len(d)), "published": val,
                        "f32_above_2.5": int((f32 > 2.5).sum()), "f32_equal_2.5": int((f32 == 2.5).sum()), "f32_below_2.5": int((f32 < 2.5).sum()),
                        "f32_kept_by_published_rule": int(decide(f32).sum()), "median_abs_diff": float(np.median(np.abs(f32 - val))),
                        "within_one_step_0.015625": int((np.abs(f32 - val) <= 0.015625).sum())}
    rows += [{"test": "T1", "group": lab, "crawl": c, "published": val, "f32_first": float(x)} for c, x in zip(d.crawl, f32)]
    print(lab, res[f"T1_{lab}"], round(time.time() - t0), "s", flush=True)

# T2
L = T[T.in_length_sample].copy(); L["ids"] = [tok(x, add_special_tokens=False)["input_ids"] for x in L.text]; L["len"] = L.ids.map(len)
for lab, m in (("kept", L.int_score >= 3), ("cut", L.int_score < 3)):
    pool = L[m & (L.len > CONTENT)]; d = pool.iloc[np.sort(rng.choice(len(pool), min(N_WIN, len(pool)), replace=False))]
    first = score([x[:CONTENT] for x in d.ids]); last = score([x[-CONTENT:] for x in d.ids]); pub = d.score.to_numpy()
    kp, kf, kl, km = decide(pub), decide(first), decide(last), decide(np.maximum(first, last))
    res[f"T2_{lab}"] = {"long_docs_in_sample": int(len(pool)), "scored": int(len(d)), "published_kept": int(kp.sum()),
                        "first_f32_kept": int(kf.sum()), "first_f32_changes_published_decision": int((kf != kp).sum()),
                        "last_kept": int(kl.sum()), "last_changes_first_decision": int((kl != kf).sum()), "max_kept": int(km.sum()),
                        "max_changes_first_decision": int((km != kf).sum()), "corr_first_last": float(np.corrcoef(first, last)[0, 1]),
                        "median_first": float(np.median(first)), "median_last": float(np.median(last)), "median_len": float(d.len.median()),
                        "median_abs_first_minus_published": float(np.median(np.abs(first - pub)))}
    rows += [{"test": "T2", "group": lab, "crawl": c, "published": float(p), "f32_first": float(x), "f32_last": float(y), "len": int(n)} for c, p, x, y, n in zip(d.crawl, pub, first, last, d.len)]
    print(lab, res[f"T2_{lab}"], round(time.time() - t0), "s", flush=True)

res["seconds"] = round(time.time() - t0)
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results/classifier_tests.json").write_text(json.dumps(res, indent=1))
pd.DataFrame(rows).to_parquet(HERE / "results/classifier_rows.parquet")
print("done", res["seconds"], "s")
