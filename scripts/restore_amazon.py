"""Restore the Amazon Reviews 2023 original sentences, which are not redistributed in this repository.

The Amazon sentences were drawn from 200 fixed 1 MB byte ranges of the official review files
(McAuley-Lab/Amazon-Reviews-2023 on the Hugging Face Hub, pinned to one revision). This script downloads exactly
those ranges, checks their SHA-256, and re-extracts every sentence from its id `ds2_<review_id>_s<k>`, where
review_id = "amz_" + sha1("user_id|asin|timestamp")[:16] and k is the sentence index under the splitting rule below.

    python scripts/restore_amazon.py                 # writes data/restored/{pairs,rewrites}.csv
    python scripts/restore_amazon.py --cache DIR     # where the ~200 MB of slices are kept (default: data/restored/amazon_slices)

From Python: `from restore_amazon import restore; df = restore(df)` fills `original_sentence` for Amazon rows.
By using the restored text you agree to the terms of Amazon Reviews 2023 (research use).
"""
import argparse, hashlib, json, os, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path(".")
AMZ = "Amazon Reviews 2023"
SPLIT = re.compile(r"(?<=[.!?])[\"')]?\s+(?=[\"'(]?[A-Za-z0-9])")   # sentence splitter used to build the dataset


def _slice_bytes(s, cache):
    fn = Path(cache) / f"{s['category']}__r{s['slice']:02d}.jsonl.part"
    if fn.exists() and hashlib.sha256(fn.read_bytes()).hexdigest() == s["sha256"]: return fn.read_bytes()
    import requests
    url = f"https://huggingface.co/datasets/{s.get('repo', 'McAuley-Lab/Amazon-Reviews-2023')}/resolve/{s['hf_revision']}/{s['hf_path']}"
    for att in range(6):
        try:
            r = requests.get(url, headers={"Range": f"bytes={s['byte_start']}-{s['byte_end']}"}, timeout=120); r.raise_for_status()
            if r.status_code != 206: raise RuntimeError(f"HTTP {r.status_code}")
            b = r.content; break
        except Exception as e:
            print("  retry", s["category"], s["slice"], e, file=sys.stderr); time.sleep(5 * (att + 1))
    else: raise SystemExit(f"could not download {s['category']} slice {s['slice']}")
    if hashlib.sha256(b).hexdigest() != s["sha256"]: raise SystemExit(f"checksum mismatch for {s['category']} slice {s['slice']}")
    fn.parent.mkdir(parents=True, exist_ok=True); fn.write_bytes(b)
    return b


def amazon_sentences(ids, manifest=None, cache=None):
    """Map source_sentence_ids (ds2_amz_..._sK) to their original text."""
    manifest = manifest or json.loads((ROOT / "data" / "amazon_slices.json").read_text())
    cache = cache or ROOT / "data" / "restored" / "amazon_slices"
    want = {}
    for sid in ids:
        rid, k = sid[len("ds2_"):].rsplit("_s", 1); want.setdefault(rid, []).append((sid, int(k)))
    texts, out = {}, {}
    for i, s in enumerate(manifest["slices"]):
        s = dict(s, repo=manifest.get("repo"))
        for ln in _slice_bytes(s, cache).split(b"\n")[1:-1]:          # first and last line of a byte range may be partial
            try: r = json.loads(ln.decode("utf-8"))
            except Exception: continue
            rid = "amz_" + hashlib.sha1(f"{r['user_id']}|{r['asin']}|{r['timestamp']}".encode()).hexdigest()[:16]
            if rid in want and rid not in texts: texts[rid] = r.get("text") or ""
        if (i + 1) % 25 == 0: print(f"  {i + 1}/{len(manifest['slices'])} slices", flush=True)
    for rid, lst in want.items():
        if rid not in texts: raise SystemExit(f"review {rid} not found in the slices")
        sents = [x.strip() for x in SPLIT.split(texts[rid].strip()) if x.strip()]
        for sid, k in lst: out[sid] = sents[k]
    return out


def restore(df, manifest=None, cache=None):
    """Return a copy of df (with columns source, source_sentence_id, original_sentence) with Amazon originals filled in."""
    df = df.copy(); m = (df.source == AMZ)
    if m.any():
        t = amazon_sentences(df.loc[m, "source_sentence_id"].unique(), manifest, cache)
        df.loc[m, "original_sentence"] = df.loc[m, "source_sentence_id"].map(t)
    return df


if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=None); a = ap.parse_args()
    out = ROOT / "data" / "restored"; out.mkdir(parents=True, exist_ok=True)
    rw = pd.read_csv(ROOT / "data" / "rewrites.csv", keep_default_na=False)
    rw = restore(rw, cache=a.cache)                       # covers every pair as well
    t = dict(zip(rw.source_sentence_id, rw.original_sentence))
    rw.to_csv(out / "rewrites.csv", index=False)
    p = pd.read_csv(ROOT / "data" / "pairs.csv", keep_default_na=False)
    p["original_sentence"] = p.source_sentence_id.map(t)
    p.to_csv(out / "pairs.csv", index=False)
    print(f"restored {(rw.source == AMZ).sum()} Amazon sentences -> {out}")
