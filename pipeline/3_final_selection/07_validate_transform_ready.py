"""Automated checks for the transformation-ready release (not human validation)."""
import json, os, re, sys, hashlib
import numpy as np, pandas as pd
from rapidfuzz import process, fuzz
sys.path.insert(0, "scripts/v2"); sys.path.insert(0, "scripts/final")
from qc_rules_v2 import check, norm, RX_SLANG, RX_ABBR, RX_EMOJI, RX_HASH_AT_URL
P = "data/processed/final_transform"; T = {"positive": 834, "negative": 833, "neutral": 833}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
rd = lambda f: pd.read_csv(f"{P}/{f}", keep_default_na=False, dtype=str, encoding="utf-8-sig")
d1, d2, comb, tr, sp = rd("dataset_1_dynasent_transform.csv"), rd("dataset_2_amazon_transform.csv"), rd("combined_original_dataset.csv"), rd("transformation_ready_dataset.csv"), rd("dataset_splits.csv")
src = open("scripts/final/06_build_transform_ready.py", encoding="utf-8").read()
ns = {"re": re}; exec(src[src.index("SAT = "):src.index("def strong_enough")], ns); weak = ns["weak"]
res = []
def t(n, ok, info=""): res.append({"test": n, "passed": bool(ok), "info": str(info)}); print("PASS" if ok else "FAIL", n, info)
for n, d in [("DynaSent", d1), ("Amazon", d2)]:
    t(f"{n}: 2,500 rows, 834/833/833", len(d) == 2500 and d.sentiment_label.value_counts().to_dict() == T, d.sentiment_label.value_counts().to_dict())
    fr = d.experiment_split.value_counts(normalize=True)
    t(f"{n}: splits 70/15/15 within 1pp", all(abs(fr[k] - v) < .01 for k, v in {"train": .7, "validation": .15, "test": .15}.items()), fr.round(4).to_dict())
t("no thin inputs left (<5 words, no subject, neutral satisfaction phrase, abbreviation, lowercase start)", not any(weak(s, l) for s, l in zip(comb.original_sentence, comb.sentiment_label)))
t("every sentence passes V2 rule QC", all(check(s)[0] is None for s in comb.original_sentence))
t("no slang/chat abbreviation/emoji/hashtag/URL", not any(RX_SLANG.search(s) or RX_ABBR.search(s) or RX_EMOJI.search(s) or RX_HASH_AT_URL.search(s) for s in comb.original_sentence))
t("sources only DynaSent and Amazon Reviews 2023", set(comb.source_dataset) == {"DynaSent", "Amazon Reviews 2023"})
t("replacements stay within their source dataset", (d1.source_dataset == "DynaSent").all() and (d2.source_dataset == "Amazon Reviews 2023").all())
t("sentence_id unique", comb.sentence_id.is_unique)
t("no exact duplicates", comb.original_sentence.map(norm).is_unique)
nn = comb.original_sentence.map(norm).tolist(); M = process.cdist(nn, nn, scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32); np.fill_diagonal(M, 0)
t("no near-duplicates (token_set_ratio >= 90)", int((np.triu(M) >= 90).sum()) == 0)
t("one sentence per review; no review across splits", not sp.duplicated(["dataset_id", "original_review_id"]).any())
raw = {json.loads(l)["text_id"]: json.loads(l) for l in open("data/raw/dynasent/dynasent-v1.1/dynasent-v1.1-round01-yelp-train.jsonl", encoding="utf-8")}
t("DynaSent: text, gold label, >=4/5 agreement match raw Round 1", all(raw[r.source_record_id]["sentence"] == r.original_sentence and raw[r.source_record_id]["gold_label"] == r.sentiment_label
    and len(raw[r.source_record_id]["label_distribution"][r.sentiment_label]) >= 4 for r in d1.itertuples()))
held = {json.loads(l)["review_id"] for s in ("dev", "test") for l in open(f"data/raw/dynasent/dynasent-v1.1/dynasent-v1.1-round01-yelp-{s}.jsonl", encoding="utf-8")}
t("DynaSent: no review from Round 1 dev/test", not d1.original_review_id.isin(held).any())
ml = d2.model_labels.str.extract(r"A=(\w+); B=(\w+); C=(\w+)")
t("Amazon: model_labels present and A=B=C=label on every row", d2.model_labels.ne("").all() and ml.eq(d2.sentiment_label, axis=0).all().all())
conf = d2.annotation_confidence.str.extract(r"mean_prob=([\d.]+)")[0].astype(float)
t("Amazon: mean probability >= 0.60 on every row", (conf >= 0.6).all())
t("Amazon: model-assisted, NOT human, stated on every row", d2.annotation_method.str.contains("NOT human").all())
t("Amazon: all 8 categories present", d2.source_category.nunique() == 8, d2.source_category.value_counts().to_dict())
t("no Gen Z rewrites (rewrite columns empty)", (tr.genz_rewrite == "").all())
snap = json.load(open("data/configs/final/v1_v2_snapshot_sha256.json"))
t("V1 and V2 files unchanged", all(os.path.exists(p) and sha(p) == h for p, h in snap.items()), len(snap))
man = json.load(open("data/processed/final/final_manifest.json"))
t("previous final release unchanged (manifest)", all(sha(f) == h for f, h in man["files"].items() if f.startswith("data/processed/final/")))
t("files saved with UTF-8 BOM (Excel shows apostrophes correctly)", open(f"{P}/dataset_2_amazon_transform.csv", "rb").read(3) == b"\xef\xbb\xbf")
w = comb.original_sentence.str.split().str.len()
stats = {"rows": {"dynasent": len(d1), "amazon": len(d2)}, "class_counts": {"dynasent": d1.sentiment_label.value_counts().to_dict(), "amazon": d2.sentiment_label.value_counts().to_dict()},
         "words": {"mean": round(float(w.mean()), 1), "median": float(w.median()), "min": int(w.min())},
         "amazon_categories": d2.source_category.value_counts().to_dict(),
         "splits": {f"{a}|{b}|{c}": int(v) for (a, b, c), v in comb.groupby(["dataset_id", "experiment_split", "sentiment_label"]).size().items()},
         "tests_passed": f"{sum(r['passed'] for r in res)}/{len(res)}"}
os.makedirs("data/reports/final_transform", exist_ok=True)
json.dump(stats, open("data/reports/final_transform/statistics.json", "w"), indent=1)
json.dump(res, open("data/logs/final_transform/validation_results.json", "w"), indent=1)
files = sorted(os.path.join(dp, f).replace(os.sep, "/") for r in [P, "data/configs/final_transform", "scripts/final"] for dp, _, fs in os.walk(r) for f in fs if f != "manifest.json")
json.dump({"seed": 20261106, "files": {f: sha(f) for f in files}}, open(f"{P}/manifest.json", "w"), indent=1)
print(json.dumps(stats["words"]), stats["amazon_categories"]); print(f"{sum(r['passed'] for r in res)}/{len(res)} passed")
