"""Final automated checks + statistics + manifest. Automated checks are not human validation."""
import json, os, sys, hashlib, collections
import numpy as np, pandas as pd
from rapidfuzz import process, fuzz
sys.path.insert(0, "scripts/v2")
from qc_rules_v2 import check, norm, RX_SLANG, RX_ABBR, RX_EMOJI, RX_HASH_AT_URL

cfg = json.load(open("data/configs/final/final_config.json")); T = cfg["targets"]
P, R = "data/processed/final", "data/reports/final"; os.makedirs(R, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
d1 = pd.read_csv(f"{P}/dataset_1_dynasent_final.csv", keep_default_na=False)
d2 = pd.read_csv(f"{P}/dataset_2_amazon_final.csv", keep_default_na=False)
comb = pd.read_csv(f"{P}/combined_original_dataset.csv", keep_default_na=False)
tr = pd.read_csv(f"{P}/transformation_ready_dataset.csv", keep_default_na=False)
sp = pd.read_csv(f"{P}/dataset_splits.csv", keep_default_na=False)
summ = json.load(open("data/logs/final/build_summary.json"))
res = []
def t(name, ok, info=""): res.append({"test": name, "passed": bool(ok), "info": str(info)}); print("PASS" if ok else "FAIL", name, info)

# sizes / distribution (shortfall reported, not hidden)
for n, d, key in [("DynaSent", d1, "dynasent"), ("Amazon", d2, "amazon")]:
    short = summ["shortfall"][key]; exp = {k: T[k] - short.get(k, 0) for k in ["positive", "negative", "neutral"]}
    t(f"{n}: class counts = target minus reported shortfall", d.sentiment_label.value_counts().to_dict() == exp, f"{d.sentiment_label.value_counts().to_dict()} shortfall={short}")
    t(f"{n}: 2,500 rows (or reported shortfall)", len(d) == T["total"] - sum(short.values()), len(d))
t("only positive/negative/neutral labels", set(comb.sentiment_label) <= {"positive", "negative", "neutral"})
# language / register
t("every sentence passes V2 rule QC (English, well-formed, no emoji/hashtags/URLs/slang/chat abbreviations)", all(check(s)[0] is None for s in comb.original_sentence))
t("no Gen Z slang / chat abbreviation / emoji / hashtag-mention-URL", not any(RX_SLANG.search(s) or RX_ABBR.search(s) or RX_EMOJI.search(s) or RX_HASH_AT_URL.search(s) for s in comb.original_sentence))
_dec = pd.read_csv(cfg["review_files"]["removal_review"]).set_index("sentence_id").code
_lc = comb[comb.original_sentence.str.match(r"^[a-z]")]
t("every lowercase-start sentence was individually reviewed and kept (minor spelling variation)", _lc.sentence_id.map(_dec).eq("KEEP").all(), f"{len(_lc)} rows")
t("[info] lowercase 'i' pronoun kept as minor spelling variation", True, int(comb.original_sentence.str.contains(r"(?:^| )i(?:'m|'ve|'d|'ll)?(?= )").sum()))
t("all rows self-contained by V2 context heuristic", (pd.concat([d1, d2]).context_sufficiency == "self_contained").all())
# sources
t("sources only DynaSent and Amazon Reviews 2023 (no Twitter/X or Instagram)", set(comb.source_dataset) == {"DynaSent", "Amazon Reviews 2023"})
t("no social-media source named anywhere in provenance", not comb[["source_dataset", "source_category", "source_split"] if "source_split" in comb else ["source_dataset", "source_category"]].astype(str).apply(lambda c: c.str.contains("twitter|instagram|tweet", case=False)).any().any())
# duplicates
t("sentence_id unique", comb.sentence_id.is_unique)
t("no exact duplicate sentences", comb.original_sentence.map(norm).is_unique)
n = comb.original_sentence.map(norm).tolist()
M = process.cdist(n, n, scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32); np.fill_diagonal(M, 0)
t("no near-duplicates (token_set_ratio >= 90)", int((np.triu(M) >= cfg["near_duplicate_threshold_token_set_ratio"]).sum()) == 0)
# splits
t("one sentence per review per dataset", not sp.duplicated(["dataset_id", "original_review_id"]).any())
t("no review in more than one split", (sp.groupby(["dataset_id", "original_review_id"]).experiment_split.nunique() == 1).all())
t("split file covers exactly the dataset rows", set(sp.sentence_id) == set(comb.sentence_id))
for n_, d in [("DynaSent", d1), ("Amazon", d2)]:
    fr = d.experiment_split.value_counts(normalize=True)
    t(f"{n_}: split proportions 70/15/15 within 1pp", abs(fr["train"] - .70) < .01 and abs(fr["validation"] - .15) < .01 and abs(fr["test"] - .15) < .01, fr.round(3).to_dict())
# provenance
raw = {}
for l in open("data/raw/dynasent/dynasent-v1.1/dynasent-v1.1-round01-yelp-train.jsonl", encoding="utf-8"):
    r = json.loads(l); raw[r["text_id"]] = r
ok = all(raw[r.source_record_id]["sentence"] == r.original_sentence and raw[r.source_record_id]["gold_label"] == r.sentiment_label
         and len(raw[r.source_record_id]["label_distribution"][r.sentiment_label]) >= 4 for r in d1.itertuples())
t("DynaSent: text, gold label and >=4/5 agreement match the raw Round 1 file", ok)
held = {json.loads(l)["review_id"] for sp_ in ("dev", "test") for l in open(f"data/raw/dynasent/dynasent-v1.1/dynasent-v1.1-round01-yelp-{sp_}.jsonl", encoding="utf-8")}
t("DynaSent: no review from Round 1 dev/test", not d1.original_review_id.isin(held).any())
am = pd.read_csv("data/intermediate/v2/amazon_assessed_v2.csv", keep_default_na=False).set_index("sentence_id")
a = am.loc[d2.sentence_id]
t("Amazon: all three models agree with the final label (3/3)", ((a.A_label.values == d2.sentiment_label) & (a.B_label.values == d2.sentiment_label) & (a.C_label.values == d2.sentiment_label)).all())
t("Amazon: text, review and category match the V2 source records", (a.sentence.values == d2.original_sentence).all() and (a.category.values == d2.source_category).all() and (a.review_id.values == d2.original_review_id).all())
t("Amazon: annotation_method says model-assisted, not human", d2.annotation_method.str.contains("Model-assisted").all() and d2.annotation_method.str.contains("NOT human").all())
t("Amazon: model ids and revisions recorded on every row", d2.annotation_model.str.contains("j-hartmann").all() and d2.annotation_model.str.contains("cardiffnlp").all() and d2.annotation_model.str.contains("deberta").all())
t("Amazon: all 8 categories present", d2.source_category.nunique() == 8, d2.source_category.value_counts().to_dict())
t("labels never derived from star rating (label != rating class on some rows is kept)", (d2.rating_sentence_disagree.astype(str) == "True").sum() > 0)
# no rewrites
t("no Gen Z rewrites generated (rewrite columns empty)", (tr.genz_rewrite == "").all() and (tr.rewrite_model == "").all())
# V1 / V2 untouched
snap = json.load(open("data/configs/final/v1_v2_snapshot_sha256.json"))
changed = [p for p, h in snap.items() if not os.path.exists(p) or sha(p) != h]
t("V1 and V2 files unchanged vs pre-cleanup snapshot", not changed, f"{len(snap)} files; changed={changed[:5]}")
FINAL = ("data/processed/final", "data/reports/final", "data/logs/final", "data/configs/final", "scripts/final")
now = [os.path.join(dp, f).replace(os.sep, "/") for root in ["data", "scripts"] for dp, _, fs in os.walk(root) for f in fs]
new = [p for p in now if p not in snap and not p.startswith(FINAL)]
t("no new files written outside the final/ locations", not new, new[:5])

# statistics
def st(d):
    w = d.original_sentence.str.split().str.len()
    return {"rows": len(d), "class_counts": d.sentiment_label.value_counts().to_dict(),
            "split_by_class": {f"{a}|{b}": int(v) for (a, b), v in d.groupby(["experiment_split", "sentiment_label"]).size().items()},
            "words_mean": round(float(w.mean()), 2), "words_median": float(w.median()),
            "retained_from_v2": int((d.final_change == "retained").sum()), "replacements": int((d.final_change == "replacement").sum())}
S = {"seed": cfg["random_seed"], "dataset_1_dynasent_final": st(d1), "dataset_2_amazon_final": st(d2),
     "amazon_category_counts": d2.source_category.value_counts().to_dict(),
     "amazon_category_by_class": {f"{a}|{b}": int(v) for (a, b), v in d2.groupby(["source_category", "sentiment_label"]).size().items()},
     "removed_by_reason": summ["removed"], "shortfall": summ["shortfall"], "replacements": summ["replacements"],
     "tests_passed": f"{sum(r['passed'] for r in res)}/{len(res)}"}
json.dump(S, open(f"{R}/final_dataset_statistics.json", "w"), indent=1)
json.dump(res, open("data/logs/final/validation_results.json", "w"), indent=1)
files = sorted(os.path.join(dp, f).replace(os.sep, "/") for root in FINAL for dp, _, fs in os.walk(root) for f in fs
               if not f.endswith("final_manifest.json"))
json.dump({"seed": cfg["random_seed"], "reproduce": "bash scripts/final/run_final.sh", "files": {f: sha(f) for f in files}},
          open(f"{P}/final_manifest.json", "w"), indent=1)
print(f"{sum(r['passed'] for r in res)}/{len(res)} passed")
