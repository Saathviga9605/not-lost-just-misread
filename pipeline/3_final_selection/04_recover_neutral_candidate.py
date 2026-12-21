"""Candidate release: final Amazon (metadata-fixed) + up to 14 recovered neutral sentences.
Recovered sentences are existing, unused, 3/3-neutral, self-contained candidates; nothing is rerun or relabelled.
Writes dataset_2_amazon_final_2500_candidate.csv (named per request even if < 2,500 rows); never overwrites the release."""
import json, os, sys, hashlib
import numpy as np, pandas as pd
from rapidfuzz import process, fuzz
sys.path.insert(0, "scripts/v2")
from qc_rules_v2 import check, norm, hkey, RX_SLANG, RX_ABBR, RX_EMOJI, RX_HASH_AT_URL

SEED = 20261106
P = "data/processed/final"
ORIG = f"{P}/dataset_2_amazon_final.csv"; BASE = f"{P}/dataset_2_amazon_final_metadata_fixed.csv"
OUT = f"{P}/dataset_2_amazon_final_2500_candidate.csv"
h_orig = hashlib.sha256(open(ORIG, "rb").read()).hexdigest()
man = json.load(open(f"{P}/final_manifest.json"))
SELECT = {  # sentence_id -> reason it is now eligible (all were rejected in the earlier replacement review)
    "ds2_amz_d4341436ce48e9c2_s0": "complete, self-contained statement of which variant is reviewed; no evaluation",
    "ds2_amz_a0e65ca30c094980_s0": "complete elliptical statement of the size ordered, same form as accepted rows such as 'Ordered 2 shirts.'; no evaluation",
    "ds2_amz_7984f096d35b6aef_s3": "factual statement of what the item currently holds; no evaluation (minor apostrophe error only)",
    "ds2_amz_e93ab158ac6d15ff_s2": "standard idiom stating the outcome is not yet known; expresses no polarity",
    "ds2_amz_3b6d2529848d03a6_s1": "complete elliptical statement of the device used, same form as accepted 'Installed on my boat.'; no evaluation",
}
base = pd.read_csv(BASE, keep_default_na=False, dtype=str)
ann = pd.read_csv("data/intermediate/v2/amazon_assessed_v2.csv", keep_default_na=False, dtype=str).set_index("sentence_id")
meta = json.load(open("data/intermediate/v2/annotation_model_meta_v2.json"))
model_str = "; ".join(f"{k}={meta[k]['id']}@{meta[k]['revision'][:10]}" for k in "ABC")
d1 = pd.read_csv(f"{P}/dataset_1_dynasent_final.csv", keep_default_na=False, dtype=str)

# split assignment: fill neutral split deficits vs 583/125/125 by largest remainder, order by sha256(seed|split|review_id)
cur = base[base.sentiment_label == "neutral"].experiment_split.value_counts()
deficit = {"train": 583 - cur["train"], "validation": 125 - cur["validation"], "test": 125 - cur["test"]}
n = len(SELECT); tot = sum(deficit.values())
quota = {k: int(np.floor(n * v / tot)) for k, v in deficit.items()}
for k in sorted(deficit, key=lambda k: -(n * deficit[k] / tot - quota[k]))[: n - sum(quota.values())]: quota[k] += 1
ids = sorted(SELECT, key=lambda s: hkey(SEED, "split", ann.loc[s, "review_id"]))
splits = [k for k in ["train", "validation", "test"] for _ in range(quota[k])]

rows, report_rows = [], []
for sid, split in zip(ids, splits):
    a = ann.loc[sid]
    rows.append({c: "" for c in base.columns} | {
        "dataset_id": "dataset_2_amazon_final", "sentence_id": sid, "original_sentence": a.sentence, "sentiment_label": "neutral",
        "source_dataset": "Amazon Reviews 2023", "source_record_id": a.review_id, "source_split": "full (no official split)",
        "source_category": a.category, "original_review_id": a.review_id, "original_rating": a.rating,
        "annotation_method": "Model-assisted (3-model unanimous; NOT human-validated)", "annotation_model": model_str,
        "annotation_confidence": f"mean_prob={float(a.mean_p_neutral):.3f} (uncalibrated)", "quality_status": "Accepted",
        "quality_notes": "recovered neutral (candidate release; AI re-review, not human)", "context_sufficiency": a.context_sufficiency,
        "sentiment_clarity": "clear", "primary_experiment_eligible": "True", "exclusion_reason": "",
        "adjudication_status": a.adjudication_status, "asin": a.asin, "parent_asin": a.parent_asin,
        "rating_sentence_disagree": a.rating_sentence_disagree, "agreement_status": a.agreement_status,
        "model_labels": f"A={a.A_label}; B={a.B_label}; C={a.C_label}", "experiment_split": split, "final_change": "recovered_neutral"})
    report_rows.append({"sentence_id": sid, "sentence": a.sentence, "review_id": a.review_id, "category": a.category,
                        "A": f"{a.A_label} ({float(a.A_conf):.3f})", "B": f"{a.B_label} ({float(a.B_conf):.3f})", "C": f"{a.C_label} ({float(a.C_conf):.3f})",
                        "mean_p_neutral": round(float(a.mean_p_neutral), 3), "v2_status": a.adjudication_status,
                        "previous_decision": "REJECT in final replacement review (no individual reason code recorded)",
                        "now_eligible_because": SELECT[sid], "split": split})
cand = pd.concat([base, pd.DataFrame(rows)[base.columns]], ignore_index=True)
cand.to_csv(OUT, index=False, encoding="utf-8")
pd.DataFrame(report_rows).to_csv("data/logs/final/recovered_neutral_selected.csv", index=False, encoding="utf-8")

# ---- validation (same checks as 02_validate_final.py, applied to the candidate) ----
res = []
def t(nm, ok, info=""): res.append({"test": nm, "passed": bool(ok), "info": str(info)}); print("PASS" if ok else "FAIL", nm, info)
t("original 2,486-row final file unchanged (hash vs manifest)", h_orig == man["files"][ORIG], h_orig[:12])
t("first 2,486 rows identical to metadata-fixed release (order, IDs, all fields)", cand.iloc[:len(base)].equals(base))
t("only recovered rows added; all neutral", len(cand) - len(base) == n and (cand.iloc[len(base):].sentiment_label == "neutral").all(), n)
t("class counts", True, cand.sentiment_label.value_counts().to_dict())
t("only positive/negative/neutral", set(cand.sentiment_label) <= {"positive", "negative", "neutral"})
t("rule QC passes on every sentence (English, well-formed, no emoji/hashtags/URLs/slang)", all(check(s)[0] is None for s in cand.original_sentence))
t("no slang/chat abbreviation/emoji/hashtag", not any(RX_SLANG.search(s) or RX_ABBR.search(s) or RX_EMOJI.search(s) or RX_HASH_AT_URL.search(s) for s in cand.original_sentence))
t("all rows self-contained", (cand.context_sufficiency == "self_contained").all())
t("source only Amazon Reviews 2023", set(cand.source_dataset) == {"Amazon Reviews 2023"})
t("sentence_id unique", cand.sentence_id.is_unique)
t("no exact duplicates (incl. vs DynaSent)", pd.concat([cand.original_sentence, d1.original_sentence]).map(norm).is_unique)
allns = pd.concat([cand.original_sentence, d1.original_sentence]).map(norm).tolist()
M = process.cdist(allns, allns, scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32); np.fill_diagonal(M, 0)
t("no near-duplicates (token_set_ratio >= 90), incl. vs DynaSent", int((np.triu(M) >= 90).sum()) == 0)
t("one sentence per review", not cand.original_review_id.duplicated().any())
fr = cand.experiment_split.value_counts(normalize=True)
t("split proportions 70/15/15 within 1pp", abs(fr["train"] - .7) < .01 and abs(fr["validation"] - .15) < .01 and abs(fr["test"] - .15) < .01, fr.round(4).to_dict())
a = ann.loc[cand.sentence_id]
t("A, B, C all equal the label on every row (from stored annotations)", ((a.A_label.values == cand.sentiment_label) & (a.B_label.values == cand.sentiment_label) & (a.C_label.values == cand.sentiment_label)).all())
t("model_labels field matches stored annotations on every row", (cand.model_labels.values == ("A=" + a.A_label + "; B=" + a.B_label + "; C=" + a.C_label).values).all())
t("mean probability of label >= 0.60 on every row", (a[["mean_p_negative", "mean_p_neutral", "mean_p_positive"]].astype(float).max(axis=1) >= 0.6).all())
t("text/review/category match stored source records", (a.sentence.values == cand.original_sentence).all() and (a.review_id.values == cand.original_review_id).all() and (a.category.values == cand.source_category).all())
t("annotation_method says model-assisted, NOT human", cand.annotation_method.str.contains("NOT human").all())
snap = json.load(open("data/configs/final/v1_v2_snapshot_sha256.json"))
t("V1 and V2 files unchanged", all(os.path.exists(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == h for p, h in snap.items()), len(snap))
others = [f for f in man["files"] if f.startswith(P)]
t("all files in the published final release unchanged (manifest hashes)", all(hashlib.sha256(open(f, "rb").read()).hexdigest() == man["files"][f] for f in others), len(others))
print("splits:", cand.groupby(["experiment_split", "sentiment_label"]).size().to_dict())
json.dump(res, open("data/logs/final/candidate_validation_results.json", "w"), indent=1)
print(f"{sum(r['passed'] for r in res)}/{len(res)} passed")
