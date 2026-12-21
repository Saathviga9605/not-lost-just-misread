"""Final targeted cleanup: start from V2, remove reviewed problem rows, refill from reviewed replacements.
Reads only V1/V2 files; writes only to */final/."""
import json, os, sys, collections
import numpy as np, pandas as pd
from rapidfuzz import process, fuzz
sys.path.insert(0, "scripts/v2")
from qc_rules_v2 import check, norm

cfg = json.load(open("data/configs/final/final_config.json")); T = cfg["targets"]; NDT = cfg["near_duplicate_threshold_token_set_ratio"]
P, R, I = "data/processed/final", "data/reports/final", "data/intermediate/v2"
CODES = cfg["removal_codes"]
d1 = pd.read_csv("data/processed/v2/dataset_1_dynasent_v2.csv", keep_default_na=False)
d2 = pd.read_csv("data/processed/v2/dataset_2_amazon_v2.csv", keep_default_na=False)
dec = pd.read_csv(cfg["review_files"]["removal_review"]); rem = dec[dec.code != "KEEP"].set_index("sentence_id").code
rev = pd.read_csv(cfg["review_files"]["replacement_review"])
meta = json.load(open(f"{I}/annotation_model_meta_v2.json"))
model_str = "; ".join(f"{k}={meta[k]['id']}@{meta[k]['revision'][:10]}" for k in "ABC")

# replacement source rows in V2 core schema
ds = pd.read_csv(f"{I}/dynasent_assessed_v2.csv", keep_default_na=False).set_index("sentence_id")
am = pd.read_csv(f"{I}/amazon_assessed_v2.csv", keep_default_na=False).set_index("sentence_id")
def ds_row(sid, split):
    d = ds.loc[sid]
    return {"dataset_id": "dataset_1_dynasent_final", "sentence_id": sid, "original_sentence": d.sentence, "sentiment_label": d.gold_label,
            "source_dataset": "DynaSent", "source_record_id": d.text_id, "source_split": "round01-yelp-train",
            "source_category": "Yelp business review", "original_review_id": d.review_id, "original_rating": d.review_rating,
            "annotation_method": "Human gold (DynaSent crowdworkers)", "annotation_model": "",
            "annotation_confidence": f"{d.agreement}/5 crowdworkers chose gold_label", "quality_status": "Accepted",
            "quality_notes": "final: replacement (AI read-through accepted)", "context_sufficiency": d.context_sufficiency,
            "sentiment_clarity": "clear", "primary_experiment_eligible": True, "exclusion_reason": "",
            "adjudication_status": d.adjudication_status, "crowd_agreement": d.agreement, "crowd_label_distribution": d.label_distribution,
            "experiment_split": split, "final_change": "replacement"}
def am_row(sid, split, pool):
    d = am.loc[sid]; lab = d.assigned_label
    return {"dataset_id": "dataset_2_amazon_final", "sentence_id": sid, "original_sentence": d.sentence, "sentiment_label": lab,
            "source_dataset": "Amazon Reviews 2023", "source_record_id": d.review_id, "source_split": "full (no official split)",
            "source_category": d.category, "original_review_id": d.review_id, "original_rating": d.rating,
            "annotation_method": "Model-assisted (3-model unanimous; NOT human-validated)", "annotation_model": model_str,
            "annotation_confidence": f"mean_prob={max(float(d.mean_p_negative), float(d.mean_p_neutral), float(d.mean_p_positive)):.3f} (uncalibrated)",
            "quality_status": "Accepted", "quality_notes": f"final: replacement from {pool} (AI read-through accepted)",
            "context_sufficiency": d.context_sufficiency, "sentiment_clarity": "clear", "primary_experiment_eligible": True,
            "exclusion_reason": "", "adjudication_status": "accepted_unanimous_3of3" + ("" if pool.endswith("unselected") else "_cue_screen_overridden_by_review"),
            "asin": d.asin, "parent_asin": d.parent_asin, "rating_sentence_disagree": d.rating_sentence_disagree,
            "agreement_status": d.agreement_status, "model_labels": f"A={d.A_label}; B={d.B_label}; C={d.C_label}",
            "experiment_split": split, "final_change": "replacement"}

KEEP_DS = ["dataset_id", "sentence_id", "original_sentence", "sentiment_label", "source_dataset", "source_record_id", "source_split",
           "source_category", "original_review_id", "original_rating", "annotation_method", "annotation_model", "annotation_confidence",
           "quality_status", "quality_notes", "context_sufficiency", "sentiment_clarity", "primary_experiment_eligible",
           "exclusion_reason", "adjudication_status", "experiment_split"]
rejected, chosen = [], []
def build(d, name, src_key, make):
    global chosen
    d = d.copy(); d["dataset_id"] = f"{name}_final"; d["final_change"] = "retained"
    out = d[~d.sentence_id.isin(rem.index)].copy()
    gone = d[d.sentence_id.isin(rem.index)]
    for r in gone.itertuples():
        rejected.append({"dataset_id": f"{name}_final", "sentence_id": r.sentence_id, "original_sentence": r.original_sentence,
                         "sentiment_label": r.sentiment_label, "source_dataset": r.source_dataset, "original_review_id": r.original_review_id,
                         "experiment_split": r.experiment_split, "removal_code": rem[r.sentence_id], "removal_reason": CODES[rem[r.sentence_id]],
                         "decided_by": "AI read-through (Claude), not human"})
    chosen += [norm(s) for s in out.original_sentence]
    reviews = set(out.original_review_id.astype(str)); new = []; short = {}
    for lab in ["positive", "negative", "neutral"]:
        slots = list(gone[gone.sentiment_label == lab].experiment_split)
        cands = rev[(rev.ds == src_key) & (rev.lab == lab) & (rev.decision == "ACCEPT")].sort_values("review_order")
        for c in cands.itertuples():
            if not slots: break
            row = make(c.sentence_id, slots[0], c.pool) if src_key == "amz" else make(c.sentence_id, slots[0])
            s = row["original_sentence"]
            if check(s)[0] or str(row["original_review_id"]) in reviews: continue
            if process.extractOne(norm(s), chosen, scorer=fuzz.token_set_ratio, score_cutoff=NDT): continue
            new.append(row); chosen.append(norm(s)); reviews.add(str(row["original_review_id"])); slots.pop(0)
        if slots: short[lab] = len(slots)
    return pd.concat([out, pd.DataFrame(new)], ignore_index=True), short, len(new)

D1, s1, n1 = build(d1, "dataset_1_dynasent", "ds", ds_row)
D2, s2, n2 = build(d2, "dataset_2_amazon", "amz", am_row)
D1 = D1[[c for c in KEEP_DS + ["final_change"] if c in D1.columns] + [c for c in ["crowd_agreement", "crowd_label_distribution"] if c in D1.columns]]
D2 = D2.drop(columns=[c for c in ["details_in", "rating_class_metadata_only", "sentiment_intensity"] if c in D2.columns])
D1 = D1.drop(columns=[c for c in ["sentiment_intensity"] if c in D1.columns])
os.makedirs(P, exist_ok=True)
D1.to_csv(f"{P}/dataset_1_dynasent_final.csv", index=False, encoding="utf-8")
D2.to_csv(f"{P}/dataset_2_amazon_final.csv", index=False, encoding="utf-8")
core = ["dataset_id", "sentence_id", "original_sentence", "sentiment_label", "source_dataset", "source_record_id", "source_category",
        "original_review_id", "annotation_method", "annotation_model", "annotation_confidence", "experiment_split"]
comb = pd.concat([D1[core], D2[core]], ignore_index=True)
comb.to_csv(f"{P}/combined_original_dataset.csv", index=False, encoding="utf-8")
comb[["dataset_id", "sentence_id", "original_sentence", "sentiment_label", "experiment_split"]].assign(
    genz_rewrite="", rewrite_model="", rewrite_date="", rewrite_notes="").to_csv(f"{P}/transformation_ready_dataset.csv", index=False, encoding="utf-8")
comb[["dataset_id", "sentence_id", "original_review_id", "sentiment_label", "experiment_split"]].to_csv(f"{P}/dataset_splits.csv", index=False, encoding="utf-8")
pd.DataFrame(rejected).to_csv(f"{P}/rejected_examples.csv", index=False, encoding="utf-8")
summary = {"replacements": {"dynasent": n1, "amazon": n2}, "shortfall": {"dynasent": s1, "amazon": s2},
           "removed": pd.DataFrame(rejected).groupby(["dataset_id", "removal_code"]).size().rename(lambda x: x).to_dict() if rejected else {}}
summary["removed"] = {f"{a}|{b}": int(v) for (a, b), v in pd.DataFrame(rejected).groupby(["dataset_id", "removal_code"]).size().items()}
json.dump(summary, open("data/logs/final/build_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1)); print(D1.sentiment_label.value_counts().to_dict(), D2.sentiment_label.value_counts().to_dict())
