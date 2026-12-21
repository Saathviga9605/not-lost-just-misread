"""Transformation-ready release: remove thin inputs from the final datasets and refill with richer sentences.
Inputs: final DynaSent (2,500), Amazon candidate release (2,491), existing V2 pools, neutral extension (05).
Review decisions (AI read-through, not human) are read from data/configs/final_transform/. Writes only */final_transform/."""
import json, os, re, sys, hashlib
import numpy as np, pandas as pd
from rapidfuzz import process, fuzz
sys.path.insert(0, "scripts/v2")
from qc_rules_v2 import check, context_sufficiency, eval_cue, norm, hkey

SEED = 20261106; T = {"positive": 834, "negative": 833, "neutral": 833}
P, C, I = "data/processed/final_transform", "data/configs/final_transform", "data/intermediate/v2"
for d in (P, C, "data/reports/final_transform", "data/logs/final_transform"): os.makedirs(d, exist_ok=True)
SAT = re.compile(r"\b(as (described|expected|pictured|advertised|shown|stated|listed)|like the (pic|picture|photo)s?|exactly like)\b", re.I)
SUBJ = re.compile(r"^(Purchased|Bought|Used|Ordered|Received|Arrived|Tried|Got|Gave|Installed|Had|Have|Has|Works|Worked|Looks|Does|Did|Only|Just|Makes|Keeps|Took|Playing|Using|Love|Loved|Needs|Came|Comes|Fits|Runs|Holds|Stays|Seems|Lasted)\b")
ABBR = re.compile(r"\b(yrs?|pic|pics|hr|hrs|mins?|thru|gonna|wanna|kinda|sorta)\b", re.I)
def weak(s, lab):
    r = []
    if len(s.split()) < 5: r.append("too_short(<5 words)")
    if SUBJ.match(s): r.append("no_subject(telegraphic)")
    if lab == "neutral" and SAT.search(s): r.append("satisfaction_phrase_in_neutral")
    if ABBR.search(s): r.append("informal_abbreviation")
    if s[0].islower(): r.append("lowercase_start")
    return ";".join(r)
def strong_enough(s, lab):   # replacements must be a bit richer than the removal threshold
    if s.count("(") != s.count(")") or s.count('"') % 2: return False   # truncated quote/bracket
    return len(s.split()) >= 6 and not weak(s, lab) and check(s)[0] is None and context_sufficiency(s)[0] == "self_contained" and " i " not in f" {s} "

rej = set(pd.read_csv(f"{C}/replacement_rejects.csv").sentence_id) if os.path.exists(f"{C}/replacement_rejects.csv") else set()
prior_bad = set(pd.read_csv("data/configs/final/ai_review_decisions.csv").query("code != 'KEEP'").sentence_id) \
          | set(pd.read_csv("data/configs/final/replacement_review.csv").query("decision == 'REJECT'").sentence_id)
d1 = pd.read_csv("data/processed/final/dataset_1_dynasent_final.csv", keep_default_na=False, dtype=str)
d2 = pd.read_csv("data/processed/final/dataset_2_amazon_final_2500_candidate.csv", keep_default_na=False, dtype=str)
meta = json.load(open(f"{I}/annotation_model_meta_v2.json"))
model_str = "; ".join(f"{k}={meta[k]['id']}@{meta[k]['revision'][:10]}" for k in "ABC")
chosen = [norm(s) for d in (d1, d2) for s, l in zip(d.original_sentence, d.sentiment_label) if not weak(s, l)]   # kept rows of BOTH datasets
removed = []

def ds_pool():
    ds = pd.read_csv(f"{I}/dynasent_assessed_v2.csv", keep_default_na=False, dtype=str)
    ds = ds[(ds.primary_experiment_eligible == "True")].sort_values("shuffle_rank", key=lambda x: x.astype(int))
    for r in ds.itertuples():
        yield r.gold_label, {"dataset_id": "dataset_1_dynasent_transform", "sentence_id": r.sentence_id, "original_sentence": r.sentence,
            "sentiment_label": r.gold_label, "source_dataset": "DynaSent", "source_record_id": r.text_id, "source_split": "round01-yelp-train",
            "source_category": "Yelp business review", "original_review_id": r.review_id, "original_rating": r.review_rating,
            "annotation_method": "Human gold (DynaSent crowdworkers)", "annotation_model": "",
            "annotation_confidence": f"{r.agreement}/5 crowdworkers chose gold_label", "quality_status": "Accepted",
            "quality_notes": "transform: replacement", "context_sufficiency": r.context_sufficiency, "sentiment_clarity": "clear",
            "primary_experiment_eligible": "True", "exclusion_reason": "", "adjudication_status": r.adjudication_status,
            "crowd_agreement": r.agreement, "crowd_label_distribution": r.label_distribution}
def amz_row(r, note):
    return {"dataset_id": "dataset_2_amazon_transform", "sentence_id": r.sentence_id, "original_sentence": r.sentence, "sentiment_label": r.lab,
            "source_dataset": "Amazon Reviews 2023", "source_record_id": r.review_id, "source_split": "full (no official split)",
            "source_category": r.category, "original_review_id": r.review_id, "original_rating": str(r.rating),
            "annotation_method": "Model-assisted (3-model unanimous; NOT human-validated)", "annotation_model": model_str,
            "annotation_confidence": f"mean_prob={float(getattr(r, 'mean_p_' + r.lab)):.3f} (uncalibrated)", "quality_status": "Accepted",
            "quality_notes": note, "context_sufficiency": "self_contained", "sentiment_clarity": "clear", "primary_experiment_eligible": "True",
            "exclusion_reason": "", "adjudication_status": "accepted_unanimous_3of3", "asin": r.asin, "parent_asin": r.parent_asin,
            "agreement_status": "unanimous_3of3", "model_labels": f"A={r.A_label}; B={r.B_label}; C={r.C_label}"}
def amz_pool():
    am = pd.read_csv(f"{I}/amazon_assessed_v2.csv", keep_default_na=False)
    am = am[(am.agreement_status == "unanimous_3of3") & am.primary_experiment_eligible & (am.assigned_label != "neutral")].copy()
    am["lab"] = am.assigned_label; am["k"] = am.review_id.map(lambda r: hkey(SEED, "amz_sample", r)); am = am.sort_values("k")
    for r in am.itertuples(): yield r.lab, amz_row(r, "transform: replacement (existing 3-model annotation)")
    ext = pd.read_csv("data/intermediate/final/neutral_ext_annotated.csv", keep_default_na=False)
    acc = set(pd.read_csv(f"{C}/neutral_ext_review.csv").query("decision == 'ACCEPT'").sentence_id) if os.path.exists(f"{C}/neutral_ext_review.csv") else set()
    ext = ext[(ext.unanimous_neutral.astype(str) == "True") & ext.sentence_id.isin(acc)].copy(); ext["lab"] = "neutral"
    for r in ext.sort_values("k").itertuples(): yield "neutral", amz_row(r, "transform: new neutral from existing V2 slices (3-model unanimous; AI read-through)")

def build(d, name, pool, need_extra):
    d = d.copy(); d["dataset_id"] = f"{name}_transform"
    d["weak_reason"] = [weak(s, l) for s, l in zip(d.original_sentence, d.sentiment_label)]
    gone = d[d.weak_reason != ""]; keep = d[d.weak_reason == ""].drop(columns="weak_reason")
    for r in gone.itertuples(): removed.append({"dataset_id": r.dataset_id, "sentence_id": r.sentence_id, "original_sentence": r.original_sentence,
        "sentiment_label": r.sentiment_label, "experiment_split": r.experiment_split, "removal_reason": r.weak_reason})
    global chosen; chosen += [norm(s) for s in keep.original_sentence]
    reviews = set(keep.original_review_id); slots = {l: list(gone[gone.sentiment_label == l].experiment_split) for l in T}
    for l, n in need_extra.items():   # fill an existing class shortfall by split deficit (largest remainder)
        cur = keep[keep.sentiment_label == l].experiment_split.value_counts().reindex(["train", "validation", "test"], fill_value=0) + pd.Series(slots[l]).value_counts().reindex(["train", "validation", "test"], fill_value=0)
        tgt = {"train": round(T[l] * .7), "validation": round(T[l] * .15)}; tgt["test"] = T[l] - tgt["train"] - tgt["validation"]
        slots[l] += [s for s in ["train", "validation", "test"] for _ in range(max(0, tgt[s] - cur[s]))][:n]
    new, proposals = [], []
    for lab, row in pool():
        if not slots.get(lab): continue
        s = row["original_sentence"]; sid = row["sentence_id"]
        if sid in rej or sid in prior_bad or sid in set(d.sentence_id) or row["original_review_id"] in reviews or not strong_enough(s, lab): continue
        if lab == "neutral" and eval_cue(s) and row["dataset_id"].startswith("dataset_2"): continue
        if process.extractOne(norm(s), chosen, scorer=fuzz.token_set_ratio, score_cutoff=90): continue
        row["experiment_split"] = slots[lab].pop(0); row["final_change"] = "replacement"
        new.append(row); proposals.append(row); chosen.append(norm(s)); reviews.add(row["original_review_id"])
    short = {l: len(v) for l, v in slots.items() if v}
    out = pd.concat([keep, pd.DataFrame(new)], ignore_index=True)
    out = out[[c for c in keep.columns if c in out.columns]]
    return out, short, pd.DataFrame(proposals)

D1, s1, p1 = build(d1, "dataset_1_dynasent", ds_pool, {})
D2, s2, p2 = build(d2, "dataset_2_amazon", amz_pool, {"neutral": T["neutral"] - int((d2.sentiment_label == "neutral").sum())})
D1.to_csv(f"{P}/dataset_1_dynasent_transform.csv", index=False, encoding="utf-8-sig")
D2.to_csv(f"{P}/dataset_2_amazon_transform.csv", index=False, encoding="utf-8-sig")
core = ["dataset_id", "sentence_id", "original_sentence", "sentiment_label", "source_dataset", "source_record_id", "source_category",
        "original_review_id", "annotation_method", "annotation_model", "annotation_confidence", "experiment_split"]
comb = pd.concat([D1[core], D2[core]], ignore_index=True)
comb.to_csv(f"{P}/combined_original_dataset.csv", index=False, encoding="utf-8-sig")
comb[["dataset_id", "sentence_id", "original_sentence", "sentiment_label", "experiment_split"]].assign(
    genz_rewrite="", rewrite_model="", rewrite_date="", rewrite_notes="").to_csv(f"{P}/transformation_ready_dataset.csv", index=False, encoding="utf-8-sig")
comb[["dataset_id", "sentence_id", "original_review_id", "sentiment_label", "experiment_split"]].to_csv(f"{P}/dataset_splits.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(removed).to_csv(f"{P}/removed_thin_inputs.csv", index=False, encoding="utf-8-sig")
pd.concat([p1, p2]).to_csv("data/logs/final_transform/replacements_used.csv", index=False, encoding="utf-8")
summ = {"removed": pd.DataFrame(removed).groupby(["dataset_id", "sentiment_label"]).size().pipe(lambda z: {f"{a}|{b}": int(v) for (a, b), v in z.items()}),
        "replacements": {"dynasent": len(p1), "amazon": len(p2)}, "shortfall": {"dynasent": s1, "amazon": s2},
        "counts": {"dynasent": D1.sentiment_label.value_counts().to_dict(), "amazon": D2.sentiment_label.value_counts().to_dict()}}
json.dump(summ, open("data/logs/final_transform/build_summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))
