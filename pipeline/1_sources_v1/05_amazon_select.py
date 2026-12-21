"""Combine two-model annotations, apply the documented acceptance rule, and sample 2,500 sentences
balanced across classes and round-robin across categories (one sentence per review)."""
import json, os, random, collections, sys
import pandas as pd
from rapidfuzz import fuzz, process
sys.path.insert(0, os.path.dirname(__file__))
from qc_rules import norm, check_audit_v2

cfg = json.load(open("data/configs/pipeline_config.json")); AN = cfg["annotation"]; T = cfg["targets"]["class_counts"]
inter = "data/intermediate/amazon"
c = pd.read_csv(f"{inter}/amazon_candidates.csv")
a = pd.read_csv(f"{inter}/annot_model_a.csv"); b = pd.read_csv(f"{inter}/annot_model_b.csv")
df = c.merge(a, on="sentence_id").merge(b, on="sentence_id")
assert len(df) == len(c), "annotation incomplete"

def decide(r):
    a2, _ = check_audit_v2(r.sentence)
    if a2: return "reject", f"audit_v2:{a2}"
    if r.model_a_label != r.model_b_label: return "reject", "model_disagreement"
    if r.model_a_label != r.weak_label: return "reject", f"sentence_label_{r.model_a_label}_inconsistent_with_review_rating_class"
    if r.model_a_conf < AN["min_conf_a"]: return "reject", "low_confidence_model_a"
    if r.model_b_conf < AN["min_conf_b"]: return "reject", "low_confidence_model_b"
    return "eligible", "both_models_agree_with_intended_class_high_confidence"
df[["annotation_decision", "decision_reason"]] = df.apply(lambda r: pd.Series(decide(r)), axis=1)
df["models_agree"] = df.model_a_label == df.model_b_label
df["annotation_prompt"] = "N/A (sequence-classification models; input = raw sentence, no prompt)"

rng = random.Random(cfg["random_seed"])
cats = cfg["amazon"]["categories"]
chosen, chosen_norm, near = [], [], []
for lab in ["positive", "negative", "neutral"]:
    queues = {}
    for cat in cats:
        ids = sorted(df[(df.annotation_decision == "eligible") & (df.weak_label == lab) & (df.category == cat)].sentence_id)
        rng.shuffle(ids); queues[cat] = ids
    n = 0
    while n < T[lab] and any(queues.values()):
        for cat in cats:                                   # round-robin keeps categories balanced
            if n >= T[lab]: break
            while queues[cat]:
                sid = queues[cat].pop(0)
                s = norm(df.loc[df.sentence_id == sid, "sentence"].iloc[0])
                m = process.extractOne(s, chosen_norm, scorer=fuzz.token_set_ratio,
                                       score_cutoff=cfg["filters"]["near_duplicate_threshold_token_set_ratio"]) if chosen_norm else None
                if m: near.append((sid, chosen[m[2]])); continue
                chosen.append(sid); chosen_norm.append(s); n += 1; break
    if n < T[lab]: print("SHORTFALL", lab, n, T[lab])
nd = dict(near)
df.loc[df.sentence_id.isin(nd), ["annotation_decision", "decision_reason"]] = ["reject", "near_duplicate"]
df.loc[df.sentence_id.isin(chosen), "annotation_decision"] = "selected"
df.loc[df.annotation_decision == "eligible", "annotation_decision"] = "eligible_not_sampled"
df.to_csv(f"{inter}/amazon_annotation_full.csv", index=False, encoding="utf-8")

sel = df[df.annotation_decision == "selected"]
rows = [{
    "dataset_id": "dataset_2_amazon", "sentence_id": r.sentence_id, "original_sentence": r.sentence,
    "sentiment_label": r.model_a_label, "source_dataset": "Amazon Reviews 2023", "source_record_id": r.review_id,
    "source_split": "full (raw review file; dataset has no official split)", "source_category": r.category,
    "original_review_id": r.review_id, "original_rating": r.rating, "annotation_method": "Model-assisted validated",
    "annotation_model": f"{AN['model_a']['id']}@{r.model_a_revision[:10]} + {AN['model_b']['id']}@{r.model_b_revision[:10]}",
    "annotation_confidence": f"p_a={r.model_a_conf:.3f}; p_b={r.model_b_conf:.3f}",
    "quality_status": "Accepted",
    "quality_notes": f"rule QC passed; both models={r.model_a_label}; consistent with review rating {int(r.rating)}; asin={r.asin}; parent_asin={r.parent_asin}; sentence {r.sentence_index+1}/{r.n_sentences_in_review}"}
    for r in sel.itertuples()]
pd.DataFrame(rows).to_csv(f"{inter}/amazon_selected.csv", index=False, encoding="utf-8")
st = {"candidates": len(df), "decisions": df.annotation_decision.value_counts().to_dict(),
      "decision_reasons": df.decision_reason.value_counts().to_dict(),
      "model_agreement_rate": float(df.models_agree.mean()),
      "agreement_by_weak_class": df.groupby("weak_label").models_agree.mean().to_dict(),
      "model_a_vs_weak_label_agreement": float((df.model_a_label == df.weak_label).mean()),
      "model_b_vs_weak_label_agreement": float((df.model_b_label == df.weak_label).mean()),
      "confusion_model_a_vs_b": pd.crosstab(df.model_a_label, df.model_b_label).to_dict(),
      "confusion_weak_vs_model_a": pd.crosstab(df.weak_label, df.model_a_label).to_dict(),
      "eligible_by_class_category": df[df.decision_reason.str.startswith("both")].groupby(["weak_label", "category"]).size().rename(lambda x: "|".join(x)).to_dict() if False else
          {f"{k[0]}|{k[1]}": int(v) for k, v in df[df.decision_reason == "both_models_agree_with_intended_class_high_confidence"].groupby(["weak_label", "category"]).size().items()},
      "selected_by_class_category": {f"{k[0]}|{k[1]}": int(v) for k, v in sel.groupby(["weak_label", "category"]).size().items()}}
from sklearn.metrics import cohen_kappa_score
st["cohen_kappa_model_a_b"] = float(cohen_kappa_score(df.model_a_label, df.model_b_label))
json.dump(st, open(f"{inter}/amazon_selection_stats.json", "w"), indent=1)
print(json.dumps(st, indent=1))
