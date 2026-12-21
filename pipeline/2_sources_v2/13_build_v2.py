"""Assess context/clarity/intensity, decide eligibility, sample, split and write all V2 dataset files.
Amazon labels/acceptance use sentence-level model evidence only; star ratings are metadata."""
import json, os, sys, random, collections
import numpy as np, pandas as pd
from rapidfuzz import fuzz, process
sys.path.insert(0, os.path.dirname(__file__))
from qc_rules_v2 import context_sufficiency, eval_cue, norm, hkey

cfg = json.load(open("data/configs/v2/pipeline_config_v2.json")); seed = cfg["random_seed"]
I, P = cfg["paths"]["intermediate_dir"], cfg["paths"]["processed_dir"]; os.makedirs(P, exist_ok=True)
AN = cfg["annotation"]; ACC = AN["acceptance"]; BANDS = AN["intensity_bands_mean_prob_of_label"]
T = cfg["targets"]["class_counts"]; NDT = cfg["near_duplicate_threshold_token_set_ratio"]
L3 = ["negative", "neutral", "positive"]; MK = ["A", "B", "C"]
meta = json.load(open(f"{I}/annotation_model_meta_v2.json"))
ann = None
for k in MK:
    a = pd.read_csv(f"{I}/annot_v2_model_{k}.csv").drop_duplicates("sentence_id", keep="last")
    ann = a if ann is None else ann.merge(a, on="sentence_id", how="left")   # C was run only on a subset (12b)
model_str = "; ".join(f"{k}={meta[k]['id']}@{meta[k]['revision'][:10]}" for k in MK)

def evidence(r):
    ks = [k for k in MK if isinstance(r.get(f"{k}_label"), str)]
    pm = {l: np.mean([r[f"{k}_p_{l}"] for k in ks]) for l in L3}
    labs = [r[f"{k}_label"] for k in ks]; c = collections.Counter(labs); top, n = c.most_common(1)[0]
    if len(ks) == 2: return pm, (top if n == 2 else ""), ("AB_agree_C_not_run" if n == 2 else "AB_disagree_C_not_run")
    status = "unanimous_3of3" if n == 3 else ("majority_2of3" if n == 2 else "no_majority")
    return pm, (top if n >= 2 else ""), status

def intensity(lab, p):
    if lab == "neutral": return "not_applicable"
    for band in ("strong", "moderate", "weak"):
        if p >= BANDS[band]: return band
    return "uncertain"

# ---------------- Amazon assessment ----------------
am = pd.read_csv(f"{I}/amazon_candidates_v2.csv").merge(ann, on="sentence_id", how="left")
assert am["A_label"].notna().all() and am["B_label"].notna().all(), "annotation incomplete"
rating_class = lambda x: "negative" if x <= 2 else ("neutral" if x == 3 else "positive")
recs = []
for r in am.to_dict("records"):
    pm, maj, status = evidence(r); s = r["sentence"]
    ctx, ctx_note = context_sufficiency(s); cue = eval_cue(s)
    lab, clarity, adj, reason = "", "ambiguous", "", ""
    if pm["positive"] >= 0.20 and pm["negative"] >= 0.20:
        clarity, adj, reason = "mixed", "excluded_mixed_model_evidence", "mixed_polarity_model_evidence"
    elif status == "AB_agree_C_not_run":
        if ctx != "self_contained": adj, reason = "excluded_context_prefilter", f"context:{ctx}:{ctx_note} (model C not run)"
        elif maj == "neutral" and cue: lab, adj, reason = maj, "excluded_possible_implicit_polarity", f"neutral_with_evaluative_cue:{cue} (model C not run)"
        else: adj, reason = "not_assessed_beyond_capacity", "polar pool beyond seeded model-C cap (not needed for quota)"
    elif status != "unanimous_3of3":
        adj, reason = "unresolved_disagreement", f"model_disagreement:{status}"
    else:
        lab = maj
        if lab == "neutral" and cue:
            adj, reason = "excluded_possible_implicit_polarity", f"neutral_with_evaluative_cue:{cue}"
        elif pm[lab] < (ACC["neutral_min_mean_prob"] if lab == "neutral" else ACC["polar_min_mean_prob"]):
            adj, reason = "excluded_weak_consensus", "unanimous_but_low_mean_probability"
        else:
            clarity, adj = "clear", "accepted_unanimous_3of3"
    elig = clarity == "clear" and ctx == "self_contained"
    if clarity == "clear" and not elig: reason = f"context:{ctx}:{ctx_note}"
    rc = rating_class(r["rating"])
    recs.append({**r, "mean_p_negative": pm["negative"], "mean_p_neutral": pm["neutral"], "mean_p_positive": pm["positive"],
                 "majority_label": maj, "agreement_status": status, "assigned_label": lab,
                 "context_sufficiency": ctx, "context_note": ctx_note, "evaluative_cue": cue,
                 "sentiment_clarity": clarity, "sentiment_intensity": intensity(lab, pm[lab]) if clarity == "clear" else "uncertain",
                 "adjudication_status": adj, "exclusion_reason": reason, "primary_experiment_eligible": elig,
                 "rating_class": rc, "rating_sentence_disagree": bool(lab) and lab != rc})
am = pd.DataFrame(recs)

# ---------------- DynaSent assessment ----------------
ds = pd.read_csv(f"{I}/dynasent_assessment_pool.csv").merge(ann, on="sentence_id", how="left")
assert ds["A_label"].notna().all()
recs = []
for r in ds.to_dict("records"):
    pm, maj, status = evidence(r); g = r["gold_label"]; s = r["sentence"]
    ctx, ctx_note = context_sufficiency(s); notes = []
    clarity, adj, reason = "clear", "human_gold_accepted", ""
    if status in ("unanimous_3of3", "AB_agree_C_not_run") and maj != g and pm[maj] >= 0.80:
        clarity, adj, reason = "ambiguous", "human_gold_contested_by_models", f"models_unanimously_predict_{maj}"
    if pm["positive"] >= 0.20 and pm["negative"] >= 0.20: notes.append("model_mixed_signal(diagnostic_only)")
    if g == "neutral" and eval_cue(s): notes.append(f"neutral_with_evaluative_cue:{eval_cue(s)}(diagnostic_only)")
    elig = clarity == "clear" and ctx == "self_contained"
    if clarity == "clear" and not elig: reason = f"context:{ctx}:{ctx_note}"; adj = "human_gold_kept_context_excluded"
    recs.append({**r, "mean_p_negative": pm["negative"], "mean_p_neutral": pm["neutral"], "mean_p_positive": pm["positive"],
                 "model_majority_label": maj, "model_agreement_status": status, "context_sufficiency": ctx, "context_note": ctx_note,
                 "sentiment_clarity": clarity,
                 "sentiment_intensity": intensity(g, pm[g]) if clarity == "clear" else "uncertain",
                 "adjudication_status": adj, "exclusion_reason": reason, "primary_experiment_eligible": elig,
                 "diagnostic_notes": "; ".join(notes)})
ds = pd.DataFrame(recs)

# ---------------- Sampling ----------------
rng = random.Random(seed); chosen_norm = []; nd_log = []
def near_dup(s):
    if not chosen_norm: return None
    m = process.extractOne(norm(s), chosen_norm, scorer=fuzz.token_set_ratio, score_cutoff=NDT); return m
ds_sel, used_rev = [], set(); cnt = collections.Counter()
for r in ds.sort_values("shuffle_rank").to_dict("records"):
    g = r["gold_label"]
    if not r["primary_experiment_eligible"] or cnt[g] >= T[g]: continue
    if r["review_id"] in used_rev: nd_log.append((r["sentence_id"], "same_review_already_sampled")); continue
    if near_dup(r["sentence"]): nd_log.append((r["sentence_id"], "near_duplicate")); continue
    ds_sel.append(r["sentence_id"]); used_rev.add(r["review_id"]); chosen_norm.append(norm(r["sentence"])); cnt[g] += 1
ds_short = {k: T[k] - cnt[k] for k in T if cnt[k] < T[k]}
am_sel = []; cats = cfg["amazon"]["categories"]; acnt = collections.Counter()
for lab in ["positive", "negative", "neutral"]:
    q = {}
    for c in cats:
        ids = sorted(am[(am.primary_experiment_eligible) & (am.assigned_label == lab) & (am.category == c)].sentence_id,
                     key=lambda x: hkey(seed, "amz_sample", x)); q[c] = ids
    while acnt[lab] < T[lab] and any(q.values()):
        for c in cats:
            if acnt[lab] >= T[lab]: break
            while q[c]:
                sid = q[c].pop(0); s = am.loc[am.sentence_id == sid, "sentence"].iloc[0]
                if near_dup(s): nd_log.append((sid, "near_duplicate")); continue
                am_sel.append(sid); chosen_norm.append(norm(s)); acnt[lab] += 1; break
am_short = {k: T[k] - acnt[k] for k in T if acnt[k] < T[k]}
print("DynaSent selected", dict(cnt), "shortfall", ds_short); print("Amazon selected", dict(acnt), "shortfall", am_short)
ndd = dict(nd_log)
ds["sampling_decision"] = ds.sentence_id.map(lambda x: "selected" if x in set(ds_sel) else ndd.get(x, ""))
am["sampling_decision"] = am.sentence_id.map(lambda x: "selected" if x in set(am_sel) else ndd.get(x, ""))
for d in (ds, am):
    d.loc[(d.sampling_decision == "") & d.primary_experiment_eligible, "sampling_decision"] = "eligible_not_sampled"
    d.loc[d.sampling_decision == "", "sampling_decision"] = "not_eligible"
ds["sampling_rank"] = ds.sentence_id.map({s: i for i, s in enumerate(ds_sel)})
am["sampling_rank"] = am.sentence_id.map({s: i for i, s in enumerate(am_sel)})

# ---------------- Final tables ----------------
CORE = ["dataset_id", "sentence_id", "original_sentence", "sentiment_label", "source_dataset", "source_record_id", "source_split",
        "source_category", "original_review_id", "original_rating", "annotation_method", "annotation_model", "annotation_confidence",
        "quality_status", "quality_notes", "context_sufficiency", "sentiment_clarity", "sentiment_intensity",
        "primary_experiment_eligible", "exclusion_reason", "adjudication_status"]
def ds_rows(d):
    return pd.DataFrame({"dataset_id": "dataset_1_dynasent_v2", "sentence_id": d.sentence_id, "original_sentence": d.sentence,
        "sentiment_label": d.gold_label, "source_dataset": "DynaSent", "source_record_id": d.text_id,
        "source_split": "round01-yelp-train", "source_category": "Yelp business review", "original_review_id": d.review_id,
        "original_rating": d.review_rating, "annotation_method": "Human gold (DynaSent crowdworkers)",
        "annotation_model": "", "annotation_confidence": d.agreement.astype(str) + "/5 crowdworkers chose gold_label",
        "quality_status": np.where(d.primary_experiment_eligible, "Accepted", "Excluded_from_primary"),
        "quality_notes": "qc_rules_v2 passed; " + d.context_note.fillna("") + "; " + d.diagnostic_notes.fillna(""),
        "context_sufficiency": d.context_sufficiency, "sentiment_clarity": d.sentiment_clarity,
        "sentiment_intensity": d.sentiment_intensity, "primary_experiment_eligible": d.primary_experiment_eligible,
        "exclusion_reason": d.exclusion_reason, "adjudication_status": d.adjudication_status,
        # source-specific
        "gold_label_original": d.gold_label, "crowd_agreement": d.agreement, "crowd_label_distribution": d.label_distribution,
        "intensity_source": "model-estimated (mean of 3 uncalibrated model probabilities for gold label)",
        "model_majority_label_diagnostic": d.model_majority_label, "model_agreement_status_diagnostic": d.model_agreement_status})
def am_rows(d):
    return pd.DataFrame({"dataset_id": "dataset_2_amazon_v2", "sentence_id": d.sentence_id, "original_sentence": d.sentence,
        "sentiment_label": d.assigned_label, "source_dataset": "Amazon Reviews 2023", "source_record_id": d.review_id,
        "source_split": "full (no official split)", "source_category": d.category, "original_review_id": d.review_id,
        "original_rating": d.rating, "annotation_method": "Model-assisted (3-model unanimous; NOT human-validated)",
        "annotation_model": model_str,
        "annotation_confidence": "mean_prob=" + d[["mean_p_negative", "mean_p_neutral", "mean_p_positive"]].max(axis=1).round(3).astype(str) + " (uncalibrated)",
        "quality_status": np.where(d.primary_experiment_eligible, "Accepted", "Excluded_from_primary"),
        "quality_notes": "qc_rules_v2 passed; " + d.context_note.fillna(""),
        "context_sufficiency": d.context_sufficiency, "sentiment_clarity": d.sentiment_clarity,
        "sentiment_intensity": d.sentiment_intensity, "primary_experiment_eligible": d.primary_experiment_eligible,
        "exclusion_reason": d.exclusion_reason, "adjudication_status": d.adjudication_status,
        "asin": d.asin, "parent_asin": d.parent_asin, "rating_class_metadata_only": d.rating_class,
        "rating_sentence_disagree": d.rating_sentence_disagree, "agreement_status": d.agreement_status,
        "details_in": "amazon_annotation_results_v2.csv"})
D1 = ds_rows(ds[ds.sampling_decision == "selected"].sort_values("sampling_rank"))
D2 = am_rows(am[am.sampling_decision == "selected"].sort_values("sampling_rank"))

def split(df):
    r2 = random.Random(seed); out = {}
    for lab in sorted(df.sentiment_label.unique()):
        g = sorted(df[df.sentiment_label == lab].original_review_id.unique(), key=lambda x: hkey(seed, "split", x))
        n = len(g); a = round(n * cfg["splits"]["train"]); b = a + round(n * cfg["splits"]["validation"])
        for i, x in enumerate(g): out[(lab, x)] = "train" if i < a else ("validation" if i < b else "test")
    return [out[(l, x)] for l, x in zip(df.sentiment_label, df.original_review_id)]
for D in (D1, D2): D["experiment_split"] = split(D)
D1.to_csv(f"{P}/dataset_1_dynasent_v2.csv", index=False, encoding="utf-8")
D2.to_csv(f"{P}/dataset_2_amazon_v2.csv", index=False, encoding="utf-8")
comb = pd.concat([D1[CORE + ["experiment_split"]], D2[CORE + ["experiment_split"]]], ignore_index=True)
comb.to_csv(f"{P}/combined_original_dataset_v2.csv", index=False, encoding="utf-8")
comb[["sentence_id", "dataset_id", "original_review_id", "sentiment_label", "source_split", "experiment_split"]].to_csv(f"{P}/dataset_splits_v2.csv", index=False, encoding="utf-8")
tr = comb[["sentence_id", "dataset_id", "original_sentence", "sentiment_label", "experiment_split"]].copy()
for c in ["transformation_status", "generated_sentence", "transformation_model", "transformation_prompt_version", "validation_status"]: tr[c] = ""
tr.to_csv(f"{P}/transformation_ready_dataset_v2.csv", index=False, encoding="utf-8")

# Amazon detailed annotation evidence (every candidate)
keep = [c for c in am.columns if c not in ("review_text",)]
am[keep].assign(annotation_provenance=model_str + "; inference: cpu, batch 32, max_len 128, softmax (uncalibrated); NLI conversion for C").to_csv(
    f"{P}/amazon_annotation_results_v2.csv", index=False, encoding="utf-8")

# Ambiguous / contextual / exploratory-mixed collection
mixed = pd.read_csv(f"{I}/dynasent_mixed_exploratory.csv")
amb = pd.concat([
    ds_rows(ds[~ds.primary_experiment_eligible]).assign(collection="dynasent_excluded_context_or_contested"),
    am_rows(am[~am.primary_experiment_eligible]).assign(collection="amazon_excluded_ambiguous_mixed_or_contextual",
                                                         provisional_majority_label=am[~am.primary_experiment_eligible].majority_label.values),
    pd.DataFrame({"dataset_id": "dynasent_mixed_exploratory", "sentence_id": mixed.sentence_id, "original_sentence": mixed.sentence,
                  "sentiment_label": "mixed", "source_dataset": "DynaSent", "source_record_id": mixed.text_id, "source_split": "round01-yelp-train",
                  "original_review_id": mixed.review_id, "original_rating": mixed.review_rating, "annotation_method": "Human gold (mixed)",
                  "annotation_confidence": mixed.agreement.astype(str) + "/5", "sentiment_clarity": "mixed",
                  "primary_experiment_eligible": False, "exclusion_reason": "human_gold_mixed", "collection": "dynasent_mixed_exploratory"})],
    ignore_index=True)
amb.to_csv(f"{P}/ambiguous_contextual_examples_v2.csv", index=False, encoding="utf-8")
unres = pd.concat([
    am[am.agreement_status.isin(["majority_2of3","no_majority","AB_disagree_C_not_run"])].assign(dataset="amazon"),
    ds[ds.adjudication_status == "human_gold_contested_by_models"].assign(dataset="dynasent")], ignore_index=True)
cols = ["dataset", "sentence_id", "sentence", "gold_label", "rating", "category"] + [f"{k}_{x}" for k in MK for x in ("label", "conf")] + \
       ["mean_p_negative", "mean_p_neutral", "mean_p_positive", "agreement_status", "model_agreement_status", "majority_label",
        "model_majority_label", "adjudication_status", "exclusion_reason"]
unres[[c for c in cols if c in unres.columns]].to_csv(f"{P}/unresolved_annotation_disagreements_v2.csv", index=False, encoding="utf-8")

# Rejections: rule stage + assessment stage + sampling skips
rr = pd.read_csv(f"{I}/rule_rejected_v2.csv", dtype=str, keep_default_na=False)
ex = pd.concat([pd.DataFrame({"sentence_id": d.sentence_id, "source": src, "source_record_id": d[rid], "original_text": d.sentence,
                              "source_label": d[lab].astype(str), "rejection_reason": d.exclusion_reason,
                              "filtering_stage": "context_sentiment_assessment"})
                for d, src, rid, lab in [(ds[~ds.primary_experiment_eligible], "DynaSent-R1", "text_id", "gold_label"),
                                         (am[~am.primary_experiment_eligible], "AmazonReviews2023", "review_id", "majority_label")]])
sk = pd.concat([pd.DataFrame({"sentence_id": d.sentence_id, "source": src, "source_record_id": d[rid], "original_text": d.sentence,
                              "source_label": d[lab].astype(str), "rejection_reason": d.sampling_decision, "filtering_stage": "sampling"})
                for d, src, rid, lab in [(ds[ds.sampling_decision.isin(["near_duplicate", "same_review_already_sampled"])], "DynaSent-R1", "text_id", "gold_label"),
                                         (am[am.sampling_decision == "near_duplicate"], "AmazonReviews2023", "review_id", "assigned_label")]])
pd.concat([rr, ex, sk], ignore_index=True).to_csv(f"{P}/rejected_examples_v2.csv", index=False, encoding="utf-8")

# Human audit sample (100/class/dataset) + blank template
def ctx_text(d):
    return ("PREV: " + d.context_prev.fillna("").astype(str) + " || NEXT: " + d.context_next.fillna("").astype(str))
a1 = ds[ds.sampling_decision == "selected"]; a2 = am[am.sampling_decision == "selected"]
s1 = a1.groupby("gold_label").sample(100, random_state=seed); s2 = a2.groupby("assigned_label").sample(100, random_state=seed)
def aud(d, name, lab):
    return pd.DataFrame({"audit_id": [f"aud_{name}_{i:03d}" for i in range(len(d))], "dataset": name, "sentence_id": d.sentence_id.values,
        "original_sentence": d.sentence.values, "assigned_sentiment": d[lab].values,
        "parent_review_rating": (d.review_rating if "review_rating" in d else d.rating).values,
        "source_category": (d.category.values if "category" in d else "Yelp business review"),
        **{f"model_{k}_label": d[f"{k}_label"].values for k in MK}, **{f"model_{k}_conf": d[f"{k}_conf"].round(3).values for k in MK},
        "annotation_confidence_note": (d.agreement.astype(str) + "/5 crowdworkers" if "agreement" in d else "3/3 models; mean_prob=" + d[["mean_p_negative", "mean_p_neutral", "mean_p_positive"]].max(axis=1).round(3).astype(str)).values,
        "context_sufficiency_auto": d.context_sufficiency.values, "sentiment_intensity_auto": d.sentiment_intensity.values,
        "neighbouring_sentences": ctx_text(d).values,
        "parent_review_text": (d.review_text.values if "review_text" in d else "not distributed with DynaSent v1.1; neighbouring sentences reconstructed from Round 1 file")})
audit = pd.concat([aud(s1, "dynasent", "gold_label"), aud(s2, "amazon", "assigned_label")], ignore_index=True)
audit.to_csv(f"{P}/human_audit_sample_v2.csv", index=False, encoding="utf-8")
tmpl = audit[["audit_id", "dataset", "sentence_id", "original_sentence", "assigned_sentiment"]].copy()
for c in ["human_review_label", "human_context_sufficiency", "human_sentiment_clarity", "human_sentiment_intensity", "human_decision", "human_reason", "reviewer_id", "review_date"]: tmpl[c] = ""
tmpl.to_csv(f"{P}/human_audit_template_v2.csv", index=False, encoding="utf-8")

# Persist assessment frames for reports/tests
ds.to_csv(f"{I}/dynasent_assessed_v2.csv", index=False, encoding="utf-8"); am.drop(columns=["review_text"]).to_csv(f"{I}/amazon_assessed_v2.csv", index=False, encoding="utf-8")
json.dump({"dynasent_selected": dict(cnt), "dynasent_shortfall": ds_short, "amazon_selected": dict(acnt), "amazon_shortfall": am_short,
           "sampling_skips": dict(collections.Counter(v for _, v in nd_log))}, open(f"{I}/sampling_summary_v2.json", "w"), indent=1)
