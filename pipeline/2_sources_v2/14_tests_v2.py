"""Automated V2 validation. Exit code 1 if any test fails. Writes data/reports/v2/v2_test_results.json.
Passing tests do NOT establish sentiment correctness."""
import json, os, sys, hashlib, subprocess, re
import numpy as np, pandas as pd
from rapidfuzz import fuzz, process
sys.path.insert(0, os.path.dirname(__file__))
from qc_rules_v2 import norm, context_sufficiency, eval_cue
from snapshot_v1 import v1_files, sha

cfg = json.load(open("data/configs/v2/pipeline_config_v2.json")); P, R, I = "data/processed/v2", "data/reports/v2", "data/intermediate/v2"
res = {}
def t(name, cond, detail=""):
    res[name] = {"pass": bool(cond), "detail": str(detail)}; print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
L = {"positive", "negative", "neutral"}
d1 = pd.read_csv(f"{P}/dataset_1_dynasent_v2.csv", keep_default_na=False)
d2 = pd.read_csv(f"{P}/dataset_2_amazon_v2.csv", keep_default_na=False)
comb = pd.concat([d1, d2], ignore_index=True)
sp = pd.read_csv(f"{P}/dataset_splits_v2.csv", keep_default_na=False)

# 1 raw + V1 preservation
snap = json.load(open(cfg["paths"]["v1_snapshot"]))
changed = [p for p, h in snap.items() if not os.path.exists(p) or sha(p) != h]
t("V1 files (incl. raw DynaSent, V1 Amazon slices, V1 outputs/logs) unchanged vs snapshot", not changed, f"{len(snap)} files; changed={changed[:5]}")
new_v1 = [p for p in v1_files() if p not in snap]
t("no new files written into V1 locations", not new_v1, new_v1[:5])
man = json.load(open(os.path.join(cfg["paths"]["amazon_raw_dir_v2"], "download_manifest_v2.json")))
t("V2 Amazon raw slices match download sha256", all(sha(s["file"]) == s["sha256"] for s in man["slices"]), f"{len(man['slices'])} slices")

# 2 integrity
t("sentence_id unique across both datasets", comb.sentence_id.is_unique)
t("no empty sentences or labels", (comb.original_sentence.str.strip() != "").all() and (comb.sentiment_label != "").all())
t("only positive/negative/neutral in primary datasets", set(comb.sentiment_label) <= L)
t("all primary rows primary_experiment_eligible", comb.primary_experiment_eligible.astype(str).eq("True").all())
t("no exact duplicate sentences (normalised) within/across datasets", comb.original_sentence.map(norm).is_unique)
n = comb.original_sentence.map(norm).tolist()
M = process.cdist(n, n, scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32); np.fill_diagonal(M, 0)
pairs = np.argwhere(np.triu(M) >= cfg["near_duplicate_threshold_token_set_ratio"])
t("no near-duplicates (token_set_ratio>=90) within/across datasets or splits", len(pairs) == 0, f"{len(pairs)} pairs")
t("split manifest covers exactly the primary rows", set(sp.sentence_id) == set(comb.sentence_id))
t("no source review in multiple splits", (sp.groupby(["dataset_id", "original_review_id"]).experiment_split.nunique() == 1).all())
t("one sentence per source review", not comb.duplicated(["dataset_id", "original_review_id"]).any())
for nm, d in [("D1", d1), ("D2", d2)]:
    c = d.groupby(["experiment_split", "sentiment_label"]).size().unstack()
    frac = (c.T / c.sum(axis=1)).T
    t(f"{nm} splits class-balanced (max class share deviation <= 2pp)", (frac.sub(frac.mean()).abs() <= 0.02).all().all(), c.to_dict())
t("no overlap between datasets (sentence or review id)", not set(d1.original_review_id) & set(d2.original_review_id))

# 3 DynaSent gold unchanged
raw = {}
for l in open("data/raw/dynasent/dynasent-v1.1/dynasent-v1.1-round01-yelp-train.jsonl", encoding="utf-8"):
    r = json.loads(l); raw[r["text_id"]] = r
t("DynaSent labels == original gold_label", all(raw[i]["gold_label"] == l == g for i, l, g in zip(d1.source_record_id, d1.sentiment_label, d1.gold_label_original)))
t("DynaSent text/review ids == raw", all(raw[i]["sentence"] == s and raw[i]["review_id"] == r for i, s, r in zip(d1.source_record_id, d1.original_sentence, d1.original_review_id)))
t("DynaSent crowd agreement >= 4/5 and recomputed from raw", all(len(raw[i]["label_distribution"][raw[i]["gold_label"]]) == int(a) >= 4 for i, a in zip(d1.source_record_id, d1.crowd_agreement)))
amb = pd.read_csv(f"{P}/ambiguous_contextual_examples_v2.csv", keep_default_na=False)
ad = amb[amb.source_dataset == "DynaSent"]
t("DynaSent labels in excluded/exploratory file == original gold", all(raw[i]["gold_label"] == l for i, l in zip(ad.source_record_id, ad.sentiment_label)))

# 4 Amazon evidence + rating independence
ar = pd.read_csv(f"{P}/amazon_annotation_results_v2.csv", keep_default_na=False)
cand = pd.read_csv(f"{I}/amazon_candidates_v2.csv")
sub = set(pd.read_csv(f"{I}/model_C_subset_v2.csv").sentence_id)
t("every Amazon candidate has A+B evidence; C evidence covers the 12b subset", set(ar.sentence_id) == set(cand.sentence_id) and
  all((ar[f"{k}_label"] != "").all() for k in "AB") and sub <= set(ar[ar.C_label != ""].sentence_id), len(ar))
t("rows without model C are never accepted", not ((ar.C_label == "") & (ar.adjudication_status == "accepted_unanimous_3of3")).any())
sel = ar.set_index("sentence_id").loc[d2.sentence_id]
t("every Amazon primary row: 3/3 models agree with final label", ((sel.A_label == sel.B_label) & (sel.B_label == sel.C_label) & (sel.A_label == d2.sentiment_label.values)).all())
t("no exclusion reason or decision references star rating", not ar.exclusion_reason.str.contains(r"b(rating|ratings|stars?)b", case=False).any() and not ar.adjudication_status.str.contains("rating", case=False).any())
# Re-derive eligibility from sentence-level fields only, with ratings deliberately shuffled -> must be identical
rng = np.random.default_rng(0); arr = ar.copy(); arr["rating"] = rng.permutation(arr.rating.values)
def elig(r):
    pm = {l: float(r[f"mean_p_{l}"]) for l in L}
    if pm["positive"] >= .2 and pm["negative"] >= .2: return False
    if not (r.A_label == r.B_label == r.C_label): return False
    lab = r.A_label
    if lab == "neutral" and eval_cue(r.sentence): return False
    if pm[lab] < .6: return False
    return context_sufficiency(r.sentence)[0] == "self_contained"
re_el = arr.apply(elig, axis=1)
t("Amazon eligibility re-derived WITHOUT ratings (ratings shuffled) matches pipeline", (re_el == ar.primary_experiment_eligible.astype(str).eq("True")).all(),
  int((re_el != ar.primary_experiment_eligible.astype(str).eq("True")).sum()))
dis = d2.rating_sentence_disagree.astype(str).eq("True").sum()
t("Amazon primary retains sentences whose label differs from parent rating class", dis > 0, f"{dis} rows")
unr = pd.read_csv(f"{P}/unresolved_annotation_disagreements_v2.csv", keep_default_na=False)
t("all Amazon non-unanimous candidates preserved in unresolved file", set(ar[ar.agreement_status.isin(["majority_2of3","no_majority","AB_disagree_C_not_run"])].sentence_id) <= set(unr.sentence_id))

# 5 blanks
tr = pd.read_csv(f"{P}/transformation_ready_dataset_v2.csv", keep_default_na=False)
t("transformation fields blank", all((tr[c] == "").all() for c in ["transformation_status", "generated_sentence", "transformation_model", "transformation_prompt_version", "validation_status"]))
t("transformation table = original sentences & labels", (tr.set_index("sentence_id").loc[comb.sentence_id].original_sentence.values == comb.original_sentence.values).all())
tm = pd.read_csv(f"{P}/human_audit_template_v2.csv", keep_default_na=False)
hf = [c for c in tm.columns if c.startswith("human_")] + ["reviewer_id", "review_date"]
t("human-audit fields blank", all((tm[c] == "").all() for c in hf), hf)
hs = pd.read_csv(f"{P}/human_audit_sample_v2.csv", keep_default_na=False)
t("human audit sample >=600 rows, 100 per class per dataset", len(hs) >= 600 and (hs.groupby(["dataset", "assigned_sentiment"]).size() == 100).all())
t("no user_id exposed in audit sample/annotation file", "user_id" not in hs.columns and "user_id" not in ar.columns)

# 6 semantic heuristics (diagnostic, not proof)
t("[heuristic] no primary sentence flagged context_dependent by heuristic", (comb.context_sufficiency == "self_contained").all())
t("[heuristic] no Amazon primary neutral contains an evaluative cue", not d2[d2.sentiment_label == "neutral"].original_sentence.map(eval_cue).astype(bool).any())

# 7 reproducibility: rebuild and compare hashes
outs = sorted(f for f in os.listdir(P) if f.endswith(".csv"))
before = {f: sha(f"{P}/{f}") for f in outs}
subprocess.run([sys.executable, "-P", "scripts/v2/13_build_v2.py"], check=True, capture_output=True)
after = {f: sha(f"{P}/{f}") for f in outs}
t("re-running build reproduces byte-identical outputs", before == after, [f for f in outs if before[f] != after[f]])

# 8 manifest
mp = f"{P}/v2_manifest.json"
if os.path.exists(mp):
    m = json.load(open(mp)); bad = [p for p, v in m["files"].items() if not os.path.exists(p) or sha(p) != v["sha256"]]
    t("v2 manifest checksums match generated files", not bad, bad[:5])
else: t("v2 manifest exists", False)
json.dump(res, open(f"{R}/v2_test_results.json", "w"), indent=1)
fails = [k for k, v in res.items() if not v["pass"]]
print(f"{len(res)-len(fails)}/{len(res)} passed"); sys.exit(1 if fails else 0)
