"""Efficiency step: model C is run only on Amazon sentences whose outcome it can still change.
Acceptance needs 3/3 unanimity, so A!=B rows are already unresolved; context-dependent rows and
neutral rows with an evaluative cue are already excluded. Of the remaining polar rows, a seeded
hash-ordered subset is taken (sampling need ~833/class). Rules only; star ratings not used."""
import sys, os, json, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from qc_rules_v2 import eval_cue, context_sufficiency, hkey
cfg = json.load(open("data/configs/v2/pipeline_config_v2.json")); seed = cfg["random_seed"]; I = cfg["paths"]["intermediate_dir"]
POLAR_CAP = 1500
A = pd.read_csv(f"{I}/annot_v2_model_A.csv").drop_duplicates("sentence_id", keep="last")
B = pd.read_csv(f"{I}/annot_v2_model_B.csv").drop_duplicates("sentence_id", keep="last")
am = pd.read_csv(f"{I}/amazon_candidates_v2.csv")[["sentence_id", "sentence", "review_id"]]
m = am.merge(A[["sentence_id", "A_label"]], on="sentence_id").merge(B[["sentence_id", "B_label"]], on="sentence_id")
m = m[(m.A_label == m.B_label) & m.sentence.map(lambda s: context_sufficiency(s)[0] == "self_contained")]
m = m[~((m.A_label == "neutral") & (m.sentence.map(eval_cue) != ""))]
m["k"] = m.review_id.map(lambda r: hkey(seed, "amz_sample", r)); m = m.sort_values("k")
sub = pd.concat([m[m.A_label == "neutral"], m[m.A_label == "positive"].head(POLAR_CAP), m[m.A_label == "negative"].head(POLAR_CAP)])
sub[["sentence_id"]].to_csv(f"{I}/model_C_subset_v2.csv", index=False)
print(sub.A_label.value_counts().to_dict(), len(sub))
