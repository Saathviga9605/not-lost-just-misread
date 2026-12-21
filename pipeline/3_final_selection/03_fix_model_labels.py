"""Metadata-only fix: fill empty model_labels from the existing V2 annotation results (no models rerun).
Writes data/processed/final/dataset_2_amazon_final_metadata_fixed.csv; the original final file is not modified."""
import json, hashlib, re
import pandas as pd

SRC = "data/processed/final/dataset_2_amazon_final.csv"
OUT = "data/processed/final/dataset_2_amazon_final_metadata_fixed.csv"
h0 = hashlib.sha256(open(SRC, "rb").read()).hexdigest()
d = pd.read_csv(SRC, keep_default_na=False, dtype=str)
ann = pd.read_csv("data/processed/v2/amazon_annotation_results_v2.csv", keep_default_na=False, dtype=str).set_index("sentence_id")
a = ann.loc[d.sentence_id]
recovered = "A=" + a.A_label.values + "; B=" + a.B_label.values + "; C=" + a.C_label.values
empty = d.model_labels == ""
fixed = d.copy(); fixed.loc[empty, "model_labels"] = recovered[empty.values]
fixed.to_csv(OUT, index=False, encoding="utf-8")

res = []
def t(n, ok, info=""): res.append({"check": n, "passed": bool(ok), "info": str(info)}); print("PASS" if ok else "FAIL", n, info)
t("original final file unchanged", hashlib.sha256(open(SRC, "rb").read()).hexdigest() == h0)
t("same rows, order and IDs", (fixed.sentence_id.values == d.sentence_id.values).all() and len(fixed) == 2486)
t("only model_labels changed, only where it was empty", fixed.drop(columns="model_labels").equals(d.drop(columns="model_labels")) and (fixed.model_labels[~empty] == d.model_labels[~empty]).all(), f"{int(empty.sum())} filled")
t("no empty model_labels", (fixed.model_labels != "").all())
t("existing (replacement-row) model_labels equal the annotation results", (d.model_labels[~empty].values == recovered[~empty.values]).all(), int((~empty).sum()))
parsed = fixed.model_labels.str.extract(r"A=(\w+); B=(\w+); C=(\w+)")
t("A, B and C all equal sentiment_label on every row", (parsed.eq(fixed.sentiment_label, axis=0)).all().all())
t("agreement_status unanimous_3of3 on every row", (fixed.agreement_status == "unanimous_3of3").all())
mp = a[["mean_p_negative", "mean_p_neutral", "mean_p_positive"]].astype(float)
conf = fixed.annotation_confidence.str.extract(r"mean_prob=([\d.]+)")[0].astype(float)
t("annotation_confidence = mean probability of the label (>= 0.60)", ((conf.values - mp.max(axis=1).values).__abs__() < 6e-4).all() and (conf >= 0.6).all())
pm = sum(a[f"{k}_p_{l}"].astype(float) for k in "ABC" for l in ["x"] if False) if False else None
t("mean probabilities recomputable from per-model probabilities", all(
    ((sum(a[f"{k}_p_{l}"].astype(float) for k in "ABC") / 3 - a[f"mean_p_{l}"].astype(float)).abs() < 1e-6).all() for l in ["negative", "neutral", "positive"]))
t("annotation_model names all three pinned models", fixed.annotation_model.str.contains("j-hartmann.*cardiffnlp.*deberta", regex=True).all())
json.dump(res, open("data/logs/final/metadata_fix_check.json", "w"), indent=1)
print(f"{sum(r['passed'] for r in res)}/{len(res)} passed")
