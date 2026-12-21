"""Independent final audit: reopen outputs and recompute everything from raw sources."""
import json, hashlib, pandas as pd
ok = True
def t(name, c):
    global ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + name)
d1 = pd.read_csv("data/processed/dataset_1_dynasent.csv", keep_default_na=False)
d2 = pd.read_csv("data/processed/dataset_2_amazon.csv", keep_default_na=False)
sp = pd.read_csv("data/processed/dataset_splits.csv"); tr = pd.read_csv("data/processed/transformation_ready_dataset.csv", keep_default_na=False)
for n, d in [("D1", d1), ("D2", d2)]:
    t(f"{n} rows 2500", len(d) == 2500); print(n, d.sentiment_label.value_counts().to_dict())
# DynaSent: label and text match the raw gold_label exactly
raw = {}
for l in open("data/raw/dynasent/dynasent-v1.1/dynasent-v1.1-round01-yelp-train.jsonl", encoding="utf-8"):
    r = json.loads(l); raw[r["text_id"]] = r
t("D1 ids exist in R1 train", d1.source_record_id.isin(raw).all())
t("D1 labels == raw gold_label", all(raw[i]["gold_label"] == l for i, l in zip(d1.source_record_id, d1.sentiment_label)))
t("D1 text == raw sentence", all(raw[i]["sentence"] == s for i, s in zip(d1.source_record_id, d1.original_sentence)))
t("D1 review ids == raw", all(raw[i]["review_id"] == r for i, r in zip(d1.source_record_id, d1.original_review_id)))
# Amazon: text is a verbatim substring of the raw review; label is the model consensus, not inherited from the rating
ann = pd.read_csv("data/processed/amazon_annotation_results.csv", keep_default_na=False).set_index("sentence_id")
cand = pd.read_csv("data/intermediate/amazon/amazon_candidates.csv").set_index("sentence_id")
rev = {}
man = json.load(open("data/raw/amazon/download_manifest.json"))
for s in man["slices"]:
    for ln in open(s["file"], "rb").read().split(b"\n"):
        try: r = json.loads(ln.decode("utf-8"))
        except Exception: continue
        rid = "amz_" + hashlib.sha1(f"{r['user_id']}|{r['asin']}|{r['timestamp']}".encode()).hexdigest()[:16]
        rev[rid] = r
t("D2 review ids found in raw slices", d2.original_review_id.isin(rev).all())
t("D2 sentence is verbatim substring of raw review text", all(s in rev[r]["text"] for s, r in zip(d2.original_sentence, d2.original_review_id)))
t("D2 rating matches raw", all(float(rev[r]["rating"]) == float(x) for r, x in zip(d2.original_review_id, d2.original_rating)))
a = ann.loc[d2.sentence_id]
t("D2 label == model A == model B", ((a.model_a_label == d2.sentiment_label.values) & (a.model_b_label == d2.sentiment_label.values)).all())
t("D2 every row annotated and selected", (a.annotation_decision == "selected").all())
print("D2 share of all candidates whose model-A label differs from the rating class:", round((ann.model_a_label != ann.weak_label).mean(), 3))
# leakage, duplicates, transformations
t("no review in >1 split", (sp.groupby(["dataset_id", "original_review_id"]).split.nunique() == 1).all())
t("split ids == dataset ids", set(sp.sentence_id) == set(d1.sentence_id) | set(d2.sentence_id))
t("no duplicate sentences", d1.original_sentence.is_unique and d2.original_sentence.is_unique)
t("no generated sentences", (tr.generated_sentence == "").all() and (tr.transformation_model == "").all())
# raw untouched
m = json.load(open("data/processed/dataset_manifest.json"))
t("raw files unchanged vs manifest", all(hashlib.sha256(open(p, "rb").read()).hexdigest() == h for p, h in m["raw_files_sha256"].items()))
t("zip unchanged", hashlib.sha256(open("dynasent-v1.1.zip", "rb").read()).hexdigest().startswith("33001cf3"))
t("Amazon slices match download sha256", all(hashlib.sha256(open(s["file"], "rb").read()).hexdigest() == s["sha256"] for s in man["slices"]))
print("FINAL AUDIT PASSED" if ok else "FINAL AUDIT FAILED")
