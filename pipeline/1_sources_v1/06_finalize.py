"""Build final datasets, transformation table, grouped stratified splits, rejection log,
statistics, figures, audit samples and manifest; then run validation checks (fails loudly)."""
import json, os, random, hashlib, collections, statistics as S
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

cfg = json.load(open("data/configs/pipeline_config.json")); seed = cfg["random_seed"]; T = cfg["targets"]["class_counts"]
P, R = "data/processed", "data/reports"; FIG = f"{R}/figures"; os.makedirs(FIG, exist_ok=True)
COLS = ["dataset_id", "sentence_id", "original_sentence", "sentiment_label", "source_dataset", "source_record_id", "source_split",
        "source_category", "original_review_id", "original_rating", "annotation_method", "annotation_model",
        "annotation_confidence", "quality_status", "quality_notes"]
d1 = pd.read_csv("data/intermediate/dynasent/dynasent_selected.csv", dtype=str, keep_default_na=False)[COLS]
d2 = pd.read_csv("data/intermediate/amazon/amazon_selected.csv", dtype=str, keep_default_na=False)[COLS]

# ---- splits: grouped by review id, stratified by label, deterministic
def split(df):
    rng = random.Random(seed); out = {}
    for lab in sorted(df.sentiment_label.unique()):
        groups = sorted(df[df.sentiment_label == lab].original_review_id.unique()); rng.shuffle(groups)
        n = len(groups); a = round(n * cfg["splits"]["train"]); b = a + round(n * cfg["splits"]["validation"])
        for i, g in enumerate(groups): out[(lab, g)] = "train" if i < a else ("validation" if i < b else "test")
    return [out[(l, g)] for l, g in zip(df.sentiment_label, df.original_review_id)]
for d in (d1, d2): d["split"] = split(d)
d1.drop(columns="split").to_csv(f"{P}/dataset_1_dynasent.csv", index=False, encoding="utf-8")
d2.drop(columns="split").to_csv(f"{P}/dataset_2_amazon.csv", index=False, encoding="utf-8")
comb = pd.concat([d1, d2], ignore_index=True)
comb.drop(columns="split").to_csv(f"{P}/combined_original_dataset.csv", index=False, encoding="utf-8")
comb[["sentence_id", "dataset_id", "original_review_id", "sentiment_label", "split"]].to_csv(f"{P}/dataset_splits.csv", index=False, encoding="utf-8")
tr = comb[["sentence_id", "original_sentence", "sentiment_label"]].copy()
for c, v in [("transformation_status", "pending"), ("generated_sentence", ""), ("transformation_model", ""),
             ("transformation_prompt_version", ""), ("validation_status", "")]: tr[c] = v
tr.to_csv(f"{P}/transformation_ready_dataset.csv", index=False, encoding="utf-8")

# ---- rejection log + annotation results
rj = pd.concat([pd.read_csv("data/intermediate/dynasent/dynasent_rejected.csv", dtype=str, keep_default_na=False),
                pd.read_csv("data/intermediate/amazon/amazon_rule_rejected.csv", dtype=str, keep_default_na=False)], ignore_index=True)
ann = pd.read_csv("data/intermediate/amazon/amazon_annotation_full.csv", dtype=str, keep_default_na=False)
ar = ann[ann.annotation_decision == "reject"]
rj = pd.concat([rj, pd.DataFrame({"sentence_id": ar.sentence_id, "source": "AmazonReviews2023", "source_record_id": ar.review_id,
                "original_text": ar.sentence, "sentiment_label": "", "rejection_reason": ar.decision_reason.str.replace("audit_v2:", "", regex=False),
                "filtering_stage": np.where(ar.decision_reason.str.startswith("audit_v2:"), "audit_v2", "sentence_level_annotation")})], ignore_index=True)
rj.to_csv(f"{P}/rejected_examples.csv", index=False, encoding="utf-8")
ann.to_csv(f"{P}/amazon_annotation_results.csv", index=False, encoding="utf-8")

# ---- audit samples: 100 per class per dataset
aud = pd.concat([d.groupby("sentiment_label").sample(100, random_state=seed) for d in (d1, d2)])[["dataset_id", "sentence_id", "sentiment_label", "source_category", "original_sentence"]]
aud.to_csv(f"{R}/audit_sample.csv", index=False, encoding="utf-8")

# ---- validation checks
checks = {}
def chk(name, cond): checks[name] = bool(cond); print(("PASS " if cond else "FAIL ") + name)
for name, d in [("dataset_1", d1), ("dataset_2", d2)]:
    chk(f"{name}: 2500 accepted rows", (d.quality_status == "Accepted").sum() == 2500 and len(d) == 2500)
    chk(f"{name}: class counts", d.sentiment_label.value_counts().to_dict() == T)
    chk(f"{name}: no empty sentences/labels", (d.original_sentence.str.strip() != "").all() and d.sentiment_label.isin(T).all())
    chk(f"{name}: unique sentence ids", d.sentence_id.is_unique)
    chk(f"{name}: unique sentences", d.original_sentence.is_unique)
    chk(f"{name}: no review leakage across splits", (d.groupby("original_review_id").split.nunique() == 1).all())
    chk(f"{name}: utf-8 round-trip", all(s.encode("utf-8").decode("utf-8") == s for s in d.original_sentence))
chk("schemas identical", list(d1.columns) == list(d2.columns))
chk("sentence ids unique across combined", comb.sentence_id.is_unique)
chk("dataset_2 every row has annotation evidence", (d2.annotation_model != "").all() and d2.sentence_id.isin(ann[ann.annotation_decision == "selected"].sentence_id).all())
chk("dataset_1 all annotation_method Human gold", (d1.annotation_method == "Human gold").all())
chk("no generated sentences", (tr.generated_sentence == "").all())

# ---- statistics
def L(s): return s.str.split().str.len()
stats = {"seed": seed, "checks": checks}
for name, d in [("dataset_1_dynasent", d1), ("dataset_2_amazon", d2)]:
    w = L(d.original_sentence)
    stats[name] = {"rows": len(d), "class_counts": d.sentiment_label.value_counts().to_dict(),
                   "split_counts": d.groupby(["split", "sentiment_label"]).size().unstack().to_dict(orient="index"),
                   "category_counts": d.source_category.value_counts().to_dict(),
                   "category_by_class": {f"{a}|{b}": int(v) for (a, b), v in d.groupby(["source_category", "sentiment_label"]).size().items()},
                   "words_mean": round(w.mean(), 2), "words_median": float(w.median()),
                   "words_by_class": {k: {"mean": round(g.mean(), 2), "median": float(g.median()), "min": int(g.min()), "max": int(g.max())}
                                      for k, g in w.groupby(d.sentiment_label)},
                   "chars_mean": round(d.original_sentence.str.len().mean(), 2),
                   "contains_contraction_pct": round(100 * d.original_sentence.str.contains(r"\w'\w").mean(), 1)}
stats["rejections"] = {"total": len(rj), "by_source_stage": {f"{a}|{b}": int(v) for (a, b), v in rj.groupby(["source", "filtering_stage"]).size().items()},
                       "by_reason": {f"{a}|{b}": int(v) for (a, b), v in rj.assign(r=rj.rejection_reason.str.split(":").str[0]).groupby(["source", "r"]).size().items()}}
stats["dynasent_pipeline"] = json.load(open("data/intermediate/dynasent/dynasent_stats.json"))
stats["amazon_candidates"] = json.load(open("data/intermediate/amazon/amazon_candidate_stats.json"))
stats["amazon_annotation"] = json.load(open("data/intermediate/amazon/amazon_selection_stats.json"))
json.dump(stats, open(f"{R}/dataset_statistics.json", "w"), indent=1, default=str)

# ---- figures (fixed hue order per class; one axis; light grid)
C = {"positive": "#2a6fdb", "neutral": "#8a8f98", "negative": "#d1560b"}; ORD = ["positive", "neutral", "negative"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5", "axes.axisbelow": True})
fig, ax = plt.subplots(figsize=(7, 4)); x = np.arange(2)
for i, lab in enumerate(ORD):
    v = [d[d.sentiment_label == lab].shape[0] for d in (d1, d2)]
    bars = ax.bar(x + (i - 1) * 0.26, v, 0.24, color=C[lab], label=lab); ax.bar_label(bars, fontsize=8)
ax.set_xticks(x, ["Dataset 1: DynaSent R1", "Dataset 2: Amazon 2023"]); ax.set_ylabel("sentences"); ax.legend(frameon=False)
ax.set_title("Sentiment class distribution by dataset"); fig.tight_layout(); fig.savefig(f"{FIG}/class_distribution.png", dpi=150); plt.close(fig)

ct = d2.groupby(["source_category", "sentiment_label"]).size().unstack()[ORD]
fig, ax = plt.subplots(figsize=(8, 4.5)); left = np.zeros(len(ct))
for lab in ORD:
    ax.barh(ct.index, ct[lab], left=left, color=C[lab], label=lab, edgecolor="white", linewidth=1.5); left += ct[lab].values
for y, t in enumerate(left): ax.text(t + 3, y, int(t), va="center", fontsize=8)
ax.set_xlabel("sentences"); ax.set_title("Dataset 2 (Amazon): sentences per category and class"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.tight_layout(); fig.savefig(f"{FIG}/amazon_category_distribution.png", dpi=150); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (nm, d) in zip(axs, [("Dataset 1: DynaSent R1", d1), ("Dataset 2: Amazon 2023", d2)]):
    w = L(d.original_sentence)
    ax.boxplot([w[d.sentiment_label == l] for l in ORD], tick_labels=ORD, widths=0.5)
    ax.set_title(nm); ax.set_ylabel("words per sentence")
fig.suptitle("Sentence length by sentiment"); fig.tight_layout(); fig.savefig(f"{FIG}/sentence_lengths.png", dpi=150); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 5))
for ax, src in zip(axs, ["DynaSent-R1", "AmazonReviews2023"]):
    r = rj[rj.source == src].rejection_reason.str.split(":").str[0].value_counts().head(14)[::-1]
    ax.barh(r.index, r.values, color="#5b6472"); ax.set_title(f"{src}: top rejection reasons", fontsize=10); ax.tick_params(axis="y", labelsize=7)
    for y, v in enumerate(r.values): ax.text(v, y, f" {v}", va="center", fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/rejection_reasons.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
mets = {"mean words": [stats[k]["words_mean"] for k in ("dataset_1_dynasent", "dataset_2_amazon")],
        "median words": [stats[k]["words_median"] for k in ("dataset_1_dynasent", "dataset_2_amazon")],
        "% with contraction": [stats[k]["contains_contraction_pct"] for k in ("dataset_1_dynasent", "dataset_2_amazon")]}
for i, (lab, col) in enumerate([("DynaSent R1", "#2a6fdb"), ("Amazon 2023", "#d1560b")]):
    b = ax.bar(np.arange(3) + (i - .5) * 0.36, [v[i] for v in mets.values()], 0.34, color=col, label=lab); ax.bar_label(b, fontsize=8)
ax.set_xticks(np.arange(3), list(mets)); ax.legend(frameon=False); ax.set_title("Dataset comparison")
fig.tight_layout(); fig.savefig(f"{FIG}/dataset_comparison.png", dpi=150); plt.close(fig)

# ---- manifest
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
files = {}
for root in (P, R, "data/configs"):
    for dp, _, fs in os.walk(root):
        for f in fs: p = os.path.join(dp, f).replace("\\", "/"); files[p] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
raw = {}
for dp, _, fs in os.walk("data/raw"):
    for f in fs: p = os.path.join(dp, f).replace("\\", "/"); raw[p] = sha(p)
json.dump({"generated_by": "scripts/06_finalize.py", "seed": seed, "source_zip_sha256": sha(cfg["paths"]["dynasent_zip"]),
           "outputs": files, "raw_files_sha256": raw, "all_checks_passed": all(checks.values())},
          open(f"{P}/dataset_manifest.json", "w"), indent=1)
print("ALL CHECKS PASSED" if all(checks.values()) else "SOME CHECKS FAILED")
