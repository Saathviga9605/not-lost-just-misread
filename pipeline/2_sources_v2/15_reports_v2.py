"""V2 statistics, figures, generated reports (processing / annotation / sampling / comparison) and manifest."""
import json, os, sys, re, collections, hashlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score
sys.path.insert(0, os.path.dirname(__file__))
from qc_rules_v2 import context_sufficiency, eval_cue

cfg = json.load(open("data/configs/v2/pipeline_config_v2.json"))
P, R, I = "data/processed/v2", "data/reports/v2", "data/intermediate/v2"; F = f"{R}/figures"; os.makedirs(F, exist_ok=True)
d1 = pd.read_csv(f"{P}/dataset_1_dynasent_v2.csv"); d2 = pd.read_csv(f"{P}/dataset_2_amazon_v2.csv")
ar = pd.read_csv(f"{P}/amazon_annotation_results_v2.csv"); ds = pd.read_csv(f"{I}/dynasent_assessed_v2.csv")
rej = pd.read_csv(f"{P}/rejected_examples_v2.csv"); cs = json.load(open(f"{I}/candidate_stats_v2.json"))
ss = json.load(open(f"{I}/sampling_summary_v2.json")); meta = json.load(open(f"{I}/annotation_model_meta_v2.json"))
v1a = pd.read_csv("data/processed/dataset_1_dynasent.csv"); v1b = pd.read_csv("data/processed/dataset_2_amazon.csv")
ORD = ["positive", "neutral", "negative"]; C = {"positive": "#2a6fdb", "neutral": "#8a8f98", "negative": "#d1560b"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5", "axes.axisbelow": True})
def W(s): return s.str.split().str.len()
def save(fig, n): fig.tight_layout(); fig.savefig(f"{F}/{n}.png", dpi=150); plt.close(fig)

# ---------- statistics ----------
MK = ["A", "B", "C"]
# C was run only on the 12b subset (A==B, self-contained, no neutral cue) -> C pairs computed on that subset only
def _pair(a, b):
    d = ar.dropna(subset=[f"{a}_label", f"{b}_label"]); return d[f"{a}_label"], d[f"{b}_label"]
kap = {f"{a}-{b}": round(cohen_kappa_score(*_pair(a, b)), 3) for a, b in [("A", "B"), ("A", "C"), ("B", "C")]}
raw_agree = {f"{a}-{b}": round(float((lambda x, y: (x == y).mean())(*_pair(a, b))), 3) for a, b in [("A", "B"), ("A", "C"), ("B", "C")]}
kap["note"] = "A-B over all Amazon candidates; A-C and B-C only over the model-C subset (rows where A==B), so they are not comparable to A-B"
unan = ar[ar.agreement_status == "unanimous_3of3"]
ar["rating_class"] = ar.rating.map(lambda x: "negative" if x <= 2 else ("neutral" if x == 3 else "positive"))
def dstats(d):
    w = W(d.original_sentence)
    return {"rows": len(d), "class_counts": d.sentiment_label.value_counts().to_dict(),
            "split_by_class": {f"{a}|{b}": int(v) for (a, b), v in d.groupby(["experiment_split", "sentiment_label"]).size().items()},
            "words_mean": round(w.mean(), 2), "words_median": float(w.median()),
            "words_by_class": {k: {"mean": round(g.mean(), 2), "median": float(g.median())} for k, g in w.groupby(d.sentiment_label)},
            "intensity_by_class": {f"{a}|{b}": int(v) for (a, b), v in d.groupby(["sentiment_label", "sentiment_intensity"]).size().items()},
            "contains_contraction_pct": round(100 * d.original_sentence.str.contains(r"\w'\w|\w’\w").mean(), 1),
            "contains_contrastive_pct": round(100 * d.original_sentence.str.contains(r"\b(but|however|although|though)\b", case=False).mean(), 1)}
S = {"seed": cfg["random_seed"], "candidate_stats": cs, "sampling": ss,
     "dataset_1_dynasent_v2": dstats(d1), "dataset_2_amazon_v2": dstats(d2),
     "amazon_category_by_class": {f"{a}|{b}": int(v) for (a, b), v in d2.groupby(["source_category", "sentiment_label"]).size().items()},
     "amazon_primary_rating_disagree": int(d2.rating_sentence_disagree.sum()),
     "amazon_primary_rating_disagree_by_class": d2[d2.rating_sentence_disagree].sentiment_label.value_counts().to_dict(),
     "amazon_annotation": {"candidates": len(ar), "agreement_status": ar.agreement_status.value_counts().to_dict(),
                           "pairwise_raw_agreement": raw_agree, "pairwise_cohen_kappa": kap,
                           "fleiss_like_unanimity_rate": round(float((ar.agreement_status == "unanimous_3of3").mean()), 3),
                           "label_distribution_per_model": {k: ar[f"{k}_label"].value_counts().to_dict() for k in MK},
                           "unanimous_label_by_rating": {f"{int(a)}|{b}": int(v) for (a, b), v in unan.groupby(["rating", "A_label"]).size().items()},
                           "unanimous_label_vs_rating_class_disagree_pct": round(float((unan.A_label != unan.rating.map(lambda x: "negative" if x <= 2 else ("neutral" if x == 3 else "positive"))).mean() * 100), 1),
                           "clarity": ar.sentiment_clarity.value_counts().to_dict(), "adjudication_status": ar.adjudication_status.value_counts().to_dict(),
                           "context": ar.context_sufficiency.value_counts().to_dict(),
                           "eligible_by_class": ar[ar.primary_experiment_eligible].assigned_label.value_counts().to_dict(),
                           "eligible_by_class_category": {f"{a}|{b}": int(v) for (a, b), v in ar[ar.primary_experiment_eligible].groupby(["assigned_label", "category"]).size().items()},
                           "neutral_cue_exclusions": int((ar.adjudication_status == "excluded_possible_implicit_polarity").sum()),
                           "top_neutral_cues": ar[ar.adjudication_status == "excluded_possible_implicit_polarity"].evaluative_cue.value_counts().head(15).to_dict(),
                           "model_meta": meta},
     "dynasent_assessment": {"pool": len(ds), "clarity": ds.sentiment_clarity.value_counts().to_dict(), "context": ds.context_sufficiency.value_counts().to_dict(),
                             "adjudication_status": ds.adjudication_status.value_counts().to_dict(),
                             "eligible_by_class": ds[ds.primary_experiment_eligible].gold_label.value_counts().to_dict(),
                             "contested_by_gold": ds[ds.adjudication_status == "human_gold_contested_by_models"].groupby(["gold_label", "model_majority_label"]).size().pipe(lambda z: {f"{g}->{m}": int(v) for (g, m), v in z.items()}),
                             "model_majority_vs_gold_agreement": round(float((ds.model_majority_label == ds.gold_label).mean()), 3)},
     "rejections": {"total_rows": len(rej), "by_source_stage": {f"{a}|{b}": int(v) for (a, b), v in rej.groupby(["source", "filtering_stage"]).size().items()},
                    "by_reason": {f"{a}|{b}": int(v) for (a, b), v in rej.assign(r=rej.rejection_reason.astype(str).str.split(":").str[0]).groupby(["source", "r"]).size().sort_values(ascending=False).items()}}}
# V1 vs V2 heuristic comparison (same heuristics applied to both versions)
def qual(d, sent_col="original_sentence"):
    s = d[sent_col]; ctx = s.map(lambda x: context_sufficiency(x)[0])
    neu = d[d.sentiment_label == "neutral"][sent_col]
    return {"pct_context_dependent_or_unclear(heuristic)": round(100 * (ctx != "self_contained").mean(), 1),
            "pct_neutral_with_evaluative_cue": round(100 * neu.map(lambda x: bool(eval_cue(x))).mean(), 1),
            "pct_contrastive_marker": round(100 * s.str.contains(r"\b(but|however|although|though)\b", case=False).mean(), 1),
            "pct_contraction": round(100 * s.str.contains(r"\w'\w|\w’\w").mean(), 1),
            "mean_words": round(W(s).mean(), 2)}
S["v1_vs_v2"] = {"dynasent_v1": qual(v1a), "dynasent_v2": qual(d1), "amazon_v1": qual(v1b), "amazon_v2": qual(d2),
                 "overlap_dynasent_v1_v2_sentence_ids": int(len(set(v1a.sentence_id) & set(d1.sentence_id))),
                 "overlap_amazon_v1_v2_review_ids": int(len(set(v1b.original_review_id) & set(d2.original_review_id)))}
json.dump(S, open(f"{R}/v2_dataset_statistics.json", "w"), indent=1, default=str)

# ---------- figures ----------
fig, ax = plt.subplots(figsize=(7, 4)); x = np.arange(2)
for i, lab in enumerate(ORD):
    b = ax.bar(x + (i - 1) * .26, [(d.sentiment_label == lab).sum() for d in (d1, d2)], .24, color=C[lab], label=lab); ax.bar_label(b, fontsize=8)
ax.set_xticks(x, ["Dataset 1 v2: DynaSent", "Dataset 2 v2: Amazon"]); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1)); ax.set_title("V2 class distribution"); save(fig, "01_class_distribution")
cc = d2.source_category.value_counts()
fig, ax = plt.subplots(figsize=(7, 4)); ax.barh(cc.index[::-1], cc.values[::-1], color="#5b6472")
for y, v in enumerate(cc.values[::-1]): ax.text(v, y, f" {v}", va="center", fontsize=8)
ax.set_title("Amazon v2: sentences per category"); save(fig, "02_amazon_category_distribution")
ct = d2.groupby(["source_category", "sentiment_label"]).size().unstack().reindex(columns=ORD).fillna(0)
fig, ax = plt.subplots(figsize=(8, 4.5)); left = np.zeros(len(ct))
for lab in ORD: ax.barh(ct.index, ct[lab], left=left, color=C[lab], label=lab, edgecolor="white", linewidth=1.5); left += ct[lab].values
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1)); ax.set_title("Amazon v2: class by category"); save(fig, "03_class_by_category")
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
st = ar.agreement_status.value_counts(); axs[0].bar(st.index, st.values, color="#5b6472"); axs[0].bar_label(axs[0].containers[0], fontsize=8); axs[0].set_title("Amazon candidates: model agreement"); axs[0].tick_params(axis="x", labelrotation=30, labelsize=7)
kp = {k: v for k, v in kap.items() if k != "note"}; axs[1].bar(list(kp), list(kp.values()), color="#2a6fdb"); axs[1].bar_label(axs[1].containers[0], fontsize=8); axs[1].set_ylim(0, 1); axs[1].set_title("Cohen's kappa (A-C, B-C on C subset only)", fontsize=9)
save(fig, "04_annotation_agreement")
fig, axs = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
for ax, k in zip(axs, MK):
    ax.hist(ar[f"{k}_conf"], bins=30, color="#5b6472"); ax.set_title(f"Model {k}: max softmax score\n({meta[k]['id'].split('/')[1][:32]})", fontsize=8)
fig.suptitle("Amazon candidates: confidence distributions (uncalibrated)", fontsize=10); save(fig, "05_confidence_distributions")
h = pd.crosstab(unan.rating.astype(int), unan.A_label).reindex(columns=["negative", "neutral", "positive"])
hn = h.div(h.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(6, 4)); im = ax.imshow(hn.values, cmap="Blues", vmin=0, vmax=1)
for i in range(hn.shape[0]):
    for j in range(hn.shape[1]): ax.text(j, i, f"{hn.values[i,j]:.2f}\n(n={h.values[i,j]})", ha="center", va="center", fontsize=7, color="black" if hn.values[i, j] < .6 else "white")
ax.set_xticks(range(3), hn.columns); ax.set_yticks(range(5), [f"{r}★" for r in hn.index]); ax.grid(False)
ax.set_title("Unanimous sentence label vs parent review rating\n(row-normalised)", fontsize=10); save(fig, "06_rating_vs_sentence_label")
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (nm, d) in zip(axs, [("DynaSent v2", d1), ("Amazon v2", d2)]):
    ax.boxplot([W(d[d.sentiment_label == l].original_sentence) for l in ORD], tick_labels=ORD, widths=.5); ax.set_title(nm); ax.set_ylabel("words")
save(fig, "07_sentence_lengths")
fig, ax = plt.subplots(figsize=(7, 4)); cats = ["self_contained", "context_dependent", "unclear"]
for i, (nm, v) in enumerate([("DynaSent assessed pool", ds.context_sufficiency), ("Amazon candidates", ar.context_sufficiency)]):
    vc = v.value_counts(normalize=True).reindex(cats).fillna(0) * 100
    b = ax.bar(np.arange(3) + (i - .5) * .38, vc.values, .36, label=nm, color=["#2a6fdb", "#d1560b"][i]); ax.bar_label(b, fmt="%.1f", fontsize=8)
ax.set_xticks(range(3), cats); ax.set_ylabel("% of assessed sentences"); ax.legend(frameon=False); ax.set_title("Context sufficiency (heuristic)"); save(fig, "08_context_sufficiency")
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True); ib = ["strong", "moderate", "weak", "uncertain"]
for ax, (nm, d) in zip(axs, [("DynaSent v2 (model-estimated)", d1), ("Amazon v2 (model-estimated)", d2)]):
    for i, lab in enumerate(["positive", "negative"]):
        v = d[d.sentiment_label == lab].sentiment_intensity.value_counts().reindex(ib).fillna(0)
        b = ax.bar(np.arange(4) + (i - .5) * .38, v.values, .36, color=C[lab], label=lab); ax.bar_label(b, fmt="%d", fontsize=7)
    ax.set_xticks(range(4), ib); ax.set_title(nm, fontsize=9); ax.legend(frameon=False)
fig.suptitle("Sentiment intensity of polar sentences (neutral = not_applicable)", fontsize=10); save(fig, "09_sentiment_intensity")
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, src in zip(axs, ["DynaSent-R1", "AmazonReviews2023"]):
    r = rej[rej.source == src].rejection_reason.astype(str).str.split(":").str[0].value_counts().head(14)[::-1]
    ax.barh(r.index, r.values, color="#5b6472"); ax.tick_params(axis="y", labelsize=7); ax.set_title(f"{src}: top exclusion reasons (v2)", fontsize=10)
    for y, v in enumerate(r.values): ax.text(v, y, f" {v}", va="center", fontsize=7)
save(fig, "10_exclusion_reasons")
vv = S["v1_vs_v2"]; mets = ["pct_context_dependent_or_unclear(heuristic)", "pct_neutral_with_evaluative_cue", "pct_contrastive_marker", "pct_contraction"]
fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, src in zip(axs, ["dynasent", "amazon"]):
    for i, ver in enumerate(["v1", "v2"]):
        b = ax.bar(np.arange(4) + (i - .5) * .38, [vv[f"{src}_{ver}"][m] for m in mets], .36, label=ver.upper(), color=["#8a8f98", "#2a6fdb"][i]); ax.bar_label(b, fmt="%.1f", fontsize=7)
    ax.set_xticks(range(4), ["context-dep.\n(heuristic)", "neutral w/\neval. cue", "contrastive\nmarker", "contraction"], fontsize=8); ax.set_title(src); ax.legend(frameon=False); ax.set_ylabel("% of sentences")
fig.suptitle("V1 vs V2 (same heuristics applied to both)", fontsize=10); save(fig, "11_v1_vs_v2_quality")

# ---------- generated reports ----------
aa = S["amazon_annotation"]; da = S["dynasent_assessment"]
def tbl(d, h=("key", "value")): return "| " + " | ".join(h) + " |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in d.items())
cat_tbl = "| Category | positive | neutral | negative | total |\n|---|---|---|---|---|\n" + "\n".join(
    f"| {c} | {int(ct.loc[c,'positive'])} | {int(ct.loc[c,'neutral'])} | {int(ct.loc[c,'negative'])} | {int(ct.loc[c].sum())} |" for c in ct.index)
elig_cc = pd.Series(aa["eligible_by_class_category"]);
open(f"{R}/v2_data_processing_report.md", "w", encoding="utf-8").write(f"""# V2 Data Processing Report
Generated by `scripts/v2/15_reports_v2.py` from `v2_dataset_statistics.json`. Seed {cfg['random_seed']}. CPU-only.

## Counts by stage (reported separately)
### DynaSent Round 1 (train only)
| Stage | Count |
|---|---|
| Raw records | {cs['ds_records']} |
| Rejected: label (missing / <4/5 agreement) | {cs['ds_reject_label']} |
| Rejected: review in R1 dev/test | {cs['ds_reject_leakage']} |
| Rejected by qc_rules_v2 (basic+length+fragment+language+register+social+inclusion) | {sum(v for k, v in cs.items() if k.startswith('ds_reject_') and k not in ('ds_reject_label', 'ds_reject_leakage', 'ds_reject_dedup'))} |
| Rejected: exact duplicate | {cs.get('ds_reject_dedup', 0)} |
| Rule-eligible (pos / neu / neg) | {cs['ds_rule_eligible_positive']} / {cs['ds_rule_eligible_neutral']} / {cs['ds_rule_eligible_negative']} |
| Mixed-gold exploratory (≥4/5, rule-passed) | {cs['ds_mixed_exploratory']} |
| Assessment pool (first {cfg['dynasent']['assessment_pool_per_class']}/class of seeded shuffle) | {da['pool']} |
| Primary-eligible after context/contest checks | {sum(da['eligible_by_class'].values())} ({da['eligible_by_class']}) |
| Selected | {len(d1)} |

### Amazon Reviews 2023
| Stage | Count |
|---|---|
| Slices (8 categories × 25 × 1 MB, seeded random offsets) | {len(json.load(open('data/raw/amazon_v2/download_manifest_v2.json'))['slices'])} |
| Reviews parsed / unique | {cs['amz_reviews_parsed']} / {cs['amz_unique_reviews']} |
| Rating distribution (unique) | 1★ {cs['amz_rating_1']} · 2★ {cs['amz_rating_2']} · 3★ {cs['amz_rating_3']} · 4★ {cs['amz_rating_4']} · 5★ {cs['amz_rating_5']} |
| Reviews inspected (rating-stratified, 800/stratum/category) | {cs['amz_reviews_inspected']} |
| Sentences extracted from inspected reviews | {cs['amz_sentences_extracted']} |
| Reviews with no valid sentence | {cs['amz_reviews_without_valid_sentence']} |
| Candidates (1 random valid sentence / review) | {cs['amz_candidates']} |
| Annotated by 3 models | {aa['candidates']} |
| Primary-eligible | {sum(aa['eligible_by_class'].values())} ({aa['eligible_by_class']}) |
| Selected | {len(d2)} |

Rule-rejected sentences total (both sources, rule stage): {cs['rule_rejected_total']}. All exclusions with reason and stage: `rejected_examples_v2.csv` ({len(rej)} rows).

## Exclusions by stage
{tbl(S['rejections']['by_source_stage'], ('source|stage', 'rows'))}

## Final distributions
- DynaSent v2: {S['dataset_1_dynasent_v2']['class_counts']}; words mean {S['dataset_1_dynasent_v2']['words_mean']}, median {S['dataset_1_dynasent_v2']['words_median']}
- Amazon v2: {S['dataset_2_amazon_v2']['class_counts']}; words mean {S['dataset_2_amazon_v2']['words_mean']}, median {S['dataset_2_amazon_v2']['words_median']}
- Shortfalls: DynaSent {ss['dynasent_shortfall'] or 'none'}; Amazon {ss['amazon_shortfall'] or 'none'}

## Splits (grouped by review, stratified by class)
DynaSent: {S['dataset_1_dynasent_v2']['split_by_class']}

Amazon: {S['dataset_2_amazon_v2']['split_by_class']}

Figures: `data/reports/v2/figures/01–11`.
""")
open(f"{R}/v2_annotation_report.md", "w", encoding="utf-8").write(f"""# V2 Annotation Report
**Amazon labels are model-assisted. No human has validated them. Model agreement is not correctness, and softmax scores are uncalibrated (no calibration test was run).**

## Models (verified label maps, pinned revisions)
| Key | Model | Revision | Type | Label conversion |
|---|---|---|---|---|
""" + "\n".join(f"| {k} | `{meta[k]['id']}` | `{meta[k]['revision']}` | {cfg['annotation']['models'][k]['type']} | {meta[k]['label_conversion']} |" for k in MK) + f"""

Inference: CPU, batch 32, max length 128, length-sorted batches, torch {meta['A']['torch']}, transformers {meta['A']['transformers']}. Model C hypotheses: {meta['C'].get('hypotheses')}.

Rejected candidate third model: `{cfg['annotation']['rejected_third_model']['id']}`. {cfg['annotation']['rejected_third_model']['reason']}.

**Independence caveat.** A and B are both RoBERTa models fine-tuned on sentiment data that includes social media. C is a DeBERTa NLI model. These are different architectures and objectives, but their errors are not statistically independent: all three call many mild complaints "neutral" (see §Neutral).

## Agreement on {aa['candidates']} Amazon candidates
- Status: {aa['agreement_status']}
- Pairwise raw agreement: {aa['pairwise_raw_agreement']}
- Pairwise Cohen's κ: {aa['pairwise_cohen_kappa']}
- Label distribution per model: {aa['label_distribution_per_model']}

## Acceptance rule (sentence-level only; star rating is NOT an input)
1. Mixed if mean p(pos) ≥ 0.20 and mean p(neg) ≥ 0.20 → excluded (`mixed`).
2. Not unanimous (2/3 or no majority) → `unresolved_disagreement`. Excluded, and kept in `unresolved_annotation_disagreements_v2.csv`. No adjudicator model was used (no API access, and no local instruction model was practical on CPU). Unresolved items were **not** forced into a class.
3. Unanimous neutral that contains an evaluative cue → `excluded_possible_implicit_polarity`.
4. Unanimous, but mean probability of the label < 0.60 → `excluded_weak_consensus`.
5. Otherwise `clear`. It becomes primary-eligible only if the context heuristic returns `self_contained`.

Outcomes: clarity {aa['clarity']}; adjudication {aa['adjudication_status']}.

## Star rating vs sentence label (diagnostic only)
Among unanimous sentences, {aa['unanimous_label_vs_rating_class_disagree_pct']} % differ from the rating-derived class. In the final Amazon set, {S['amazon_primary_rating_disagree']} sentences ({S['amazon_primary_rating_disagree_by_class']}) carry a label that differs from their parent rating class. In V1 these sentences would have been rejected. See `figures/06_rating_vs_sentence_label.png`.

## Neutral class scrutiny
{aa['neutral_cue_exclusions']} unanimous-neutral sentences were excluded for evaluative cues. Top cues: {aa['top_neutral_cues']}. The cue list is deliberately broad (high recall, low precision): it also removes some truly neutral sentences, which shrinks the neutral pool. See `v2_data_quality_report.md` for the eight flagged examples.

## DynaSent model diagnostics (do not change labels)
Three-model majority agrees with gold on {da['model_majority_vs_gold_agreement']*100:.1f} % of the assessment pool. Sentences where all three models confidently (mean ≥ 0.80) contradict gold: {sum(da['contested_by_gold'].values())} ({da['contested_by_gold']}). These are excluded from the primary set, keep their gold label in `ambiguous_contextual_examples_v2.csv`, and are listed in `unresolved_annotation_disagreements_v2.csv`. **Bias note:** this filter removes human-labelled items that models find hard, a mild selection toward model-congruent DynaSent items. It affects {sum(da['contested_by_gold'].values())} of {da['pool']} assessed items.
""")
open(f"{R}/v2_sampling_report.md", "w", encoding="utf-8").write(f"""# V2 Sampling Report
Seed {cfg['random_seed']}. Byte offsets: numpy `default_rng(seed + category_index)`. All record orderings (DynaSent shuffle, Amazon review inspection order, sentence choice within a review, Amazon sampling queues, split assignment) use a per-record key `sha256(seed|purpose|record_id)`, so the order of one record never depends on which other records pass the filters.

## Amazon source sampling
- 25 × 1 MB slices per category at seeded uniform-random byte offsets (manifest with offsets and SHA-256: `data/raw/amazon_v2/download_manifest_v2.json`). Slices are contiguous blocks, so reviews within a slice are correlated (often the same product or user). This is a cluster sample, not a simple random sample of reviews.
- Review inspection (in hash order) was stratified by rating (1–2★ / 3★ / 4–5★). The aim was to oversample rarer negative and mid reviews, not to assign labels. 800 reviews per stratum per category.
- One sentence per review: index `sha256(seed|pick|review_id) mod n_valid` among the sentences that pass the rules (not chosen by sentiment).

## Selection
- **Amazon:** primary-eligible pool by **sentence-level** label. Round-robin across the 8 categories with seeded per-category queues. A category that runs out is skipped, not padded. Near-duplicates (token-set ≥ 90) against everything already selected in either dataset are skipped.
- **DynaSent:** seeded shuffle of rule-eligible sentences. The first {cfg['dynasent']['assessment_pool_per_class']} per class are assessed, then taken in shuffle order if primary-eligible, with one per review and no near-duplicates.
- Skips: {ss['sampling_skips']}

## Result
- DynaSent selected {ss['dynasent_selected']}; shortfall {ss['dynasent_shortfall'] or 'none'}
- Amazon selected {ss['amazon_selected']}; shortfall {ss['amazon_shortfall'] or 'none'}

### Amazon eligible pool by class × category (before sampling)
{tbl(aa['eligible_by_class_category'], ('class|category', 'eligible'))}

### Amazon final class × category
{cat_tbl}

## Splits
70/15/15 per class over review groups (one sentence per review, so group = sentence). Assignment is in `dataset_splits_v2.csv`, column `experiment_split`. `source_split` keeps the original DynaSent file of origin and is not the experiment split. **Splits are frozen as of this version, before any transformation.**
""")
open(f"{R}/v2_comparison_with_v1.md", "w", encoding="utf-8").write(f"""# V2 vs V1 Comparison
V1 files remain unchanged in `data/processed/` (verified against `data/configs/v2/v1_snapshot_sha256.json`).

| Metric (same heuristics applied to both) | DynaSent V1 | DynaSent V2 | Amazon V1 | Amazon V2 |
|---|---|---|---|---|
""" + "\n".join(f"| {m} | {vv['dynasent_v1'][m]} | {vv['dynasent_v2'][m]} | {vv['amazon_v1'][m]} | {vv['amazon_v2'][m]} |" for m in vv['dynasent_v1']) + f"""

The context heuristic and cue lexicon were written for V2 and are used as V2 exclusion criteria, so V2 scores ≈ 0 on them by construction. The V1 columns are the informative part: they measure how much of V1 the new criteria would have flagged.

| Aspect | V1 | V2 |
|---|---|---|
| Amazon label source | 2 models AND rating-derived class | 3 models unanimous, sentence-level only; rating is metadata |
| Amazon rows whose label ≠ parent rating class | 0 (impossible by design) | {S['amazon_primary_rating_disagree']} |
| Amazon source sample | 5 fixed offsets × 4 MB per category | 25 seeded random offsets × 1 MB per category |
| Neutral scrutiny | none | evaluative-cue screen + mean-prob ≥ 0.60 |
| Contrastive conjunctions | always rejected | allowed; mixed handled by human labels / model evidence |
| Mild profanity, understandable abbreviations, short complete sentences | rejected | allowed |
| Context sufficiency | not assessed | heuristic; context-dependent → excluded from primary, preserved |
| DynaSent mixed | discarded | preserved as exploratory collection ({cs['ds_mixed_exploratory']}) |
| DynaSent gold contested by models | not checked | excluded from primary, gold kept ({sum(da['contested_by_gold'].values())}) |
| Human audit | AI read-through only | 600-row sample + blank template; **not yet performed** |
| Overlap with V1 | n/a | DynaSent sentence ids shared: {vv['overlap_dynasent_v1_v2_sentence_ids']}; Amazon reviews shared: {vv['overlap_amazon_v1_v2_review_ids']} |
""")

# ---------- manifest ----------
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
files = {}
for root in (P, R, "data/configs/v2", "scripts/v2"):
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f).replace(os.sep, "/")
            if f in ("v2_manifest.json", "v2_test_results.json") or "__pycache__" in p: continue
            files[p] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
json.dump({"version": "2.0", "seed": cfg["random_seed"], "files": files,
           "raw_amazon_v2_manifest": "data/raw/amazon_v2/download_manifest_v2.json",
           "v1_snapshot": cfg["paths"]["v1_snapshot"], "frozen_splits": f"{P}/dataset_splits_v2.csv"},
          open(f"{P}/v2_manifest.json", "w"), indent=1)
print("reports + manifest written")
