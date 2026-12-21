"""Dataset 1: DynaSent Round 1 (Yelp). Labels are the original human gold_label; never replaced."""
import json, os, random, collections, sys
import pandas as pd
from rapidfuzz import fuzz, process
sys.path.insert(0, os.path.dirname(__file__))
from qc_rules import check, check_audit_v2, norm

cfg = json.load(open("data/configs/pipeline_config.json"))
D, T = cfg["dynasent"], cfg["targets"]["class_counts"]
raw = cfg["paths"]["dynasent_raw_dir"]
inter = "data/intermediate/dynasent"; os.makedirs(inter, exist_ok=True)
rng = random.Random(cfg["random_seed"])

def load(sp):
    with open(os.path.join(raw, cfg["paths"]["dynasent_round1_files"][sp]), encoding="utf-8") as f:
        return [json.loads(l) for l in f]

train = load("train")
heldout_reviews = {r["review_id"] for sp in ("dev", "test") for r in load(sp)}
stats = collections.Counter(); stats["records_loaded_train"] = len(train)
rejected, eligible = [], []
seen_norm = set()
for r in train:
    rid, s, g = r["text_id"], r.get("sentence"), r.get("gold_label")
    base = dict(sentence_id=f"ds1_{rid}", source="DynaSent-R1", source_record_id=rid, original_text=s, sentiment_label=g)
    def rej(reason, stage):
        stats[f"reject:{reason.split(':')[0]}"] += 1
        rejected.append({**base, "rejection_reason": reason, "filtering_stage": stage})
    if g is None: rej("missing_gold_label", "label"); continue
    if g not in D["allowed_labels"]: rej(f"label_{g}", "label"); continue
    agree = len(r["label_distribution"].get(g, []))
    if agree < D["min_annotator_agreement"]: rej(f"low_annotator_agreement:{agree}/5", "label"); continue
    if r["review_id"] in heldout_reviews: rej("review_also_in_round1_dev_or_test", "leakage"); continue
    reason, stage = check(s)
    if not reason: reason, stage = check_audit_v2(s)
    if reason: rej(reason, stage); continue
    n = norm(s)
    if n in seen_norm: rej("exact_duplicate", "dedup"); continue
    seen_norm.add(n)
    eligible.append({**r, "_agree": agree, "_norm": n})
stats["eligible_after_rules"] = len(eligible)
print("eligible by class", collections.Counter(e["gold_label"] for e in eligible))

# deterministic sampling: shuffle, then fill quotas, one sentence per review, near-dup check
rng.shuffle(eligible)
chosen, by_class, used_reviews = [], collections.defaultdict(list), set()
for e in eligible:
    g = e["gold_label"]
    if len(by_class[g]) >= T[g]: continue
    base = dict(sentence_id=f"ds1_{e['text_id']}", source="DynaSent-R1", source_record_id=e["text_id"],
                original_text=e["sentence"], sentiment_label=g)
    if e["review_id"] in used_reviews:
        stats["skip:same_review_already_sampled"] += 1; continue
    pool = [c["_norm"] for c in chosen]
    if pool:
        m = process.extractOne(e["_norm"], pool, scorer=fuzz.token_set_ratio, score_cutoff=cfg["filters"]["near_duplicate_threshold_token_set_ratio"])
        if m:
            stats["reject:near_duplicate"] += 1
            rejected.append({**base, "rejection_reason": f"near_duplicate_of:{chosen[m[2]]['text_id']}", "filtering_stage": "dedup"}); continue
    chosen.append(e); by_class[g].append(e); used_reviews.add(e["review_id"])
    if all(len(by_class[k]) >= T[k] for k in T): break
for k in T:
    if len(by_class[k]) < T[k]: print("SHORTFALL", k, len(by_class[k]), T[k])

rows = [{
    "dataset_id": "dataset_1_dynasent", "sentence_id": f"ds1_{e['text_id']}", "original_sentence": e["sentence"],
    "sentiment_label": e["gold_label"], "source_dataset": "DynaSent", "source_record_id": e["text_id"],
    "source_split": "round01-yelp-train", "source_category": "Yelp business review", "original_review_id": e["review_id"],
    "original_rating": e["review_rating"], "annotation_method": "Human gold",
    "annotation_model": "", "annotation_confidence": f"{e['_agree']}/5 crowdworkers chose gold_label",
    "quality_status": "Accepted", "quality_notes": "passed rule-based QC (qc_rules.py); one sentence per review"} for e in chosen]
pd.DataFrame(rows).to_csv(f"{inter}/dynasent_selected.csv", index=False, encoding="utf-8")
pd.DataFrame(rejected).to_csv(f"{inter}/dynasent_rejected.csv", index=False, encoding="utf-8")
stats["selected"] = len(rows)
stats["eligible_by_class"] = dict(collections.Counter(e["gold_label"] for e in eligible))
stats["gold_label_distribution_train"] = dict(collections.Counter(str(r["gold_label"]) for r in train))
json.dump(dict(stats), open(f"{inter}/dynasent_stats.json", "w"), indent=1)
print(json.dumps(dict(stats), indent=1))
