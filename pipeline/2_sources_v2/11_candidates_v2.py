"""Build V2 candidate pools for both datasets and the unified model-annotation input.
Star ratings are used only to stratify which Amazon reviews are inspected."""
import json, os, sys, random, re, hashlib, collections
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from qc_rules_v2 import check, norm, hkey

cfg = json.load(open("data/configs/v2/pipeline_config_v2.json")); seed = cfg["random_seed"]
I = cfg["paths"]["intermediate_dir"]; os.makedirs(I, exist_ok=True)
D, A = cfg["dynasent"], cfg["amazon"]
stats = collections.Counter(); rejected = []

# ---------------- DynaSent ----------------
raw = cfg["paths"]["dynasent_raw_dir"]
def load(sp):
    return [json.loads(l) for l in open(f"{raw}/dynasent-v1.1-round01-yelp-{sp}.jsonl", encoding="utf-8")]
train = load("train"); held = {r["review_id"] for sp in ("dev", "test") for r in load(sp)}
by_review = collections.defaultdict(list)
for r in train: by_review[r["review_id"]].append(r)
for v in by_review.values(): v.sort(key=lambda r: r["indices_into_review_text"][0])
def neighbours(r):
    v = by_review[r["review_id"]]; i = next(k for k, x in enumerate(v) if x["text_id"] == r["text_id"])
    prev = v[i - 1]["sentence"] if i > 0 and v[i - 1]["indices_into_review_text"][1] <= r["indices_into_review_text"][0] + 2 else ""
    nxt = v[i + 1]["sentence"] if i + 1 < len(v) else ""
    return prev, nxt
stats["ds_records"] = len(train)
elig, mixed, seen = [], [], set()
for r in train:
    g, s = r.get("gold_label"), r.get("sentence")
    rec = dict(sentence_id=f"ds1_{r['text_id']}", source="DynaSent-R1", source_record_id=r["text_id"], original_text=s, source_label=str(g))
    def rej(reason, stage): rejected.append({**rec, "rejection_reason": reason, "filtering_stage": stage}); stats[f"ds_reject_{stage}"] += 1
    if g is None: rej("missing_gold_label", "label"); continue
    agree = len(r["label_distribution"].get(g, []))
    if agree < D["min_annotator_agreement"]: rej(f"low_annotator_agreement:{agree}/5", "label"); continue
    if r["review_id"] in held: rej("review_in_round1_dev_or_test", "leakage"); continue
    reason, stage = check(s)
    if reason: rej(reason, stage); continue
    n = norm(s)
    if n in seen: rej("exact_duplicate", "dedup"); continue
    seen.add(n)
    prev, nxt = neighbours(r)
    row = dict(sentence_id=rec["sentence_id"], dataset="dynasent", sentence=s, gold_label=g, agreement=agree,
               label_distribution=json.dumps({k: len(v) for k, v in r["label_distribution"].items()}),
               text_id=r["text_id"], review_id=r["review_id"], review_rating=r["review_rating"],
               context_prev=prev, context_next=nxt)
    (mixed if g == "mixed" else elig).append(row)
elig.sort(key=lambda r: hkey(seed, 'ds', r['text_id']))
ds = pd.DataFrame(elig); ds["shuffle_rank"] = range(len(ds))
stats.update({f"ds_rule_eligible_{k}": int(v) for k, v in ds.gold_label.value_counts().items()})
pool = ds.groupby("gold_label", group_keys=False).head(D["assessment_pool_per_class"])
pool.to_csv(f"{I}/dynasent_assessment_pool.csv", index=False, encoding="utf-8")
ds.to_csv(f"{I}/dynasent_rule_eligible_all.csv", index=False, encoding="utf-8")
pd.DataFrame(mixed).to_csv(f"{I}/dynasent_mixed_exploratory.csv", index=False, encoding="utf-8")
stats["ds_mixed_exploratory"] = len(mixed); stats["ds_assessment_pool"] = len(pool)

# ---------------- Amazon ----------------
man = json.load(open(os.path.join(cfg["paths"]["amazon_raw_dir_v2"], "download_manifest_v2.json")))
reviews = []
for sl in man["slices"]:
    lines = open(sl["file"], "rb").read().split(b"\n")[1:-1]      # drop partial first/last line
    for ln in lines:
        try: r = json.loads(ln.decode("utf-8"))
        except Exception: stats["amz_malformed_json_lines"] += 1; continue
        r.pop("images", None); r["category"] = sl["category"]; r["slice"] = sl["slice"]; reviews.append(r)
stats["amz_reviews_parsed"] = len(reviews)
for r in reviews:
    r["review_id"] = "amz_" + hashlib.sha1(f"{r['user_id']}|{r['asin']}|{r['timestamp']}".encode()).hexdigest()[:16]
df = pd.DataFrame(reviews).drop_duplicates("review_id").reset_index(drop=True)
stats["amz_unique_reviews"] = len(df)
stats.update({f"amz_rating_{int(k)}": int(v) for k, v in df.rating.value_counts().sort_index().items()})
strata = {k: v for k, v in A["rating_strata"].items()}
df["rating_stratum"] = df.rating.map(lambda x: next(k for k, v in strata.items() if int(x) in v))
SPLIT = re.compile(r"(?<=[.!?])[\"')]?\s+(?=[\"'(]?[A-Za-z0-9])")
cands, seen = [], set(); inspected = collections.Counter(); n_sent = 0
for cat in A["categories"]:
    for st in strata:
        sub = sorted(df.index[(df.category == cat) & (df.rating_stratum == st)], key=lambda i: hkey(seed, 'amz', df.at[i, 'review_id'])); got = 0
        for i in sub:
            if got >= A["reviews_per_stratum_per_category"]: break
            r = df.loc[i]; inspected[f"{cat}|{st}"] += 1
            sents = [x.strip() for x in SPLIT.split((r.text or "").strip()) if x.strip()]; n_sent += len(sents)
            ok = []
            for j, s in enumerate(sents):
                sid = f"ds2_{r.review_id}_s{j}"
                reason, stage = check(s)
                if not reason and norm(s) in seen: reason, stage = "exact_duplicate", "dedup"
                if reason:
                    rejected.append(dict(sentence_id=sid, source="AmazonReviews2023", source_record_id=r.review_id, original_text=s,
                                         source_label="", rejection_reason=reason, filtering_stage=stage))
                else: ok.append((j, s))
            if not ok: stats["amz_reviews_without_valid_sentence"] += 1; continue
            j, s = ok[int(hkey(seed, 'pick', r.review_id), 16) % len(ok)]; seen.add(norm(s)); got += 1
            prev = sents[j - 1] if j > 0 else ""; nxt = sents[j + 1] if j + 1 < len(sents) else ""
            cands.append(dict(sentence_id=f"ds2_{r.review_id}_s{j}", dataset="amazon", sentence=s, review_id=r.review_id,
                              sentence_index=j, n_sentences_in_review=len(sents), rating=r.rating, rating_stratum=st,
                              category=cat, asin=r.asin, parent_asin=r.parent_asin, timestamp=r.timestamp,
                              helpful_vote=r.helpful_vote, verified_purchase=r.verified_purchase, review_title=r.title,
                              review_text=r.text, context_prev=prev, context_next=nxt, slice=r.slice))
        if got < A["reviews_per_stratum_per_category"]: print("stratum short", cat, st, got)
am = pd.DataFrame(cands); am.to_csv(f"{I}/amazon_candidates_v2.csv", index=False, encoding="utf-8")
stats["amz_reviews_inspected"] = sum(inspected.values()); stats["amz_sentences_extracted"] = n_sent; stats["amz_candidates"] = len(am)
pd.DataFrame(rejected).to_csv(f"{I}/rule_rejected_v2.csv", index=False, encoding="utf-8")
stats["rule_rejected_total"] = len(rejected)
pd.concat([pool[["sentence_id", "sentence"]], am[["sentence_id", "sentence"]]]).to_csv(f"{I}/annotation_input_v2.csv", index=False, encoding="utf-8")
out = dict(stats); out["amz_inspected_by_cat_stratum"] = dict(inspected)
json.dump(out, open(f"{I}/candidate_stats_v2.json", "w"), indent=1); print(json.dumps(out, indent=1))
