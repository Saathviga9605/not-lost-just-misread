"""Parse Amazon byte-range slices, map ratings to weak review-level classes, split reviews into
sentences, apply rule QC, and pick ONE candidate sentence per review for model annotation.
The review star rating is only used to choose which reviews to inspect; it is never copied to sentences."""
import json, os, random, re, collections, sys, hashlib
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from qc_rules import check, norm

cfg = json.load(open("data/configs/pipeline_config.json"))
A = cfg["amazon"]; seed = cfg["random_seed"]
inter = "data/intermediate/amazon"; os.makedirs(inter, exist_ok=True)
man = json.load(open(os.path.join(cfg["paths"]["amazon_raw_dir"], "download_manifest.json")))
SPLIT = re.compile(r"(?<=[.!?])[\"')]?\s+(?=[\"'(]?[A-Z0-9])")
stats = collections.Counter()

reviews = []
for sl in man["slices"]:
    lines = open(sl["file"], "rb").read().split(b"\n")
    if sl["byte_start"] > 0: lines = lines[1:]          # first line may be partial
    lines = lines[:-1]                                   # last line may be partial
    for ln in lines:
        try:
            r = json.loads(ln.decode("utf-8"))
        except Exception:
            stats["malformed_json_lines"] += 1; continue
        r.pop("images", None)
        r["category"] = sl["category"]; r["slice"] = sl["slice"]
        reviews.append(r)
stats["reviews_downloaded_parsed"] = len(reviews)
# stable review id: user_id + asin + timestamp (dataset has no explicit review id)
for r in reviews:
    r["review_id"] = "amz_" + hashlib.sha1(f"{r['user_id']}|{r['asin']}|{r['timestamp']}".encode()).hexdigest()[:16]
df = pd.DataFrame(reviews).drop_duplicates("review_id")
stats["unique_reviews"] = len(df)
df["weak_label"] = df["rating"].map(lambda x: A["rating_to_weak_label"].get(str(int(x))) if x == x else None)
stats.update({f"reviews_rating_{k}": int(v) for k, v in df["rating"].value_counts().items()})

rng = random.Random(seed)
cands, rejected, seen = [], [], set()
inspected = collections.Counter(); n_sent = 0
for cat in A["categories"]:
    for lab in ["positive", "negative", "neutral"]:
        sub = df[(df.category == cat) & (df.weak_label == lab)].sort_values("review_id")
        idx = list(sub.index); rng.shuffle(idx)
        got = 0
        for i in idx:
            if got >= A["candidate_sentences_per_class_per_category"]: break
            r = df.loc[i]; inspected[(cat, lab)] += 1
            text = (r["text"] or "").strip()
            sents = [s.strip() for s in SPLIT.split(text) if s.strip()]
            n_sent += len(sents)
            ok = []
            for j, s in enumerate(sents):
                sid = f"ds2_{r['review_id']}_s{j}"
                reason, stage = check(s)
                if not reason and norm(s) in seen: reason, stage = "exact_duplicate", "dedup"
                if reason:
                    rejected.append(dict(sentence_id=sid, source="AmazonReviews2023", source_record_id=r["review_id"],
                                         original_text=s, sentiment_label="", rejection_reason=reason, filtering_stage=stage))
                else:
                    ok.append((j, s))
            if not ok: continue
            j, s = rng.choice(ok)            # one sentence per review, chosen at random (not by sentiment)
            seen.add(norm(s)); got += 1
            cands.append(dict(sentence_id=f"ds2_{r['review_id']}_s{j}", review_id=r["review_id"], sentence_index=j,
                              n_sentences_in_review=len(sents), sentence=s, weak_label=lab, rating=r["rating"],
                              category=cat, asin=r["asin"], parent_asin=r["parent_asin"], user_id=r["user_id"],
                              timestamp=r["timestamp"], helpful_vote=r["helpful_vote"],
                              verified_purchase=r["verified_purchase"], review_title=r["title"], slice=r["slice"]))
stats["reviews_inspected"] = sum(inspected.values()); stats["sentences_extracted"] = n_sent
stats["sentences_rejected_rules"] = len(rejected); stats["candidates"] = len(cands)
stats["inspected_by_cat_class"] = {f"{c}|{l}": v for (c, l), v in inspected.items()}
pd.DataFrame(cands).to_csv(f"{inter}/amazon_candidates.csv", index=False, encoding="utf-8")
pd.DataFrame(rejected).to_csv(f"{inter}/amazon_rule_rejected.csv", index=False, encoding="utf-8")
rc = collections.Counter(x["rejection_reason"].split(":")[0] for x in rejected)
stats["rule_rejection_reasons"] = dict(rc.most_common())
json.dump(dict(stats), open(f"{inter}/amazon_candidate_stats.json", "w"), indent=1)
print(json.dumps(dict(stats), indent=1))
