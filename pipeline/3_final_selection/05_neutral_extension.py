"""Small neutral extension for Amazon: new sentences from the ALREADY-downloaded V2 slices (no new download),
strict prefilter for complete factual sentences, same three pinned models (A,B on all; C only where A==B==neutral).
Star ratings not used. Writes only to data/intermediate/final/."""
import json, os, re, sys, time, hashlib
import pandas as pd, torch
from rapidfuzz import process, fuzz
from transformers import AutoTokenizer, AutoModelForSequenceClassification
sys.path.insert(0, "scripts/v2")
from qc_rules_v2 import check, context_sufficiency, eval_cue, norm, hkey

cfg = json.load(open("data/configs/v2/pipeline_config_v2.json")); AN = cfg["annotation"]; SEED = cfg["random_seed"]
OUT = "data/intermediate/final"; os.makedirs(OUT, exist_ok=True)
PER_CAT = 300
SUBJ = re.compile(r"^(Purchased|Bought|Used|Ordered|Received|Arrived|Tried|Got|Gave|Installed|Had|Have|Has|Works|Worked|Looks|Does|Did|Only|Just|Makes|Keeps|Took|Playing|Using|Love|Loved|Needs|Came|Comes|Fits|Runs|Holds|Stays|Seems|Lasted)\b")
ABBR = re.compile(r"\b(yrs?|pic|pics|hr|hrs|mins?|thru|gonna|wanna|kinda|sorta)\b", re.I)
SPLIT = re.compile(r"(?<=[.!?])[\"')]?\s+(?=[\"'(]?[A-Za-z0-9])")

used_text = pd.concat([pd.read_csv("data/processed/final/dataset_1_dynasent_final.csv").original_sentence,
                       pd.read_csv("data/intermediate/v2/amazon_candidates_v2.csv").sentence])
used_rev = set(pd.read_csv("data/processed/final/dataset_2_amazon_final_2500_candidate.csv").original_review_id.astype(str))
chosen = [norm(s) for s in used_text]

cand_path = f"{OUT}/neutral_ext_candidates.csv"
if not os.path.exists(cand_path):
    man = json.load(open("data/raw/amazon_v2/download_manifest_v2.json")); recs = []
    for sl in man["slices"]:
        for ln in open(sl["file"], "rb").read().split(b"\n")[1:-1]:
            try: r = json.loads(ln.decode("utf-8"))
            except Exception: continue
            rid = "amz_" + hashlib.sha1(f"{r['user_id']}|{r['asin']}|{r['timestamp']}".encode()).hexdigest()[:16]
            if rid in used_rev: continue
            sents = [x.strip() for x in SPLIT.split((r.get("text") or "").strip()) if x.strip()]
            ok = [(j, s) for j, s in enumerate(sents)
                  if 8 <= len(s.split()) <= 30 and s[0].isupper() and not SUBJ.match(s) and not ABBR.search(s)
                  and " i " not in f" {s} " and check(s)[0] is None and context_sufficiency(s)[0] == "self_contained" and not eval_cue(s)]
            if not ok: continue
            j, s = ok[int(hkey(SEED, "ext_pick", rid), 16) % len(ok)]
            recs.append({"sentence_id": f"ds2_{rid}_s{j}", "sentence": s, "review_id": rid, "category": sl["category"],
                         "rating": r["rating"], "asin": r["asin"], "parent_asin": r["parent_asin"], "k": hkey(SEED, "ext", rid)})
    df = pd.DataFrame(recs).drop_duplicates("review_id").sort_values("k")
    keep, per = [], {}
    for r in df.itertuples():
        if per.get(r.category, 0) >= PER_CAT: continue
        n = norm(r.sentence)
        if process.extractOne(n, chosen, scorer=fuzz.token_set_ratio, score_cutoff=90): continue
        keep.append(r._asdict()); chosen.append(n); per[r.category] = per.get(r.category, 0) + 1
    pd.DataFrame(keep).drop(columns=["Index"]).to_csv(cand_path, index=False, encoding="utf-8")
    print("candidates", per, flush=True)
cand = pd.read_csv(cand_path)

LABELS = ["negative", "neutral", "positive"]
def run(key, df):
    m = AN["models"][key]; out = f"{OUT}/neutral_ext_model_{key}.csv"
    if os.path.exists(out): return pd.read_csv(out)
    tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(m["id"], revision=m["revision"]).eval()
    id2 = {i: l.lower() for i, l in model.config.id2label.items()}
    df = df.assign(_l=df.sentence.str.len()).sort_values(["_l", "sentence_id"]); rows = []; t0 = time.time()
    for b in range(0, len(df), AN["batch_size"]):
        ch = df.iloc[b:b + AN["batch_size"]]; s = list(ch.sentence)
        with torch.no_grad():
            if m["type"].startswith("NLI"):
                ent = next(i for i, l in id2.items() if l == "entailment"); hyps = [m["hypothesis_template"].format(l) for l in LABELS]
                enc = tok([x for x in s for _ in LABELS], hyps * len(s), padding=True, truncation="only_first", max_length=AN["max_length"], return_tensors="pt")
                P = torch.softmax(model(**enc).logits[:, ent].reshape(len(s), 3), -1).numpy(); names = LABELS
            else:
                enc = tok(s, padding=True, truncation=True, max_length=AN["max_length"], return_tensors="pt")
                P = torch.softmax(model(**enc).logits, -1).numpy(); names = [id2[i] for i in range(P.shape[1])]
        for sid, pr in zip(ch.sentence_id, P):
            d = dict(zip(names, map(float, pr))); lab = max(d, key=d.get)
            rows.append({"sentence_id": sid, f"{key}_label": lab, f"{key}_conf": d[lab], **{f"{key}_p_{l}": d[l] for l in LABELS}})
    print(key, len(rows), f"{time.time()-t0:.0f}s", flush=True)
    r = pd.DataFrame(rows); r.to_csv(out, index=False, encoding="utf-8"); return r

torch.manual_seed(SEED); torch.set_num_threads(os.cpu_count())
A = run("A", cand); B = run("B", cand)
ab = cand.merge(A, on="sentence_id").merge(B, on="sentence_id")
C = run("C", ab[(ab.A_label == "neutral") & (ab.B_label == "neutral")][["sentence_id", "sentence"]])
res = ab.merge(C, on="sentence_id", how="left")
L3 = ["negative", "neutral", "positive"]
for l in L3: res[f"mean_p_{l}"] = res[[f"{k}_p_{l}" for k in "ABC"]].mean(axis=1)
res["unanimous_neutral"] = (res.A_label == "neutral") & (res.B_label == "neutral") & (res.C_label == "neutral") & (res.mean_p_neutral >= 0.6) \
                           & ~((res.mean_p_positive >= 0.2) & (res.mean_p_negative >= 0.2))
res.to_csv(f"{OUT}/neutral_ext_annotated.csv", index=False, encoding="utf-8")
print("A==B==neutral:", int(((ab.A_label == "neutral") & (ab.B_label == "neutral")).sum()), "| 3/3 neutral, mean>=0.6:", int(res.unanimous_neutral.sum()),
      res[res.unanimous_neutral].category.value_counts().to_dict())
