"""Sentence-level sentiment annotation of Amazon candidates with two independent models.
Checkpoints every chunk to data/intermediate/amazon/annot_<model>.csv (resumable)."""
import json, os, sys, time
import pandas as pd, torch
import transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification

cfg = json.load(open("data/configs/pipeline_config.json")); AN = cfg["annotation"]
inter = "data/intermediate/amazon"
cand = pd.read_csv(f"{inter}/amazon_candidates.csv")
torch.manual_seed(cfg["random_seed"]); torch.set_num_threads(os.cpu_count())
for key in ["model_a", "model_b"]:
    mid = AN[key]["id"]; out = f"{inter}/annot_{key}.csv"
    done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=["sentence_id"])
    todo = cand[~cand.sentence_id.isin(set(done.sentence_id))]
    if todo.empty: print(key, "complete"); continue
    tok = AutoTokenizer.from_pretrained(mid); model = AutoModelForSequenceClassification.from_pretrained(mid).eval()
    from huggingface_hub import model_info
    try: rev = model_info(mid).sha
    except Exception: rev = "unknown"
    id2 = {i: l.lower() for i, l in model.config.id2label.items()}
    t0 = time.time(); rows = []
    for b in range(0, len(todo), AN["batch_size"]):
        chunk = todo.iloc[b:b + AN["batch_size"]]
        enc = tok(list(chunk.sentence), padding=True, truncation=True, max_length=AN["max_length"], return_tensors="pt")
        with torch.no_grad(): p = torch.softmax(model(**enc).logits, -1).numpy()
        for sid, pr in zip(chunk.sentence_id, p):
            d = {id2[i]: float(v) for i, v in enumerate(pr)}
            lab = max(d, key=d.get)
            rows.append({"sentence_id": sid, f"{key}_label": lab, f"{key}_conf": d[lab],
                         f"{key}_p_negative": d["negative"], f"{key}_p_neutral": d["neutral"], f"{key}_p_positive": d["positive"],
                         f"{key}_id": mid, f"{key}_revision": rev, f"{key}_transformers": transformers.__version__})
        if len(rows) >= 640 or b + AN["batch_size"] >= len(todo):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(out, index=False, encoding="utf-8"); rows = []
            print(key, len(done), f"{time.time()-t0:.0f}s", flush=True)
