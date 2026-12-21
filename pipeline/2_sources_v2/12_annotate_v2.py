"""Annotate every V2 candidate with three sentiment models (pinned revisions). Resumable checkpoints per model.
Output columns per model: label, conf (max prob), p_negative, p_neutral, p_positive. Scores are uncalibrated."""
import json, os, time
import pandas as pd, torch, transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification

cfg = json.load(open("data/configs/v2/pipeline_config_v2.json")); AN = cfg["annotation"]; I = cfg["paths"]["intermediate_dir"]
torch.manual_seed(cfg["random_seed"]); torch.set_num_threads(os.cpu_count())
inp = pd.read_csv(f"{I}/annotation_input_v2.csv")
inp = inp.assign(_len=inp.sentence.str.len()).sort_values(["_len", "sentence_id"])     # length-sorted batches
LABELS = ["negative", "neutral", "positive"]
meta = {}
for key, m in AN["models"].items():
    out = f"{I}/annot_v2_model_{key}.csv"
    done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=["sentence_id"])
    src = inp
    if key == "C" and os.path.exists(f"{I}/model_C_subset_v2.csv"):   # efficiency: C only where it can change the outcome
        src = inp[inp.sentence_id.isin(set(pd.read_csv(f"{I}/model_C_subset_v2.csv").sentence_id))]
    todo = src[~src.sentence_id.isin(set(done.sentence_id))]
    tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(m["id"], revision=m["revision"]).eval()
    id2 = {i: l.lower() for i, l in model.config.id2label.items()}
    meta[key] = {"id": m["id"], "revision": m["revision"], "id2label": id2, "transformers": transformers.__version__,
                 "torch": torch.__version__, "max_length": AN["max_length"], "batch_size": AN["batch_size"]}
    if m["type"].startswith("NLI"):
        ent = next(i for i, l in id2.items() if l == "entailment")
        hyps = [m["hypothesis_template"].format(l) for l in LABELS]
        meta[key]["label_conversion"] = m["label_conversion"]; meta[key]["hypotheses"] = hyps
    else:
        assert set(id2.values()) == set(LABELS), id2
        meta[key]["label_conversion"] = "identity (model labels negative/neutral/positive)"
    t0 = time.time(); rows = []
    for b in range(0, len(todo), AN["batch_size"]):
        ch = todo.iloc[b:b + AN["batch_size"]]; sents = list(ch.sentence)
        with torch.no_grad():
            if m["type"].startswith("NLI"):
                prem = [s for s in sents for _ in LABELS]; hyp = hyps * len(sents)
                enc = tok(prem, hyp, padding=True, truncation="only_first", max_length=AN["max_length"], return_tensors="pt")
                logit = model(**enc).logits[:, ent].reshape(len(sents), len(LABELS))
                P = torch.softmax(logit, -1).numpy(); names = LABELS
            else:
                enc = tok(sents, padding=True, truncation=True, max_length=AN["max_length"], return_tensors="pt")
                P = torch.softmax(model(**enc).logits, -1).numpy(); names = [id2[i] for i in range(P.shape[1])]
        for sid, pr in zip(ch.sentence_id, P):
            d = dict(zip(names, map(float, pr))); lab = max(d, key=d.get)
            rows.append({"sentence_id": sid, f"{key}_label": lab, f"{key}_conf": d[lab],
                         **{f"{key}_p_{l}": d[l] for l in LABELS}})
        if len(rows) >= 1024 or b + AN["batch_size"] >= len(todo):
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(out, index=False, encoding="utf-8"); rows = []
            print(key, len(done), f"{time.time()-t0:.0f}s", flush=True)
    print(key, "complete", len(done), flush=True)
json.dump(meta, open(f"{I}/annotation_model_meta_v2.json", "w"), indent=1)
