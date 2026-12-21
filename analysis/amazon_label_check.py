"""Human check of the Amazon sentence labels (200 originals, 67/67/66, two annotators blind to the dataset label):
agreement, and the slang cost on all 200 vs the human-confirmed items.

    python analysis/amazon_label_check.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

R = Path(__file__).resolve().parents[1]; L = ["positive", "negative", "neutral"]
k = pd.read_csv(R / "data/annotations/amazon_label_check.csv")
for c in ("label_A", "label_B"): k[c] = k[c].str.strip().str.lower(); assert k[c].isin(L).all()
print(f"kappa A-B: {cohen_kappa_score(k.label_A, k.label_B):.3f}  raw agreement {(k.label_A == k.label_B).mean():.3f}")
for n in "AB":
    print(f"kappa {n}-dataset label: {cohen_kappa_score(k['label_' + n], k.dataset_label):.3f}  agreement {(k['label_' + n] == k.dataset_label).mean():.3f}")
agree = k[k.label_A == k.label_B]
print(f"\nA and B agree on {len(agree)}/{len(k)}; of those, the dataset label matches {(agree.label_A == agree.dataset_label).mean():.3f}")
print("confusion (rows = dataset label, cols = human-agreed label):")
print(pd.DataFrame(confusion_matrix(agree.dataset_label, agree.label_A, labels=L), index=L, columns=L))
conf = agree[agree.label_A == agree.dataset_label].sample_id
print(f"human-confirmed items: {len(conf)}\n")
rows = []
for m in ["qwen3-8b-base", "olmo2-7b", "deepseek-7b-base", "qwen3-8b-instruct", "olmo2-7b-instruct", "deepseek-7b-chat"]:
    p = pd.read_csv(R / f"results/robustness/predictions_{m}__fewshot6.csv"); p = p[p.set == "pairs"]
    w = p.pivot_table(index="sample_id", columns="version", values="ok", aggfunc="first").astype(float); r = {"model": m}
    for nm, ids in (("all 200", k.sample_id), ("confirmed", conf)):
        x = w.loc[w.index.intersection(ids)]; d = x.original - x.genz
        bs = [100 * d.sample(frac=1, replace=True, random_state=i).mean() for i in range(2000)]
        r[f"{nm}: cost"] = round(100 * d.mean(), 1); r[f"{nm}: 95% CI"] = f"[{np.percentile(bs, 2.5):.1f}, {np.percentile(bs, 97.5):.1f}]"
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
