"""Inter-annotator agreement over the 3,650 annotated pairs (batch 1: 2,000; batch 2: 1,650 unique items, 40 repeats
excluded), and the inclusion rule. Reproduces the agreement figures in the paper's data section.

    python analysis/annotation_agreement.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score

D = Path(__file__).resolve().parents[1] / "data" / "annotations"


def gwet_ac1(a, b, cats):
    a, b = np.asarray(a), np.asarray(b); q = len(cats)
    pa = (a == b).mean(); pi = np.array([((a == c).mean() + (b == c).mean()) / 2 for c in cats])
    pe = (pi * (1 - pi)).sum() / (q - 1)
    return (pa - pe) / (1 - pe)


def load(batch):
    A = pd.read_csv(D / f"batch{batch}_annotator_A.csv"); B = pd.read_csv(D / f"batch{batch}_annotator_B.csv")
    if "repeat_of" in A: A, B = A[A.repeat_of.isna()], B[B.repeat_of.isna()]
    m = A.merge(B, on="sample_id", suffixes=("_A", "_B")); assert len(m) == len(A) == len(B)
    return m


m = pd.concat([load(1), load(2)], ignore_index=True)
print(f"annotated pairs: {len(m)}")
for name, col in (("authenticity", "authenticity_score"), ("meaning", "meaning_preservation_score")):
    a, b = m[col + "_A"].astype(int), m[col + "_B"].astype(int)
    print(f"{name:13s} kappa {cohen_kappa_score(a, b):.2f}  weighted kappa {cohen_kappa_score(a, b, weights='linear'):.2f}  "
          f"AC1 {gwet_ac1(a, b, [1, 2, 3]):.2f}  raw agreement {(a == b).mean():.2f}  "
          f"share of 3s: A {(a == 3).mean():.2f} B {(b == 3).mean():.2f}")

# inclusion rule: both annotators rate meaning 3 and both rate authenticity >= 2; gold = 3 on both scales from both
keep = (m.meaning_preservation_score_A == 3) & (m.meaning_preservation_score_B == 3) & \
       (m.authenticity_score_A >= 2) & (m.authenticity_score_B >= 2)
gold = keep & (m.authenticity_score_A == 3) & (m.authenticity_score_B == 3)
pairs = pd.read_csv(D.parent / "pairs.csv")
print(f"retained {keep.sum()} of {len(m)} ({keep.mean():.0%}), gold {gold.sum()}")
assert set(m.loc[keep, "sample_id"]) == set(pairs.sample_id) and set(m.loc[gold, "sample_id"]) == set(pairs.sample_id[pairs.gold])
print("matches data/pairs.csv (retained and gold sets)")
