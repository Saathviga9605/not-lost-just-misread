"""Is the slang cost a decision-threshold shift? Refit the label offsets on Gen Z text.

The paper fits one offset per label on 300 formal calibration sentences and applies it to both versions. If Gen Z text
only shifts the model's label scores by a constant, offsets fitted on Gen Z text should close the gap. For every model and
prompt in results/robustness (all 2,306 pairs, scores saved by notebook 02):

  formal offsets   both versions use the calibration-set offsets (as in the paper)
  Gen Z refit      Gen Z rewrites use offsets fitted on Gen Z rewrites of the other folds; originals keep formal offsets
  both refit       each version uses offsets fitted on that version in the other folds (each register its own threshold)

Refits use 5-fold cross-validation over pairs (seed 0), the same grid and balanced-accuracy objective as the paper, so no
sentence is scored with offsets fitted on itself. Cost = accuracy on originals minus accuracy on rewrites, in points, with
a paired bootstrap 95% interval (5,000 resamples, seed 0).

    python analysis/genz_calibration.py
"""
import numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]; RES = R / "results" / "robustness"
L = ["positive", "negative", "neutral"]; GRID = np.arange(-8, 8.01, 0.25)


def fit_offsets(S, y):
    """Same as experiments/src/robustness.py: grid over the negative and neutral offsets, maximise balanced accuracy,
    ties broken towards the smallest offsets."""
    best = (-1, 0, 0)
    for a in GRID:
        P = (S + [0, a, 0])
        for b in GRID:
            p = (P + [0, 0, b]).argmax(1); acc = np.mean([(p[y == k] == k).mean() for k in range(3)])
            if acc > best[0] + 1e-9 or (abs(acc - best[0]) < 1e-9 and abs(a) + abs(b) < abs(best[1]) + abs(best[2])): best = (acc, a, b)
    return np.array([0, best[1], best[2]])


def cv_pred(S, y, folds):
    p = np.zeros(len(y), int)
    for te in folds:
        tr = np.setdiff1d(np.arange(len(y)), te); p[te] = (S[te] + fit_offsets(S[tr], y[tr])).argmax(1)
    return p


rows, rng = [], np.random.default_rng(0)
for f in sorted(RES.glob("scores_*__*.csv")):
    key, prompt = f.stem[7:].split("__"); d = pd.read_csv(f); cols = ["lp_" + l for l in L]
    cal = d[d.set == "calibration"]; off = fit_offsets(cal[cols].values, cal.label.map(L.index).values)
    x = d[d.set == "pairs"]
    o = x[x.version == "original"].set_index("sample_id"); g = x[x.version == "genz"].set_index("sample_id").loc[o.index]
    y = o.label.map(L.index).values; So, Sg = o[cols].values, g[cols].values
    folds = np.array_split(np.random.default_rng(0).permutation(len(y)), 5)
    po_formal, pg_formal = (So + off).argmax(1), (Sg + off).argmax(1)
    pg_cv, po_cv = cv_pred(Sg, y, folds), cv_pred(So, y, folds)
    for cond, po, pg in (("formal offsets", po_formal, pg_formal), ("Gen Z refit", po_formal, pg_cv), ("both refit", po_cv, pg_cv)):
        q = (po == y).astype(int) - (pg == y).astype(int); bt = q[rng.integers(0, len(q), (5000, len(q)))].mean(1)
        bal = lambda p: np.mean([(p[y == k] == k).mean() for k in range(3)])
        rows.append(dict(model=key, prompt=prompt, condition=cond, original=(po == y).mean(), genz=(pg == y).mean(),
                         bal_original=bal(po), bal_genz=bal(pg), cost=100 * q.mean(), lo=100 * np.percentile(bt, 2.5), hi=100 * np.percentile(bt, 97.5)))
    print("done", key, prompt, flush=True)

T = pd.DataFrame(rows); T.to_csv(RES.parent / "calibration_refit.csv", index=False)
pd.set_option("display.width", 250, "display.max_rows", 200)
T["cell"] = T.apply(lambda z: f"{z.cost:+.1f} [{z.lo:+.1f},{z.hi:+.1f}]", axis=1)
out = ["## Slang cost (points) with offsets refitted on Gen Z text, all 2,306 pairs", "",
       T.pivot_table(index=["model", "prompt"], columns="condition", values="cell", aggfunc="first")[["formal offsets", "Gen Z refit", "both refit"]].to_string(), "",
       "## Accuracy original -> Gen Z", "",
       T.assign(a=lambda z: z.original.round(3).astype(str) + " -> " + z.genz.round(3).astype(str))
        .pivot_table(index=["model", "prompt"], columns="condition", values="a", aggfunc="first")[["formal offsets", "Gen Z refit", "both refit"]].to_string()]
(RES.parent / "calibration_refit.txt").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out))
