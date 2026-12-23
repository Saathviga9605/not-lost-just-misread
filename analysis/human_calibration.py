"""Do the human-rewrite costs survive refitting the decision thresholds?

Same procedure as analysis/genz_calibration.py, applied to the 1,000 originals of notebook 08 (results/human_vs_llm):
'formal offsets' uses the calibration-set offsets for every version; 'both refit' gives each version (original, LLM
rewrite, human rewrite) offsets fitted on that version in the other folds (5-fold CV over pairs, seed 0). Cost = accuracy
on originals minus accuracy on the rewrite, in points, paired bootstrap 95% interval (5,000 resamples, seed 0).

    python analysis/human_calibration.py
"""
import numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]; RES = R / "results" / "human_vs_llm"
L = ["positive", "negative", "neutral"]; GRID = np.arange(-8, 8.01, 0.25)


def fit_offsets(S, y):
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
    x = d[d.set == "pairs"]; o = x[x.version == "original"].set_index("sample_id")
    V = {v: x[x.version == v].set_index("sample_id").loc[o.index][cols].values for v in ("llm", "human")}
    y = o.label.map(L.index).values; So = o[cols].values
    folds = np.array_split(np.random.default_rng(0).permutation(len(y)), 5)
    preds = {"formal offsets": {"original": (So + off).argmax(1), **{v: (S + off).argmax(1) for v, S in V.items()}},
             "both refit": {"original": cv_pred(So, y, folds), **{v: cv_pred(S, y, folds) for v, S in V.items()}}}
    for cond, P in preds.items():
        for v in ("llm", "human"):
            q = (P["original"] == y).astype(int) - (P[v] == y).astype(int); bt = q[rng.integers(0, len(q), (5000, len(q)))].mean(1)
            rows.append(dict(model=key, prompt=prompt, condition=cond, rewrite=v, original=(P["original"] == y).mean(),
                             rewritten=(P[v] == y).mean(), cost=100 * q.mean(), lo=100 * np.percentile(bt, 2.5), hi=100 * np.percentile(bt, 97.5)))
    print("done", key, prompt, flush=True)

T = pd.DataFrame(rows); T.to_csv(RES / "calibration_refit.csv", index=False)
T["cell"] = T.apply(lambda z: f"{z.cost:+.1f} [{z.lo:+.1f},{z.hi:+.1f}]", axis=1)
pd.set_option("display.width", 250)
out = ["## Cost (points) on 1,000 originals, LLM vs human rewrites, formal offsets vs both refit", "",
       T.pivot_table(index=["model", "prompt"], columns=["condition", "rewrite"], values="cell", aggfunc="first").to_string()]
(RES / "CALIBRATION_REFIT.txt").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out))

