"""Repair table (means and SDs over 3 seeds, with paired bootstrap CIs for Gen Z accuracy) and the circuit
necessity / preservation tests, for Qwen3-8B and DeepSeek-7B.

    python analysis/repair_and_ablation_summary.py
"""
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1] / "results"; L = ["positive", "negative", "neutral"]
COLS = ["orig", "genz", "cost", "fixed", "broke_genz", "alt_cost", "cal_bacc", "lm_nll", "params"]


def fit_offsets(c):   # same grid as the experiments: balanced accuracy on the calibration set
    X = c[["lp_" + l for l in L]].values; y = c.label.map(L.index).values; grid = np.arange(-8, 8.01, .25); best = (-1, 0, 0)
    for a in grid:
        for b in grid:
            p = (X + [0, a, b]).argmax(1); acc = np.mean([(p[y == k] == k).mean() for k in range(3)])
            if acc > best[0] + 1e-9 or (abs(acc - best[0]) < 1e-9 and abs(a) + abs(b) < abs(best[1]) + abs(best[2])): best = (acc, a, b)
    return np.array([0, best[1], best[2]])


def genz_ok(f):   # per-pair correctness of the Gen Z version under the training prompt, offsets refitted per run
    d = pd.read_csv(f); d = d[d.prompt == "fewshot6"]; off = fit_offsets(d[d.set == "cal"])
    x = d[(d.set == "test") & (d.version == "genz")].set_index("sample_id")
    return pd.Series((x[["lp_" + l for l in L]].values + off).argmax(1) == x.label.map(L.index).values, index=x.index)


for key in ("qwen3-8b-base", "deepseek-7b-base"):
    D = R / "repair" / key; s = pd.read_csv(D / "repair_summary.csv")
    print(f"\n######## {key}: repair on held-out test pairs (mean over seeds; sd in brackets)")
    g = s.groupby("method")[COLS]; t = g.mean().round(3).astype(str) + " (" + g.std().fillna(0).round(3).astype(str) + ")"
    print(t.reindex(["base", "reft", "circuit", "random", "all"]).to_string())
    ok = {m: pd.concat([genz_ok(f) for f in sorted(D.glob(f"eval_{m}_s*.csv"))], axis=1).mean(axis=1).sort_index() for m in ("base", "reft", "circuit", "random", "all")}
    rng = np.random.default_rng(0)   # same bootstrap as the notebook: one generator, 5,000 resamples, this order
    for other in ("base", "reft", "random", "all"):
        d = (ok["circuit"] - ok[other].loc[ok["circuit"].index]).values; b = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
        print(f"Gen Z accuracy, circuit minus {other}: {100 * d.mean():+.1f} points [{100 * np.percentile(b, 2.5):+.1f}, {100 * np.percentile(b, 97.5):+.1f}]")

    A = R / "ablation" / key
    print(f"\n######## {key}: necessity / preservation (circuit vs 5 random sets of the same size)")
    for fn, what in (("noise_flips", "Gen Z -> formal on flips: formal predictions broken"),
                     ("noise_ctrl", "Gen Z -> formal on both-correct pairs: formal predictions broken"),
                     ("denoise_ctrl", "formal -> Gen Z on both-correct pairs: Gen Z predictions kept"),
                     ("mean_orig", "mean ablation on all test originals: accuracy clean -> ablated")):
        d = pd.read_csv(A / f"{fn}.csv"); d["grp"] = np.where(d.set.str.startswith("random"), "random", d.set)
        for grp, x in d.groupby("grp"):
            v = (f"{x.ok_clean.mean():.3f} -> {x.ok_patch.mean():.3f}" if fn == "mean_orig" else
                 f"{x.ok_patch.mean():.3f}" if fn == "denoise_ctrl" else f"{1 - x.ok_patch.mean():.3f}")
            print(f"  {what:62s} {grp:8s} {v}  (n={len(x)})")
