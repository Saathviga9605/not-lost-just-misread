"""Summaries of the two controls in results/controls/ (notebooks 07): circuit specificity and formal-only repair.

    python analysis/controls_summary.py

Formal-only repair is compared with the repair runs of results/repair/ (same split, method, rank and seeds): mean over
seeds per pair, then a paired bootstrap over the 692 test pairs (5,000 resamples, seed 0). Offsets are refitted on the
calibration set for every run, as in the paper."""
import json, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]; L = ["positive", "negative", "neutral"]; GRID = np.arange(-8, 8.01, 0.25)


def fit_offsets(c):
    S = c[["lp_" + l for l in L]].values; y = c.label.map(L.index).values; best = (-1, 0, 0)
    for a in GRID:
        for b in GRID:
            p = (S + [0, a, b]).argmax(1); acc = np.mean([(p[y == k] == k).mean() for k in range(3)])
            if acc > best[0] + 1e-9 or (abs(acc - best[0]) < 1e-9 and abs(a) + abs(b) < abs(best[1]) + abs(best[2])): best = (acc, a, b)
    return np.array([0, best[1], best[2]])


def ok(f, prompt="fewshot6"):
    d = pd.read_csv(f); off = fit_offsets(d[(d.set == "cal") & (d.prompt == prompt)])
    x = d[(d.set == "test") & (d.prompt == prompt)].copy(); x["ok"] = (x[["lp_" + l for l in L]].values + off).argmax(1) == x.label.map(L.index)
    return x.pivot(index="sample_id", columns="version", values="ok").astype(float)


out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
for key in ("qwen3-8b-base", "deepseek-7b-base"):
    C, Rp = R / "results/controls" / key, R / "results/repair" / key; meta = json.loads((C / "meta.json").read_text())["controls"]
    P(f"\n######## {key}")
    P(f"A. overlap with the formal sentiment set: heads {meta['heads_common']}/32 (chance {meta['heads_chance']:.2f}), MLPs {meta['mlps_common']}/4; "
      f"rank correlation heads {meta['spearman_heads']:.2f}, MLPs {meta['spearman_mlps']:.2f}")
    for nm in ("patch_genz_flips", "patch_formal_contrasts"):
        d = pd.read_csv(C / f"{nm}.csv"); d["grp"] = np.where(d.set.str.startswith("random"), "random", d.set)
        t = d.groupby(["grp", "sample_id"]).hit.mean().groupby("grp").agg(["mean", "size"]).round(3)
        P(f"   {nm}: " + ", ".join(f"{g} {r['mean']:.3f} (n={int(r['size'])})" for g, r in t.iterrows()))
    base = ok(Rp / "eval_base_s0.csv"); flips = base.index[(base.original == 1) & (base.genz == 0)]; right = base.index[base.genz == 1]
    P("B. repair with and without Gen Z training data (test pairs, mean over 3 seeds)")
    g = np.random.default_rng(0)
    for meth in ("circuit", "all"):
        full = sum(ok(Rp / f"eval_{meth}_s{s}.csv") for s in range(3)) / 3
        fo = sum(ok(C / f"eval_formalonly_{meth}_s{s}.csv") for s in range(3)) / 3
        for tag, w in (("trained on both versions", full), ("trained on formal only", fo)):
            P(f"   {meth:7s} {tag:25s} orig {w.original.mean():.3f}  genz {w.genz.mean():.3f}  cost {100 * (w.original.mean() - w.genz.mean()):.1f}"
              f"  repaired {w.loc[flips, 'genz'].mean():.2f}  broken {1 - w.loc[right, 'genz'].mean():.3f}")
        dl = (full.genz - fo.genz.loc[full.index]).values; bt = dl[g.integers(0, len(dl), (5000, len(dl)))].mean(1)
        dc = ((full.original - full.genz) - (fo.original - fo.genz).loc[full.index]).values; bc = dc[g.integers(0, len(dc), (5000, len(dc)))].mean(1)
        gain_full, gain_fo = full.genz.mean() - base.genz.mean(), fo.genz.mean() - base.genz.mean()
        P(f"   {meth:7s} Gen Z accuracy, both minus formal-only: {100 * dl.mean():+.1f} [{100 * np.percentile(bt, 2.5):+.1f}, {100 * np.percentile(bt, 97.5):+.1f}];"
          f" cost difference {100 * dc.mean():+.1f} [{100 * np.percentile(bc, 2.5):+.1f}, {100 * np.percentile(bc, 97.5):+.1f}];"
          f" formal-only gives {gain_fo / gain_full:.0%} of the Gen Z accuracy gain over the frozen model")
txt = "\n".join(out).strip() + "\n"; (R / "results/controls/SUMMARY.txt").write_text(txt, encoding="utf-8"); print(txt)
