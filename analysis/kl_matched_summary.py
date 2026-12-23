"""Objective-matched repair control (notebooks 09): paired training without the KL term, compared with the paired repair
runs (results/repair, with KL) and formal-only training (results/controls, no KL). Same split, method, rank and seeds.

    python analysis/kl_matched_summary.py

Mean correctness over 3 seeds per test pair, then a paired bootstrap over the 692 test pairs (5,000 resamples, seed 0).
Offsets are refitted on the calibration set for every run, as in the paper. Also reports the unseen-prompt cost and the
language-modelling loss for the table, and circuit vs all-layer LoRA within each objective."""
import json, numpy as np, pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]; L = ["positive", "negative", "neutral"]; GRID = np.arange(-8, 8.01, 0.25)


def fit_offsets(c):
    S = c[["lp_" + l for l in L]].values; y = c.label.map(L.index).values; best = (-1, 0, 0)
    for a in GRID:
        for b in GRID:
            p = (S + [0, a, b]).argmax(1); acc = np.mean([(p[y == k] == k).mean() for k in range(3)])
            if acc > best[0] + 1e-9 or (abs(acc - best[0]) < 1e-9 and abs(a) + abs(b) < abs(best[1]) + abs(best[2])): best = (acc, a, b)
    return np.array([0, best[1], best[2]]), best[0]


def ok(d, prompt="fewshot6"):
    off, bacc = fit_offsets(d[(d.set == "cal") & (d.prompt == prompt)])
    x = d[(d.set == "test") & (d.prompt == prompt)].copy(); x["ok"] = (x[["lp_" + l for l in L]].values + off).argmax(1) == x.label.map(L.index)
    return x.pivot(index="sample_id", columns="version", values="ok").astype(float), bacc


out = []; P = lambda *a: out.append(" ".join(str(x) for x in a)); g = np.random.default_rng(0)
def boot(d):
    d = np.asarray(d); b = d[g.integers(0, len(d), (5000, len(d)))].mean(1)
    return f"{100 * d.mean():+.1f} [{100 * np.percentile(b, 2.5):+.1f}, {100 * np.percentile(b, 97.5):+.1f}]"

rows = []
for key in ("qwen3-8b-base", "deepseek-7b-base"):
    Rp, C, K = R / "results/repair" / key, R / "results/controls" / key, R / "results/kl_matched" / key
    base, _ = ok(pd.read_csv(Rp / "eval_base_s0.csv")); flips = base.index[(base.original == 1) & (base.genz == 0)]; right = base.index[base.genz == 1]
    metas = {**json.loads((Rp / "meta.json").read_text()), **json.loads((C / "meta.json").read_text()), **json.loads((K / "meta.json").read_text())}
    P(f"\n######## {key}  frozen: orig {base.original.mean():.3f} genz {base.genz.mean():.3f} cost {100 * (base.original.mean() - base.genz.mean()):.1f}")
    W = {}
    for meth in ("circuit", "all"):
        for obj, d, pre in (("paired + KL", Rp, ""), ("paired, no KL", K, "pairednokl_"), ("formal only", C, "formalonly_")):
            fs = [d / f"eval_{pre}{meth}_s{s}.csv" for s in range(3)]; ev = [pd.read_csv(f) for f in fs]
            m = sum(ok(e)[0] for e in ev) / 3; ma = sum(ok(e, "fewshot6_alt")[0] for e in ev) / 3
            cal = np.mean([ok(e)[1] for e in ev]); nll = np.mean([metas[f"{pre}{meth}_s{s}"]["lm_nll"] for s in range(3)])
            W[(meth, obj)] = m
            r = dict(model=key, method=meth, objective=obj, orig=m.original.mean(), genz=m.genz.mean(), cost=100 * (m.original.mean() - m.genz.mean()),
                     repaired=m.loc[flips, "genz"].mean(), broken=1 - m.loc[right, "genz"].mean(),
                     unseen_cost=100 * (ma.original.mean() - ma.genz.mean()), cal_bacc=cal, lm_nll=nll, params=metas[f"{pre}{meth}_s0"]["params"])
            rows.append(r)
            P(f"  {meth:7s} {obj:14s} orig {r['orig']:.3f} genz {r['genz']:.3f} cost {r['cost']:.1f} repaired {r['repaired']:.2f} broken {r['broken']:.3f}"
              f" unseen {r['unseen_cost']:.1f} cal {r['cal_bacc']:.3f} nll {r['lm_nll']:.3f}")
        a, b, c = W[(meth, "paired + KL")], W[(meth, "paired, no KL")], W[(meth, "formal only")]
        cost = lambda w: w.original - w.genz
        P(f"  {meth:7s} Gen Z data (no KL minus formal only): genz {boot(b.genz - c.genz)} orig {boot(b.original - c.original)} cost {boot(cost(b) - cost(c))}")
        P(f"  {meth:7s} KL term (with minus without):        genz {boot(a.genz - b.genz)} orig {boot(a.original - b.original)} cost {boot(cost(a) - cost(b))}")
        gb, gc = b.genz.mean() - base.genz.mean(), c.genz.mean() - base.genz.mean()
        P(f"  {meth:7s} formal only gives {gc / gb:.0%} of the Gen Z accuracy gain of paired training without KL")
    for obj in ("paired + KL", "paired, no KL"):
        ci, al = W[("circuit", obj)], W[("all", obj)]
        P(f"  circuit minus all-layer, {obj}: genz {boot(ci.genz - al.genz)} cost {boot((ci.original - ci.genz) - (al.original - al.genz))}")

pd.DataFrame(rows).to_csv(R / "results/kl_matched/summary.csv", index=False)
txt = "\n".join(out).strip() + "\n"; (R / "results/kl_matched/SUMMARY.txt").write_text(txt, encoding="utf-8"); print(txt)
