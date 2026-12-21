"""Dataset audits and behavioural breakdowns reported in the paper (data section, behaviour section and appendix).
Inputs: data/restored/pairs.csv (run scripts/restore_amazon.py first; the audits need the Amazon originals) and
results/robustness/scores_*__fewshot6.csv (base models, main prompt, all 2,306 pairs).

    python analysis/dataset_audit_and_breakdowns.py
"""
import re, sys, numpy as np, pandas as pd
from pathlib import Path
from itertools import combinations

L = ["positive", "negative", "neutral"]
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
R = Path(__file__).resolve().parents[1]
if not (R / "data/restored/pairs.csv").exists(): sys.exit("run `python scripts/restore_amazon.py` first")
pairs = pd.read_csv(R / "data/restored/pairs.csv"); pairs["genz_markers"] = pairs.genz_markers.fillna("")

# ---------------- dataset audits
P("## Dataset audits (2,306 pairs)")
num = re.compile(r"\d+(?:[.,]\d+)?")
o_n = pairs.original_sentence.apply(lambda s: set(num.findall(s))); g_n = pairs.genz_sentence.apply(lambda s: set(num.findall(s)))
has = o_n.str.len() > 0
P(f"originals with digits: {has.sum()}; all digit strings kept in rewrite: {(o_n[has] <= g_n[has]).mean():.3f} (n missing {(~(o_n[has] <= g_n[has])).sum()})")
neg = re.compile(r"\b(not|no|never|nothing|none|nobody|n't|cannot|cant|dont|didnt|doesnt|isnt|wasnt|wont|aint)\b|n't", re.I)
on, gn = pairs.original_sentence.str.contains(neg), pairs.genz_sentence.str.contains(neg)
P(f"negation in original: {on.sum()}; also in rewrite: {(on & gn).sum()} ({(on & gn).sum() / on.sum():.3f}); negation only in rewrite: {(~on & gn).sum()}")
lr = pairs.genz_sentence.str.split().str.len() / pairs.original_sentence.str.split().str.len()
P(f"length ratio genz/original words: median {lr.median():.2f}, IQR {lr.quantile(.25):.2f}-{lr.quantile(.75):.2f}, >2x {(lr > 2).mean():.3f}, <0.5x {(lr < .5).mean():.3f}")
POS = {"slaps", "bussin", "fire", "ate", "slay", "goated", "w", "elite", "a vibe", "understood the assignment", "hits different", "no notes", "valid", "sheesh"}
NEG = {"mid", "l", "not it", "the ick", "sus", "cooked", "trash", "ain't it", "aint it", "ratio", "flop", "big yikes", "ick", "smh"}
ms = pairs.genz_markers.str.lower().str.split(";").apply(lambda x: {t.strip() for t in x if t.strip()})
pairs["cat"] = ms.apply(lambda s: "positive slang" if s & POS and not s & NEG else "negative slang" if s & NEG and not s & POS else "both" if s & POS and s & NEG else "neutral tags only" if s else "no listed marker")
P("marker category x label (rows = category):"); P(pd.crosstab(pairs.cat, pairs.original_sentiment).to_string())
P("note: smh counted as negative (frustration).")
def endmark(r):
    s = r.genz_sentence.lower().rstrip(" .!?,"); return any(s.endswith(" " + t) or s == t for t in ms[r.name])
pairs["end"] = pairs.apply(endmark, axis=1)
P(f"marker ends sentence: {pairs.end.mean():.3f}; by label {pairs.groupby('original_sentiment').end.mean().round(3).to_dict()}")
first = pairs.genz_sentence.str.lower().str.split().str[0]; last = pairs.genz_sentence.str.lower().str.rstrip(" .!?").str.split().str[-1]
P(f"most common first words: {first.value_counts().head(8).to_dict()}"); P(f"most common last words: {last.value_counts().head(8).to_dict()}")
P(f"distinct first words {first.nunique()}, distinct last words {last.nunique()}")
P(f"markers per rewrite (listed): mean {ms.str.len().mean():.2f}; distribution {ms.str.len().value_counts().sort_index().to_dict()}")

# ---------------- behaviour
def fit_off(c):
    X = c[["lp_" + l for l in L]].values; y = c.label.map(L.index).values; grid = np.arange(-8, 8.01, .25); best = (-1, 0, 0)
    for a in grid:
        for b in grid:
            p = (X + [0, a, b]).argmax(1); acc = np.mean([(p[y == k] == k).mean() for k in range(3)])
            if acc > best[0] + 1e-9 or (abs(acc - best[0]) < 1e-9 and abs(a) + abs(b) < abs(best[1]) + abs(best[2])): best = (acc, a, b)
    return np.array([0, best[1], best[2]])
rng = np.random.default_rng(0)
def ci(q):
    b = q[rng.integers(0, len(q), (4000, len(q)))].mean(1); return np.percentile(b, 2.5) * 100, np.percentile(b, 97.5) * 100
P("\n## Behaviour, base models, six-shot prompt (calibrated, offsets fitted on the 300 calibration sentences)")
W = {}
for m in ["qwen3-8b-base", "olmo2-7b", "deepseek-7b-base"]:
    d = pd.read_csv(R / f"results/robustness/scores_{m}__fewshot6.csv"); off = fit_off(d[d.set == "calibration"])
    x = d[d.set == "pairs"].copy(); x["pred"] = [L[i] for i in (x[["lp_" + l for l in L]].values + off).argmax(1)]; x["ok"] = x.pred == x.label
    lp = x[["lp_" + l for l in L]].values + off; yi = x.label.map(L.index).values
    oth = lp.copy(); oth[np.arange(len(lp)), yi] = -np.inf; x["margin"] = lp[np.arange(len(lp)), yi] - oth.max(1)
    w = x.pivot(index="sample_id", columns="version", values="ok").astype(bool); W[m] = w
    mg = x[x.version == "original"].set_index("sample_id").margin
    z = pairs.set_index("sample_id").join(w).join(mg.rename("om"))
    P(f"\n### {m}  offsets {off}")
    bacc = lambda col: np.mean([z[z.original_sentiment == l][col].mean() for l in L])
    P(f"accuracy orig {z.original.mean():.3f} genz {z.genz.mean():.3f} | balanced acc orig {bacc('original'):.3f} genz {bacc('genz'):.3f} | lowercased {z.original_lower.mean():.3f}")
    P("per class (orig -> genz, cost):", {l: f"{z[z.original_sentiment == l].original.mean():.3f}->{z[z.original_sentiment == l].genz.mean():.3f} ({100 * (z[z.original_sentiment == l].original.mean() - z[z.original_sentiment == l].genz.mean()):+.1f})" for l in L})
    g = x[(x.version == "genz")].set_index("sample_id"); fl = w.index[w.original & ~w.genz]
    P(f"flips {len(fl)}; flips by true->pred:", g.loc[fl].groupby(["label", "pred"]).size().to_dict())
    P("confusion Gen Z (rows true, cols pred):"); P(pd.crosstab(g.label, g.pred).reindex(index=L, columns=L).to_string())
    P("confusion original:"); P(pd.crosstab(x[x.version == "original"].label, x[x.version == "original"].pred).reindex(index=L, columns=L).to_string())
    z["q"] = z.original.astype(int) - z.genz.astype(int)
    z["len_bin"] = pd.qcut(z.original_sentence.str.split().str.len(), 3, labels=["short", "medium", "long"])
    z["conf_bin"] = pd.qcut(z.om.rank(method="first"), 3, labels=["low", "mid", "high"])
    for col, nm in (("len_bin", "original length tertile"), ("conf_bin", "model confidence on original (margin tertile)"), ("cat", "marker category"), ("end", "marker ends sentence"), ("source", "source")):
        t = z.groupby(col, observed=True).agg(n=("q", "size"), cost=("q", lambda s: 100 * s.mean()))
        t["ci"] = [("[%.1f, %.1f]" % ci(z[z[col] == k].q.values)) for k in t.index]
        P(f"cost by {nm}:"); P(t.round(1).to_string())
    # calibration transfer: offsets fitted on half of the Amazon originals, cost on the other half, vs DynaSent-calibration offsets
    amz = x[x.source == "Amazon Reviews 2023"]; ids = amz.sample_id.unique(); g2 = np.random.default_rng(1); h = set(g2.choice(ids, len(ids) // 2, replace=False))
    fitset = amz[(amz.version == "original") & amz.sample_id.isin(h)]; off2 = fit_off(fitset)
    ev = amz[~amz.sample_id.isin(h)].copy()
    for nm2, o in (("DynaSent-cal offsets", off), ("Amazon-fitted offsets", off2)):
        ev["ok2"] = [L[i] for i in (ev[["lp_" + l for l in L]].values + o).argmax(1)] == ev.label
        ww = ev.pivot(index="sample_id", columns="version", values="ok2").astype(bool)
        P(f"calibration transfer, held-out Amazon half ({len(ww)}): {nm2} {o} -> orig {ww.original.mean():.3f} genz {ww.genz.mean():.3f} cost {100 * (ww.original.mean() - ww.genz.mean()):.1f}")
P("\n## Error overlap across base models (flips = original right, Gen Z wrong)")
F = {m: set(w.index[w.original & ~w.genz]) for m, w in W.items()}
for a, b in combinations(F, 2): P(f"{a} & {b}: {len(F[a] & F[b])} shared; Jaccard {len(F[a] & F[b]) / len(F[a] | F[b]):.2f}")
allw = set.intersection(*F.values()); P(f"flipped by all three: {len(allw)}; by any: {len(set.union(*F.values()))}")
print("\n".join(out))
