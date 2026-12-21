"""Summary of one per-source run (behaviour, probes, patching, knockout, position control, steering).

    python analysis/per_source_summary.py dynasent      # writes the same text as results/per_source/dynasent/SUMMARY.txt
    python analysis/per_source_summary.py amazon
"""
from pathlib import Path
import sys, numpy as np, pandas as pd
from scipy.stats import binomtest
D = Path(__file__).resolve().parents[1] / "results" / "per_source" / sys.argv[1]; B, M = f"{D}/behaviour", f"{D}/mech"
MODELS = ["qwen3-8b-base", "olmo2-7b", "deepseek-7b-base"]; rng = np.random.default_rng(0)
def ci(q):
    b = q[rng.integers(0, len(q), (10000, len(q)))].mean(1); return np.percentile(b, [2.5, 97.5]) * 100
def sign(b, c): return binomtest(b, b + c).pvalue if b + c else 1.0
print("# 1. Behaviour (fixed offsets)")
for k in MODELS:
    x = pd.read_csv(f"{B}/predictions_{k}.csv"); w = x.pivot(index="sample_id", columns="version", values="ok")
    lab = x.groupby("sample_id").label.first(); q = (w.original.astype(int) - w.genz.astype(int)).values
    b, c = int((w.original & ~w.genz).sum()), int((~w.original & w.genz).sum()); lo, hi = ci(q)
    print(f"{k}: original {w.original.mean():.3f} lower {w.original_lower.mean():.3f} genz {w.genz.mean():.3f} | cost {q.mean()*100:.1f} [{lo:.1f},{hi:.1f}] McNemar {b}:{c} p={sign(b,c):.2g}")
    print("   cost by label:", {l: round(float((w.original - w.genz.astype(int))[lab == l].mean() * 100), 1) for l in ["positive", "negative", "neutral"]})
print("\n# 2. Mechanism")
for k in MODELS:
    bb = pd.read_csv(f"{M}/base_{k}.csv").pivot_table(index=["group", "sample_id"], columns="version", values="margin").reset_index()
    f = bb[bb.group == "flip"]; NL = pd.read_csv(f"{M}/probe_cv_{k}.csv").layer.max() + 1
    print(f"{k} ({NL} layers): flips n={len(f)}, reproduction orig right {(f.original>0).mean():.2f} genz wrong {(f.genz<=0).mean():.2f}")
    pa = pd.read_csv(f"{M}/patch_{k}.csv"); pa = pa[pa.group == "flip"]
    for wh, g in pa.groupby("where"):
        med = g.groupby("layer").recovery.median(); L = med.index[med >= 0.5]
        print(f"   patch {wh}: first layer median recovery>=0.5: {('L%d (%.2f depth)' % (L[0], L[0]/(NL-1))) if len(L) else 'none'}; AUC {med.clip(0,1).mean():.2f}")
    kn = pd.read_csv(f"{M}/knock_{k}.csv"); a = kn[(kn.window == "all") & (kn.group == "flip")].assign(ok=lambda d: d.margin > 0)
    pv = a.pivot_table(index="sample_id", columns="target", values="ok").dropna().astype(bool)
    b, c = int((pv.marker & ~pv.control.astype(bool)).sum()), int((~pv.marker.astype(bool) & pv.control.astype(bool)).sum())
    print(f"   knockout all layers, flips fixed: marker {pv.marker.mean():.2f} vs random {pv.control.mean():.2f} (n={len(pv)}, {b}:{c}, p={sign(b,c):.2g})")
print("\n# 3. Position control (flips)")
for k in MODELS:
    d = pd.read_csv(f"{M}/position_{k}.csv"); d = d[d.group == "flip"]; d["ok"] = d.margin > 0
    kk = d[d.kind == "knockout"].pivot_table(index=["sample_id", "marker_at_end"], columns="condition", values="ok").reset_index()
    t = d[d.kind == "text"].pivot_table(index=["sample_id", "marker_at_end"], columns="condition", values="ok").reset_index()
    for end in (True, False):
        g = kk[kk.marker_at_end == end].dropna(subset=["marker", "last_words"]); tt = t[t.marker_at_end == end]
        if not len(g): continue
        b, c = int((g.marker.astype(bool) & ~g.last_words.astype(bool)).sum()), int((~g.marker.astype(bool) & g.last_words.astype(bool)).sum())
        mv = tt.marker_moved_to_start.mean() if "marker_moved_to_start" in tt else np.nan
        print(f"{k} marker_at_end={end} n={len(g)}: block marker {g.marker.mean():.2f} last words {g.last_words.mean():.2f} random {g.random.mean():.2f} ({b}:{c}, p={sign(b,c):.2g}) | removed {tt.marker_removed.mean():.2f} moved {mv:.2f}")
print("\n# 4. Steering (alpha 2) and Gen Z probe")
for k in MODELS:
    d = pd.read_csv(f"{M}/steer_{k}.csv"); d["ok"] = d.pred == d.label; g = d[d.version == "genz"]
    base = d[d.kind == "none"].pivot_table(index="sample_id", columns="version", values="ok")
    err = base.index[(base.original == 1) & (base.genz == 0)]; print(f"{k}: slang errors {len(err)}")
    for dep in sorted(g[g.kind == "steer"].depth.unique()):
        s = g[(g.kind == "steer") & (g.depth == dep) & (g.alpha == 2)].set_index("sample_id").ok.loc[err]
        r = g[(g.kind == "random") & (g.depth == dep) & (g.alpha == 2)].set_index("sample_id").ok.loc[err]
        b, c = int((s & ~r).sum()), int((~s & r).sum())
        print(f"   depth {dep:.2f}: fixed steer {s.mean():.2f} vs random {r.mean():.2f} ({b}:{c}, p={sign(b,c):.2g})")
    pr = g[g.kind == "genz_probe"].set_index("sample_id")
    for dep, s in pr.groupby("depth"):
        e = s.loc[s.index.intersection(err)]; n = int(e.ok.sum())
        print(f"   probe depth {dep:.2f}: reads slang errors right {n}/{len(e)} = {n/len(e):.2f} (chance .33, p={binomtest(n, len(e), 1/3, alternative='greater').pvalue:.1g})")
