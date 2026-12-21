"""Mechanism of the slang cost, three families, three labels (same prompt/offsets as the behavioural run).
Per model, on its flip pairs (original right, Gen Z wrong) and label-matched controls (both right):
 1. PROBE: 3-class logistic probe per layer, trained on ORIGINAL sentences of pairs not selected for this model,
    at the last review token and the final position; applied to original and Gen Z versions of selected pairs.
 2. SUFFIX PATCHING: "\\nSentiment:" is identical in both versions, so we patch the residual stream (layer output) from the
    original run into the Gen Z run at (a) all suffix positions, (b) the final position only; recovery per layer.
 3. MARKER KNOCKOUT: block attention from later tokens to the slang-marker tokens (6-layer windows, and all layers),
    vs blocking the same number of random other review tokens. Does removing the slang fix the flip?
Margin = adjusted log-prob of the true label minus the best other label (offsets from the behavioural run); > 0 = correct.
Resumable per pair; saves to Drive on Colab. LOCAL=1 runs a tiny Qwen3-0.6B test."""
import gc, json, os, sys, time, warnings
import numpy as np, pandas as pd, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore"); torch.set_grad_enabled(False)

LOCAL = os.environ.get("LOCAL") == "1"
if LOCAL: OUT = Path(os.environ["OUT"])
elif Path("/kaggle").exists(): OUT = Path("/kaggle/working/genz_mech")
else:
    from google.colab import drive; drive.mount("/content/drive"); OUT = Path("/content/drive/MyDrive/genz_mech")
OUT.mkdir(parents=True, exist_ok=True)

LABELS = ["positive", "negative", "neutral"]
SHOTS = [("The staff were kind and the room was lovely.", "positive"), ("The package arrived late and the box was damaged.", "negative"),
         ("The store opens at nine on weekdays.", "neutral"), ("My order was wrong and nobody helped.", "negative"),
         ("We had a wonderful evening and will return.", "positive"), ("I bought it for my brother last month.", "neutral")]
PROMPT = ("Decide whether the sentiment of each review sentence is positive, negative or neutral.\n\n"
          + "".join(f"Review: {t}\nSentiment: {l}\n\n" for t, l in SHOTS))
HEAD = PROMPT + "Review: "
MODELS = [("qwen3-8b-base", "Qwen/Qwen3-8B-Base"), ("olmo2-7b", "allenai/OLMo-2-1124-7B"), ("deepseek-7b-base", "deepseek-ai/deepseek-llm-7b-base")]
OFFSETS = {"qwen3-8b-base": [0, 0.0, -0.75], "olmo2-7b": [0, -0.25, 2.75], "deepseek-7b-base": [0, 0.25, 0.25]}  # behavioural run
W = 6


class Runner:
    def __init__(self, name, off):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if LOCAL else torch.bfloat16,
                                                      device_map=None if LOCAL else "auto", attn_implementation="eager").eval()
        self.layers = self.m.model.layers; self.NL = len(self.layers); self.dev = self.m.model.embed_tokens.weight.device
        ids = [self.tok.encode(" " + w, add_special_tokens=False)[0] for w in LABELS]; assert len(set(ids)) == 3
        self.ids = ids; self.off = torch.tensor(off, dtype=torch.float32)

    def enc(self, text):
        x = self.tok(HEAD + text + "\nSentiment:", return_tensors="pt", return_offsets_mapping=True)
        off = x["offset_mapping"][0].tolist(); a0 = len(HEAD); a1 = a0 + len(text)
        tk = lambda s, e: [k for k, (a, b) in enumerate(off) if a < e and b > s and b > a]
        rev = tk(a0, a1); suf = [k for k, (a, b) in enumerate(off) if a >= a1 and b > a]
        return dict(ids=x["input_ids"], rev=rev, suf=suf, end=rev[-1], final=len(off) - 1, tk=tk, a0=a0)

    @staticmethod
    def aligned(eo, eg):
        """Trailing suffix tokens identical in both versions (a final '.' can merge with the newline into one token)."""
        io, ig = eo["ids"][0].tolist(), eg["ids"][0].tolist(); n = 0
        while n < min(len(eo["suf"]), len(eg["suf"])) and io[eo["suf"][-1 - n]] == ig[eg["suf"][-1 - n]]: n += 1
        return eo["suf"][len(eo["suf"]) - n:], eg["suf"][len(eg["suf"]) - n:]

    def forward(self, ids, B=1, capture=None, patch=None, block=None):
        """capture: positions -> {L: [len(pos), d]} for row 0. patch: list (len B) of None or (L, positions, vectors[len(pos), d]).
        block: list (len B) of None or (layer_set, query_positions, key_positions)."""
        T = ids.shape[1]; cap, hooks = {}, []
        neg = torch.finfo(torch.float32).min
        def pre(L):
            def f(mod, args, kw):
                if not block or not any(b and L in b[0] for b in block): return None
                m = kw.get("attention_mask")
                if m is None or m.dtype == torch.bool:
                    base = torch.full((T, T), neg).triu(1)
                    if m is not None: base = base.masked_fill(~m[0, 0].cpu(), neg)
                    m = base[None, None]
                m = m.expand(B, 1, T, T).clone().float()
                for bi, b in enumerate(block):
                    if b and L in b[0]: m[bi, 0, torch.tensor(b[1])[:, None], torch.tensor(b[2])[None, :]] = neg
                hs = args[0] if args else kw["hidden_states"]; kw["attention_mask"] = m.to(hs.device, hs.dtype)
                return args, kw
            return f
        def post(L):
            def f(mod, inp, o):
                h = o[0] if isinstance(o, tuple) else o
                if capture is not None: cap[L] = h[0, capture].float().cpu()
                if patch:
                    for bi, p in enumerate(patch):
                        if p and p[0] == L: h[bi, p[1]] = p[2].to(h.device, h.dtype)
            return f
        for L in range(self.NL):
            if block: hooks.append(self.layers[L].register_forward_pre_hook(pre(L), with_kwargs=True))
            if capture is not None or patch: hooks.append(self.layers[L].register_forward_hook(post(L)))
        try: lg = self.m(input_ids=ids.repeat(B, 1).to(self.dev), logits_to_keep=1).logits[:, -1].float().cpu()
        finally:
            for h in hooks: h.remove()
        return torch.log_softmax(lg, -1)[:, self.ids] + self.off, cap

    @staticmethod
    def margin(adj, y):  # y = true label index
        a = adj.clone(); t = a[:, y].clone(); a[:, y] = -1e9; return (t - a.max(1).values).numpy()


PDEV = "cuda" if torch.cuda.is_available() else "cpu"


def fit_probe(X, y, C=0.01, iters=300):
    """Multinomial logistic regression for ALL layers at once on the GPU (same objective as sklearn's
    StandardScaler + LogisticRegression(C)): sum of cross-entropy + ||W||^2 / (2C). X: [n, NL, d]."""
    with torch.enable_grad():
        X = torch.as_tensor(X, device=PDEV); yt = torch.as_tensor(y, device=PDEV)
        mu, sd = X.mean(0), X.std(0) + 1e-6; Z = ((X - mu) / sd).transpose(0, 1)          # [NL, n, d]
        NL, n, d = Z.shape; Wt = torch.zeros(NL, d, 3, device=PDEV, requires_grad=True); bt = torch.zeros(NL, 1, 3, device=PDEV, requires_grad=True)
        opt = torch.optim.LBFGS([Wt, bt], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); lg = Z @ Wt + bt
            loss = torch.nn.functional.cross_entropy(lg.reshape(-1, 3), yt.repeat(NL), reduction="sum") + (Wt ** 2).sum() / (2 * C)
            loss.backward(); return loss
        opt.step(closure)
    return dict(mu=mu.cpu(), sd=sd.cpu(), W=Wt.detach().cpu(), b=bt.detach().cpu())


def probe_proba(p, L, vec):
    z = (vec - p["mu"][L]) / p["sd"][L]
    return torch.softmax(z @ p["W"][L] + p["b"][L][0], -1).numpy()


def cv_probe(X, y, k=5):
    """Stratified-ish 5-fold CV accuracy per layer (seeded)."""
    idx = np.random.default_rng(0).permutation(len(y)); folds = np.array_split(idx, k); acc = np.zeros(X.shape[1])
    for f in folds:
        tr = np.setdiff1d(idx, f); p = fit_probe(X[tr], y[tr])
        Z = (torch.as_tensor(X[f]) - p["mu"]) / p["sd"]                                    # [m, NL, d]
        pred = torch.einsum("mld,ldc->mlc", Z, p["W"]).add(p["b"][:, 0]).argmax(-1).numpy()
        acc += (pred == y[f][:, None]).mean(0) / k
    return acc


def run_model(key, name, sel, pool):
    if (OUT / f"DONE_{key}").exists(): print("already done:", key); return
    t0 = time.time(); R = Runner(name, OFFSETS[key]); NL = R.NL; print("loaded", key, NL, "layers", flush=True)
    # sanity: empty knockout = baseline; patching the original's last-layer suffix into Gen Z reproduces the original
    s0 = sel[sel.group == "flip"].iloc[0]; eo, eg = R.enc(s0.original), R.enc(s0.genz)
    b0, capo = R.forward(eo["ids"], capture=eo["suf"]); b1, _ = R.forward(eo["ids"], B=2, block=[None, (set(), [], [])])
    print(f"batch-size noise (B=1 vs B=2, same input): {(b0[0] - b1[0]).abs().max():.3f}", flush=True)
    assert torch.allclose(b1[0], b1[1], atol=1e-3), "sanity: empty knockout changed the output"
    po, pg = R.aligned(eo, eg)
    if po:
        pz, _ = R.forward(eg["ids"], patch=[(NL - 1, pg, capo[NL - 1][len(eo["suf"]) - len(po):])])
        print(f"sanity patch-last-layer {pz[0].numpy().round(2)} vs original {b0[0].numpy().round(2)}", flush=True)
        assert torch.allclose(pz[0], b0[0], atol=0.1), "sanity: last-layer patch should reproduce the original"
    # 1. probe training on originals of non-selected pairs
    tr = pool[~pool.sample_id.isin(sel.sample_id)]
    if LOCAL: tr = tr.groupby("original_sentiment").sample(20, random_state=0)
    X = {r: np.zeros((len(tr), NL, R.m.config.hidden_size), np.float32) for r in ("end", "final")}
    for i, t in enumerate(tr.original_sentence):
        e = R.enc(t); _, c = R.forward(e["ids"], capture=[e["end"], e["final"]])
        for L in range(NL): X["end"][i, L], X["final"][i, L] = c[L][0].numpy(), c[L][1].numpy()
        if i % 200 == 0: print(f"  probe data {i}/{len(tr)} {time.time() - t0:.0f}s", flush=True)
    y = tr.original_sentiment.map(LABELS.index).values; probes, cv = {}, []
    for r in X:
        acc = cv_probe(X[r], y)
        for L in range(NL): cv.append(dict(model=key, role=r, layer=L, cv_acc=float(acc[L])))
        probes[r] = fit_probe(X[r], y)
        print(f"  probe {r} trained, best 5-fold acc {acc.max():.3f} {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(cv).to_csv(OUT / f"probe_cv_{key}.csv", index=False); del X
    # 2-3. per pair
    files = {k: OUT / f"{k}_{key}.csv" for k in ("probe", "patch", "knock", "base")}
    done = set(pd.read_csv(files["base"]).sample_id) if files["base"].exists() else set()
    starts = list(range(0, NL - W + 1, 3)) + ([NL - W] if (NL - W) % 3 else [])
    rng = np.random.default_rng(0)
    for n, s in enumerate(sel.itertuples()):
        if s.sample_id in done: continue
        y = LABELS.index(s.label); tag = dict(model=key, sample_id=s.sample_id, group=s.group, label=s.label, auth_level=s.auth_level)
        rows = {k: [] for k in files}; enc = {}
        for v, text in (("original", s.original), ("genz", s.genz)):
            e = R.enc(text); enc[v] = e
            adj, c = R.forward(e["ids"], capture=[e["end"]] + e["suf"]); enc[v]["cap"] = c
            rows["base"].append(dict(tag, version=v, margin=float(R.margin(adj, y)[0]), pred=LABELS[int(adj[0].argmax())]))
            for L in range(NL):
                for r, vec in (("end", c[L][0]), ("final", c[L][-1])):
                    rows["probe"].append(dict(tag, version=v, role=r, layer=L, p_true=float(probe_proba(probes[r], L, vec)[y])))
        mo, mg = rows["base"][0]["margin"], rows["base"][1]["margin"]
        eo, eg = enc["original"], enc["genz"]
        po, pg = R.aligned(eo, eg)
        if po and abs(mo - mg) > 1e-3:
            for where, k in (("suffix", len(po)), ("final", 1)):
                pt = [None] + [(L, pg[-k:], eo["cap"][L][-k:]) for L in range(NL)]   # row 0 = unpatched reference in the same batch
                adj, _ = R.forward(eg["ids"], B=NL + 1, patch=pt); mm = R.margin(adj, y); ref = mm[0]
                for L in range(NL): rows["patch"].append(dict(tag, where=where, n_pos=k, layer=L, ref=float(ref), margin=float(mm[L + 1]),
                                                              recovery=float((mm[L + 1] - ref) / (mo - ref))))
        sp = json.loads(s.mspans)
        if sp:
            keys = sorted({k for a, b in sp for k in eg["tk"](eg["a0"] + a, eg["a0"] + b)})
            others = [k for k in eg["rev"] if k not in keys]
            ctrl = sorted(rng.choice(others, min(len(keys), len(others)), replace=False).tolist()) if others else []
            for tgt, ks in (("marker", keys), ("control", ctrl)):
                if not ks: continue
                q = [k for k in range(ks[0] + 1, eg["final"] + 1) if k not in ks]
                wins = [("all", set(range(NL)))] + [(f"L{a}-{a + W - 1}", set(range(a, a + W))) for a in starts]
                adj, _ = R.forward(eg["ids"], B=len(wins) + 1, block=[None] + [(ls, q, ks) for _, ls in wins]); mm = R.margin(adj, y)
                for (wn, _), v in zip(wins, mm[1:]):   # row 0 = unblocked reference in the same batch
                    rows["knock"].append(dict(tag, target=tgt, window=wn, n_tok=len(ks), ref=float(mm[0]), margin=float(v), delta=float(v - mm[0])))
        for k, f in files.items():
            if rows[k]: pd.DataFrame(rows[k]).to_csv(f, mode="a", header=not f.exists(), index=False)
        if n % 10 == 0: print(f"  {key}: pair {n + 1}/{len(sel)} {time.time() - t0:.0f}s", flush=True)
    (OUT / f"DONE_{key}").write_text("ok"); print("DONE", key, round(time.time() - t0), "s", flush=True)
    del R; gc.collect(); torch.cuda.empty_cache()


def summary():
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print("=" * 30, "PASTE FROM HERE", "=" * 30)
    for key, _ in MODELS:
        if not (OUT / f"base_{key}.csv").exists(): continue
        b, pr, cv = (pd.read_csv(OUT / f"{k}_{key}.csv") for k in ("base", "probe", "probe_cv"))
        NL = pr.layer.max() + 1; show = sorted(set(list(range(0, NL, 4)) + [NL - 1]))
        print(f"\n######## {key} ({NL} layers)")
        bb = b.pivot_table(index=["group", "sample_id"], columns="version", values="margin").reset_index()
        print("reproduction (eager, unbatched): flips original right", f"{(bb[bb.group == 'flip'].original > 0).mean():.2f}",
              "genz wrong", f"{(bb[bb.group == 'flip'].genz <= 0).mean():.2f}", "| controls both right",
              f"{((bb[bb.group == 'control'].original > 0) & (bb[bb.group == 'control'].genz > 0)).mean():.2f}")
        c = cv.pivot_table(index="role", columns="layer", values="cv_acc")[show].round(2); print("probe 5-fold acc (3-class):\n" + c.to_string())
        t = pr.pivot_table(index=["role", "group", "version"], columns="layer", values="p_true")[show].round(2)
        print("probe P(true label):\n" + t.to_string())
        if (OUT / f"patch_{key}.csv").exists():
            pa = pd.read_csv(OUT / f"patch_{key}.csv"); pa = pa[pa.group == "flip"]
            t = pa.pivot_table(index="where", columns="layer", values="recovery", aggfunc="median")[show].round(2)
            print(f"patching original -> Gen Z, flips, median recovery (n={pa.sample_id.nunique()}):\n" + t.to_string())
            fx = pa.assign(fixed=pa.margin > 0).pivot_table(index="where", columns="layer", values="fixed")[show].round(2)
            print("fraction of flips fixed by the patch:\n" + fx.to_string())
        if (OUT / f"knock_{key}.csv").exists():
            k = pd.read_csv(OUT / f"knock_{key}.csv")
            a = k[k.window == "all"].assign(fixed=lambda d: d.margin > 0)
            print("knockout, all layers: mean change in margin and fraction correct after blocking:")
            print(a.groupby(["group", "target"]).agg(n=("sample_id", "nunique"), delta=("delta", "mean"), correct=("fixed", "mean")).round(2).to_string())
            wv = k[(k.window != "all")].pivot_table(index=["group", "target"], columns="window", values="delta").round(2)
            wv = wv[sorted(wv.columns, key=lambda s: int(s[1:].split("-")[0]))]; print("knockout by 6-layer window (mean change in margin):\n" + wv.to_string())
    print("=" * 30, "PASTE UNTIL HERE", "=" * 30)


def main(sel_all, pool):
    for key, name in MODELS:
        sel = sel_all[sel_all.model == (key if not LOCAL else "qwen3-8b-base")]
        try: run_model(key, name, sel, pool)
        except AssertionError: raise
        except Exception as e: print("FAILED", key, repr(e)[:400], flush=True); gc.collect(); torch.cuda.empty_cache()
    summary()


if LOCAL and __name__ == "__main__":
    MODELS[:] = [("qwen3-0.6b-base", "Qwen/Qwen3-0.6B-Base")]; OFFSETS["qwen3-0.6b-base"] = OFFSETS["qwen3-8b-base"]
    sel = pd.read_csv(sys.argv[1]); pool = pd.read_csv(sys.argv[2])
    sel = sel[sel.model == "qwen3-8b-base"]; sel = pd.concat([sel[sel.group == "flip"].head(3), sel[sel.group == "control"].head(2)])
    main(sel, pool)
