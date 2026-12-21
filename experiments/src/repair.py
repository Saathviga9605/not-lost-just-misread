"""Why + repair. Run after robustness.py (uses ROOT, LOCAL, LABELS, render, fit_offsets).

1. Split: pairs are split 70/30 into train/test, stratified by source x label, seed 0. A pair is only ever in one side.
2. Why (train pairs only): attribution patching (Nanda 2023; Syed et al. 2023). For every attention head (its slice of
   the o_proj input) and every MLP (down_proj output), the linear estimate of how much the label margin of the Gen Z run
   would recover if that component's activation at the aligned prompt-suffix positions were replaced by its value in the
   original run: sum over suffix positions of (a_orig - a_genz) . dmargin/da_genz. The top-k heads and MLPs are the
   "circuit". It is validated by real activation patching on held-out test flips, against random sets of the same size.
3. Repair (trained on train pairs, scored on test pairs). The loss is the same for every method: CE on the Gen Z text,
   CE on the original, and KL(frozen-model original distribution || Gen Z distribution).
   - reft    : learned steering, LoReFT-style (Wu et al. 2024) rank-4 intervention on the residual stream at one layer
               (the layer with the most attribution), at the fixed prompt-suffix positions. Weights are untouched.
   - circuit : LoRA on the selected heads (masked o_proj input) and the selected MLPs (down_proj).
   - random  : the same, on a random set of heads/MLPs of the same size (re-drawn for each seed).
   - all     : LoRA on o_proj + down_proj of all layers, rank chosen so the parameter count matches the circuit.
   Evaluated on held-out originals and Gen Z with the training prompt and an unseen prompt (fewshot6_alt), on the 300
   formal calibration sentences, and with LM loss on formal text (to check nothing else breaks). Offsets are re-fitted
   on the calibration set for every model, as before. Resumable: every (method, seed) result is its own file."""
import math, json, random, time, gc, os
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

CFG = dict(frac_train=0.7, n_attr=400, k_heads=32, k_mlps=4, rank=8, reft_rank=4, epochs=2, bs=8, lr_lora=3e-4, lr_reft=2e-3,
           kl=1.0, seeds=[0, 1, 2], n_random_valid=5, methods=["reft", "circuit", "random", "all"], eval_bs=16)
if LOCAL: CFG.update(n_attr=10, k_heads=8, k_mlps=2, epochs=1, bs=2, seeds=[0], n_random_valid=2, eval_bs=4)
TRAIN_PROMPT, EVAL_PROMPTS = "fewshot6", ["fewshot6", "fewshot6_alt"]


def make_split(pairs, seed=0, frac=0.7):
    assert pairs.sample_id.is_unique
    tr = set()
    for _, g in pairs.groupby(["source", "original_sentiment"]): tr |= set(g.sample(frac=frac, random_state=seed).sample_id)
    return pairs.assign(split=np.where(pairs.sample_id.isin(tr), "train", "test"))


def suffix_len(a, b):
    n = 0
    while n < min(len(a), len(b)) - 1 and a[-1 - n] == b[-1 - n]: n += 1
    return n


def margin(lp, y):  # lp: (3,) log-probs (+offsets), y: index of the true label
    o = torch.cat([lp[:y], lp[y + 1:]]); return lp[y] - torch.logsumexp(o, 0)


class Wrap:
    def __init__(self, name):
        self.tok = AutoTokenizer.from_pretrained(name); self.tok.padding_side = "left"
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        self.m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if LOCAL else torch.bfloat16,
                                                      device_map=None if LOCAL else {"": 0}).eval()
        for p in self.m.parameters(): p.requires_grad_(False)
        self.ids = [self.tok.encode(" " + w, add_special_tokens=False)[0] for w in LABELS]; assert len(set(self.ids)) == 3
        self.dev = next(self.m.parameters()).device; c = self.m.config
        self.layers = self.m.model.layers; self.L = len(self.layers); self.D = c.hidden_size
        self.H = c.num_attention_heads; self.hd = getattr(c, "head_dim", None) or self.D // self.H
        assert self.layers[0].self_attn.o_proj.in_features == self.H * self.hd
        a, b = (self.enc(render(self.tok, False, TRAIN_PROMPT, t)) for t in ("Alpha beta gamma", "Delta, epsilon?"))
        self.n_tmpl = suffix_len(a, b); print(f"  {self.L} layers, {self.H} heads x {self.hd}, template suffix {self.n_tmpl} tokens", flush=True)

    def enc(self, t): return self.tok(t, add_special_tokens=True)["input_ids"]

    def logits(self, texts):  # (B, V) at the last position; grad if enabled
        x = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=True).to(self.dev)
        return self.m(**x, logits_to_keep=1, use_cache=False).logits[:, -1].float()

    @torch.no_grad()
    def score(self, texts, bs=None):  # full-vocab log-probs of the 3 label tokens, as in every earlier run
        bs = bs or CFG["eval_bs"]; order = sorted(range(len(texts)), key=lambda i: len(texts[i])); out = np.zeros((len(texts), 3), np.float32)
        for k in range(0, len(order), bs):
            bi = order[k:k + bs]; out[bi] = torch.log_softmax(self.logits([texts[i] for i in bi]), -1)[:, self.ids].cpu().numpy()
        return out

    @torch.no_grad()
    def lm_nll(self, texts, bs=None):  # mean token NLL of plain formal text
        bs = bs or CFG["eval_bs"]; tot = cnt = 0.0
        for k in range(0, len(texts), bs):
            x = self.tok(texts[k:k + bs], return_tensors="pt", padding=True, add_special_tokens=True).to(self.dev)
            lp = torch.log_softmax(self.m(**x).logits[:, :-1].float(), -1)
            nll = -lp.gather(-1, x.input_ids[:, 1:, None])[..., 0]; mk = (x.attention_mask[:, 1:] * x.attention_mask[:, :-1]).float()
            tot += (nll * mk).sum().item(); cnt += mk.sum().item()
        return tot / cnt


# ---------------------------------------------------------------- evaluation
def evaluate(W, te, cal):
    rows = []
    for p in EVAL_PROMPTS:
        for v in ("original", "genz"):
            col = "original_sentence" if v == "original" else "genz_sentence"
            lp = W.score([render(W.tok, False, p, t) for t in te[col]])
            rows.append(pd.DataFrame(dict(set="test", prompt=p, sample_id=te.sample_id.values, version=v, label=te.original_sentiment.values,
                                          source=te.source.values, lp_positive=lp[:, 0], lp_negative=lp[:, 1], lp_neutral=lp[:, 2])))
        lp = W.score([render(W.tok, False, p, t) for t in cal.original_sentence])
        rows.append(pd.DataFrame(dict(set="cal", prompt=p, sample_id=cal.sentence_id.astype(str).values, version="original",
                                      label=cal.sentiment_label.values, source="calibration",
                                      lp_positive=lp[:, 0], lp_negative=lp[:, 1], lp_neutral=lp[:, 2])))
    return pd.concat(rows, ignore_index=True), W.lm_nll(list(te.original_sentence))


def predict(d, prompt):
    off, bacc = fit_offsets(d[(d.set == "cal") & (d.prompt == prompt)])
    x = d[(d.set == "test") & (d.prompt == prompt)].copy()
    x["pred"] = [LABELS[i] for i in (x[["lp_" + l for l in LABELS]].values + off).argmax(1)]; x["ok"] = x.pred == x.label
    return x.pivot(index="sample_id", columns="version", values="ok").astype(bool), x, off, bacc


# ---------------------------------------------------------------- why: attribution patching
def _hooks(W, store):
    hs = []
    for i, Ly in enumerate(W.layers):
        def pre(mod, args, i=i):
            store[("h", i)] = args[0]
            if args[0].requires_grad: args[0].retain_grad()
        def post(mod, args, out, i=i):
            store[("m", i)] = out
            if out.requires_grad: out.retain_grad()
        hs += [Ly.self_attn.o_proj.register_forward_pre_hook(pre), Ly.mlp.down_proj.register_forward_hook(post)]
    hs.append(W.m.get_input_embeddings().register_forward_hook(lambda mod, a, o: o.requires_grad_(True) if torch.is_grad_enabled() else o))
    return hs


def attribution(W, rows, off):
    store, A_h, A_m, gap, est = {}, np.zeros((len(rows), W.L, W.H)), np.zeros((len(rows), W.L)), [], []
    hs = _hooks(W, store); offt = torch.tensor(off, dtype=torch.float32, device=W.dev); t0 = time.time()
    try:
        for k, r in enumerate(rows.itertuples()):
            y = LABELS.index(r.original_sentiment)
            io = W.enc(render(W.tok, False, TRAIN_PROMPT, r.original_sentence)); ig = W.enc(render(W.tok, False, TRAIN_PROMPT, r.genz_sentence))
            n = suffix_len(io, ig)
            with torch.no_grad():
                lo = torch.log_softmax(W.m(input_ids=torch.tensor([io], device=W.dev), logits_to_keep=1).logits[0, -1].float(), -1)[W.ids] + offt
            ao = {c: v[0, -n:].detach().float() for c, v in store.items()}; store.clear()
            with torch.enable_grad():
                lg = torch.log_softmax(W.m(input_ids=torch.tensor([ig], device=W.dev), logits_to_keep=1).logits[0, -1].float(), -1)[W.ids] + offt
                mg = margin(lg, y); mg.backward()
            for (t, i), v in store.items():
                d = (ao[(t, i)] - v[0, -n:].detach().float()) * v.grad[0, -n:].float()
                if t == "h": A_h[k, i] = d.view(n, W.H, W.hd).sum((0, 2)).cpu().numpy()
                else: A_m[k, i] = d.sum().item()
            gap.append(margin(lo, y).item() - mg.item()); est.append(A_h[k].sum() + A_m[k].sum())
            store.clear(); W.m.zero_grad(set_to_none=True)
            if k % 50 == 0: print(f"  attribution {k}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    finally:
        for h in hs: h.remove()
    return A_h, A_m, np.array(gap), np.array(est)


def patch_run(W, r, comps, off):
    """Real activation patching original -> Gen Z at the aligned suffix positions for comps = {"heads": [(l,h)], "mlps": [l]}.
    Returns (original margin, Gen Z margin, patched margin, patched prediction correct)."""
    y = LABELS.index(r.original_sentiment); offt = torch.tensor(off, dtype=torch.float32, device=W.dev)
    io = W.enc(render(W.tok, False, TRAIN_PROMPT, r.original_sentence)); ig = W.enc(render(W.tok, False, TRAIN_PROMPT, r.genz_sentence))
    n = suffix_len(io, ig); hl = sorted({l for l, _ in comps["heads"]}); store = {}; hs = []
    run = lambda ids: torch.log_softmax(W.m(input_ids=torch.tensor([ids], device=W.dev), logits_to_keep=1).logits[0, -1].float(), -1)[W.ids] + offt
    with torch.no_grad():
        for l in hl: hs.append(W.layers[l].self_attn.o_proj.register_forward_pre_hook(lambda m, a, l=l: store.__setitem__(("h", l), a[0][0, -n:].clone())))
        for l in comps["mlps"]: hs.append(W.layers[l].mlp.down_proj.register_forward_hook(lambda m, a, o, l=l: store.__setitem__(("m", l), o[0, -n:].clone())))
        lo = run(io)
        for h in hs: h.remove()
        hs = []; lg = run(ig)
        for l in hl:
            sl = torch.zeros(W.H * W.hd, dtype=torch.bool, device=W.dev)
            for ll, h in comps["heads"]:
                if ll == l: sl[h * W.hd:(h + 1) * W.hd] = True
            def pre(m, a, l=l, sl=sl):
                x = a[0].clone(); x[0, -n:, sl] = store[("h", l)][:, sl]; return (x,) + tuple(a[1:])
            hs.append(W.layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
        for l in comps["mlps"]:
            def post(m, a, o, l=l):
                o = o.clone(); o[0, -n:] = store[("m", l)]; return o
            hs.append(W.layers[l].mlp.down_proj.register_forward_hook(post))
        try: lp = run(ig)
        finally:
            for h in hs: h.remove()
    return margin(lo, y).item(), margin(lg, y).item(), margin(lp, y).item(), int(lp.argmax().item()) == y


def random_comps(W, k_h, k_m, seed):
    g = np.random.default_rng(seed); hh = g.choice(W.L * W.H, k_h, replace=False)
    return {"heads": [(int(i // W.H), int(i % W.H)) for i in hh], "mlps": sorted(int(i) for i in g.choice(W.L, k_m, replace=False))}


# ---------------------------------------------------------------- repair modules
class LoRA(nn.Module):
    def __init__(self, base, r, mask=None):
        super().__init__(); self.base = base; dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=dev)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        self.register_buffer("mask", None if mask is None else mask.to(dev, torch.float32))
        self.n_params = r * (int(mask.sum()) if mask is not None else base.in_features) + base.out_features * r

    def forward(self, x):
        y = self.base(x); z = x.float() if self.mask is None else x.float() * self.mask
        return y + ((z @ self.A.t()) @ self.B.t()).to(y.dtype)


def attach_lora(W, spec, r):
    mods = []
    for l, hs in sorted(spec["heads"].items()):
        attn = W.layers[l].self_attn; base = attn.o_proj; mask = None
        if len(hs) < W.H:
            mask = torch.zeros(W.H * W.hd)
            for h in hs: mask[h * W.hd:(h + 1) * W.hd] = 1
        w = LoRA(base, r, mask); attn.o_proj = w; mods.append((attn, "o_proj", base, w))
    for l in spec["mlps"]:
        mlp = W.layers[l].mlp; base = mlp.down_proj; w = LoRA(base, r); mlp.down_proj = w; mods.append((mlp, "down_proj", base, w))
    return mods


def circuit_params(W, c, r):
    a, d = W.layers[0].self_attn.o_proj, W.layers[0].mlp.down_proj
    hl = {}
    for l, h in c["heads"]: hl[l] = hl.get(l, 0) + 1
    return sum(r * (n * W.hd) + a.out_features * r for n in hl.values()) + len(c["mlps"]) * r * (d.in_features + d.out_features)


def lora_params_per_rank_all(W):
    a, d = W.layers[0].self_attn.o_proj, W.layers[0].mlp.down_proj
    return W.L * (a.in_features + a.out_features + d.in_features + d.out_features)


class LoReFT(nn.Module):  # h + R^T (W h + b - R h), R with orthonormal rows
    def __init__(self, D, r, dev):
        super().__init__()
        self.R = nn.utils.parametrizations.orthogonal(nn.Linear(D, r, bias=False, device=dev)); self.Wl = nn.Linear(D, r, device=dev)
        self.n_params = 2 * D * r + r

    def forward(self, h):
        R = self.R.weight; return h + (self.Wl(h) - h @ R.t()) @ R


def attach_reft(W, layer, r):
    mod = LoReFT(W.D, r, W.dev); n = W.n_tmpl
    def hook(m, a, out):
        h = out[0] if isinstance(out, tuple) else out
        h = torch.cat([h[:, :-n], mod(h[:, -n:].float()).to(h.dtype)], 1)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return mod, W.layers[layer].register_forward_hook(hook)


def train(W, tr, q_orig, params, seed, lr, tag):
    torch.manual_seed(seed); g = np.random.default_rng(seed); bs = CFG["bs"]
    y_all = torch.tensor([LABELS.index(l) for l in tr.original_sentiment], device=W.dev); q_all = torch.tensor(q_orig, dtype=torch.float32, device=W.dev)
    to = [render(W.tok, False, TRAIN_PROMPT, t) for t in tr.original_sentence]; tg = [render(W.tok, False, TRAIN_PROMPT, t) for t in tr.genz_sentence]
    steps = math.ceil(len(tr) / bs) * CFG["epochs"]; warm = max(1, steps // 10)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    W.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); W.m.train()
    t0, step, hist = time.time(), 0, []
    try:
        for ep in range(CFG["epochs"]):
            perm = g.permutation(len(tr))
            for k in range(0, len(perm), bs):
                b = perm[k:k + bs]
                with torch.enable_grad():
                    l3 = W.logits([tg[i] for i in b] + [to[i] for i in b])[:, W.ids]; lg, lo = l3[:len(b)], l3[len(b):]
                    y, q = y_all[b], q_all[b]
                    loss = F.cross_entropy(lg, y) + F.cross_entropy(lo, y) + CFG["kl"] * F.kl_div(F.log_softmax(lg, -1), q, reduction="batchmean")
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
                hist.append(loss.item()); step += 1
                if step % 50 == 0 or step == steps: print(f"    {tag} step {step}/{steps} loss {np.mean(hist[-50:]):.3f} {time.time() - t0:.0f}s", flush=True)
    finally:
        W.m.gradient_checkpointing_disable(); W.m.eval()
    return dict(train_s=round(time.time() - t0), final_loss=float(np.mean(hist[-50:])), steps=steps)


# ---------------------------------------------------------------- summary
def summarize(OUT):
    files = sorted(OUT.glob("eval_*.csv"))
    if not any(f.name == "eval_base_s0.csv" for f in files): return
    meta = json.loads((OUT / "meta.json").read_text()) if (OUT / "meta.json").exists() else {}
    base = pd.read_csv(OUT / "eval_base_s0.csv"); bw, _, _, _ = predict(base, TRAIN_PROMPT)
    flips = bw.index[bw.original & ~bw.genz]; gr = bw.index[bw.genz]; orr = bw.index[bw.original]
    rows, per_pair = [], {}
    for f in files:
        meth, seed = f.stem[5:].rsplit("_s", 1); d = pd.read_csv(f); r = dict(method=meth, seed=int(seed))
        for p in EVAL_PROMPTS:
            w, x, off, bacc = predict(d, p); s = "" if p == TRAIN_PROMPT else "alt_"
            r[s + "orig"] = w.original.mean(); r[s + "genz"] = w.genz.mean(); r[s + "cost"] = 100 * (w.original.mean() - w.genz.mean())
            r[s + "cal_bacc"] = bacc
            if p == TRAIN_PROMPT:
                r["fixed"] = w.loc[flips, "genz"].mean(); r["broke_genz"] = 1 - w.loc[gr, "genz"].mean(); r["broke_orig"] = 1 - w.loc[orr, "original"].mean()
                for src, tag in (("DynaSent", "cost_dyn"), ("Amazon Reviews 2023", "cost_amz")):
                    ids = x[x.source == src].sample_id.unique(); r[tag] = 100 * (w.loc[ids].original.mean() - w.loc[ids].genz.mean())
                per_pair.setdefault(meth, []).append(w.genz.astype(float))
        r.update({k: v for k, v in meta.get(f"{meth}_s{seed}", {}).items() if k in ("params", "lm_nll", "train_s", "layer", "rank")})
        rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(OUT / "repair_summary.csv", index=False)
    cols = ["orig", "genz", "cost", "fixed", "broke_genz", "broke_orig", "alt_orig", "alt_genz", "alt_cost", "cal_bacc", "cost_dyn", "cost_amz", "lm_nll"]
    cols = [c for c in cols if c in R]
    order = [m for m in ["base"] + CFG["methods"] if m in set(R.method)]
    M = R.groupby("method")[cols].mean().loc[order]; S = R.groupby("method")[cols].std().loc[order]
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print("=" * 30, "PASTE FROM HERE", "=" * 30)
    print(f"\n######## {OUT.name}: repair on {len(bw)} held-out test pairs ({len(flips)} slang flips under the base model)")
    print("mean over seeds (n seeds:", R.groupby("method").size().loc[order].to_dict(), ")")
    print(M.round(3).to_string())
    if len(R.seed.unique()) > 1: print("sd over seeds:\n" + S.round(3).to_string())
    print("params:", R.groupby("method")["params"].first().loc[order].to_dict() if "params" in R else "-")
    g = np.random.default_rng(0)
    if "circuit" in per_pair:
        c = pd.concat(per_pair["circuit"], axis=1).mean(1)
        for o in [m for m in order if m != "circuit"]:
            oo = pd.concat(per_pair[o], axis=1).mean(1).loc[c.index]; dlt = (c - oo).values
            bt = dlt[g.integers(0, len(dlt), (5000, len(dlt)))].mean(1)
            print(f"Gen Z accuracy, circuit minus {o}: {100 * dlt.mean():+.1f} points [{100 * np.percentile(bt, 2.5):+.1f}, {100 * np.percentile(bt, 97.5):+.1f}]")
    print("=" * 30, "PASTE UNTIL HERE", "=" * 30)


# ---------------------------------------------------------------- main
def main_repair(pairs, cal, key, name):
    OUT = ROOT / "repair" / key; OUT.mkdir(parents=True, exist_ok=True); print("results ->", OUT, flush=True)
    P = make_split(pairs); P[["sample_id", "source", "original_sentiment", "split"]].to_csv(OUT / "split.csv", index=False)
    tr, te = P[P.split == "train"].reset_index(drop=True), P[P.split == "test"].reset_index(drop=True)
    print(f"train {len(tr)} / test {len(te)} pairs; test by source", te.source.value_counts().to_dict(), flush=True)
    mp = OUT / "meta.json"; meta = json.loads(mp.read_text()) if mp.exists() else {}
    save_meta = lambda: mp.write_text(json.dumps(meta, indent=1))
    t0 = time.time(); W = Wrap(name); print("loaded", key, flush=True)

    # base
    if not (OUT / "eval_base_s0.csv").exists():
        ev, nll = evaluate(W, te, cal); ev.to_csv(OUT / "eval_base_s0.csv", index=False); meta["base_s0"] = dict(params=0, lm_nll=nll); save_meta()
    base = pd.read_csv(OUT / "eval_base_s0.csv"); _, _, off, _ = predict(base, TRAIN_PROMPT); print("base offsets", off, flush=True)
    summarize(OUT)

    # base scores on train (selection of attribution pairs, KL targets)
    if not (OUT / "train_scores.csv").exists():
        so = W.score([render(W.tok, False, TRAIN_PROMPT, t) for t in tr.original_sentence])
        sg = W.score([render(W.tok, False, TRAIN_PROMPT, t) for t in tr.genz_sentence])
        pd.DataFrame(np.hstack([so, sg]), columns=[f"{v}_{l}" for v in ("o", "g") for l in LABELS]).assign(sample_id=tr.sample_id).to_csv(OUT / "train_scores.csv", index=False)
    ts = pd.read_csv(OUT / "train_scores.csv"); so = ts[[f"o_{l}" for l in LABELS]].values; sg = ts[[f"g_{l}" for l in LABELS]].values
    y = tr.original_sentiment.map(LABELS.index).values
    def mvec(s):
        s = s + off; t = s[np.arange(len(s)), y]; o = s.copy(); o[np.arange(len(s)), y] = -np.inf
        return t - np.log(np.exp(o - o.max(1, keepdims=True)).sum(1)) - o.max(1)
    mo, mg = mvec(so), mvec(sg); ok_o = (so + off).argmax(1) == y; ok_g = (sg + off).argmax(1) == y
    q_orig = torch.softmax(torch.tensor(so), -1).numpy()

    # why
    if not (OUT / "attribution.csv").exists():
        flip = np.where(ok_o & ~ok_g)[0]; hurt = np.setdiff1d(np.where(ok_o & (mg < mo))[0], flip)
        g = np.random.default_rng(0); k = max(0, CFG["n_attr"] - len(flip))
        idx = np.concatenate([flip, g.choice(hurt, min(k, len(hurt)), replace=False)]) if k else g.choice(flip, CFG["n_attr"], replace=False)
        print(f"attribution on {len(idx)} train pairs ({len(flip)} flips)", flush=True)
        A_h, A_m, gap, est = attribution(W, tr.iloc[idx], off); isf = np.isin(idx, flip)
        recs = [dict(kind="head", layer=l, head=h, attr=A_h[:, l, h].mean(), attr_flips=A_h[isf, l, h].mean() if isf.any() else np.nan) for l in range(W.L) for h in range(W.H)]
        recs += [dict(kind="mlp", layer=l, head=-1, attr=A_m[:, l].mean(), attr_flips=A_m[isf, l].mean() if isf.any() else np.nan) for l in range(W.L)]
        pd.DataFrame(recs).to_csv(OUT / "attribution.csv", index=False)
        meta["attribution"] = dict(n=int(len(idx)), n_flips=int(isf.sum()), corr_est_gap=float(np.corrcoef(est, gap)[0, 1]),
                                   mean_gap=float(gap.mean()), mean_est=float(est.mean())); save_meta()
    A = pd.read_csv(OUT / "attribution.csv")
    th = A[A.kind == "head"].nlargest(CFG["k_heads"], "attr"); tm = A[A.kind == "mlp"].nlargest(CFG["k_mlps"], "attr")
    circ = {"heads": [(int(r.layer), int(r.head)) for r in th.itertuples()], "mlps": sorted(int(l) for l in tm.layer)}
    per_layer = A.groupby(["layer", "kind"]).attr.sum().unstack().fillna(0)
    reft_layer = int((per_layer.clip(lower=0).sum(1)).idxmax())
    meta["circuit"] = dict(heads=circ["heads"], mlps=circ["mlps"], reft_layer=reft_layer); save_meta()

    # validation on held-out test flips: real patching
    if not (OUT / "patch_validation.csv").exists():
        bw, _, _, _ = predict(base, TRAIN_PROMPT); tf = te[te.sample_id.isin(bw.index[bw.original & ~bw.genz])]
        sets = {"circuit": circ, "circuit_heads_only": {"heads": circ["heads"], "mlps": []}, "circuit_mlps_only": {"heads": [], "mlps": circ["mlps"]}}
        for s in range(CFG["n_random_valid"]): sets[f"random{s}"] = random_comps(W, CFG["k_heads"], CFG["k_mlps"], 1000 + s)
        recs = []
        for nm, c in sets.items():
            for r in tf.itertuples():
                a, b, p, fx = patch_run(W, r, c, off); recs.append(dict(set=nm, sample_id=r.sample_id, m_orig=a, m_genz=b, m_patch=p, fixed=fx,
                                                                       recovery=(p - b) / (a - b) if a - b > 1e-6 else np.nan))
        pd.DataFrame(recs).to_csv(OUT / "patch_validation.csv", index=False)
    V = pd.read_csv(OUT / "patch_validation.csv"); V["grp"] = np.where(V.set.str.startswith("random"), "random (mean of draws)", V.set)
    print("=" * 30, "PASTE FROM HERE", "=" * 30)
    print(f"\n######## {key}: why - attribution patching on train pairs {meta['attribution']}")
    print(f"selected {len(circ['heads'])} heads of {W.L * W.H} and MLPs {circ['mlps']} of {W.L}; LoReFT layer {reft_layer}")
    print("top 15 components (mean attribution = margin recovered if patched; flips only):")
    print(A.nlargest(15, "attr")[["kind", "layer", "head", "attr", "attr_flips"]].round(3).to_string(index=False))
    print("attribution summed per layer (heads / MLP), every 2nd layer:")
    print(per_layer.iloc[::2].round(2).T.to_string())
    print("heads selected per layer:", pd.Series([l for l, _ in circ["heads"]]).value_counts().sort_index().to_dict())
    vv = V.groupby(["grp", "sample_id"]).agg(recovery=("recovery", "mean"), fixed=("fixed", "mean")).groupby("grp").agg(
        median_recovery=("recovery", "median"), fixed=("fixed", "mean"), n=("fixed", "size"))
    print("real patching original -> Gen Z on held-out test flips (circuit vs random sets of the same size):")
    print(vv.round(3).to_string())
    print("=" * 30, "PASTE UNTIL HERE", "=" * 30, flush=True)

    # repair
    per_rank_all = lora_params_per_rank_all(W)
    for seed in CFG["seeds"]:
        for meth in CFG["methods"]:
            tag = f"{meth}_s{seed}"; f = OUT / f"eval_{tag}.csv"
            if f.exists(): continue
            print(f"--- {tag}", flush=True); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            hooks, mods, info = [], [], {}
            if meth == "reft":
                mod, h = attach_reft(W, reft_layer, CFG["reft_rank"]); hooks.append(h); params = list(mod.parameters())
                info = dict(params=mod.n_params, layer=reft_layer, rank=CFG["reft_rank"]); lr = CFG["lr_reft"]
            else:
                if meth == "circuit": c = circ
                elif meth == "random": c = random_comps(W, CFG["k_heads"], CFG["k_mlps"], 2000 + seed)
                if meth in ("circuit", "random"):
                    spec = {"heads": {}, "mlps": c["mlps"]}
                    for l, hh in c["heads"]: spec["heads"].setdefault(l, []).append(hh)
                    r = CFG["rank"]
                else:
                    r = max(1, round(circuit_params(W, circ, CFG["rank"]) / per_rank_all))
                    spec = {"heads": {l: list(range(W.H)) for l in range(W.L)}, "mlps": list(range(W.L))}
                mods = attach_lora(W, spec, r); params = [p for *_, w in mods for p in (w.A, w.B)]
                info = dict(params=int(sum(w.n_params for *_, w in mods)), rank=r); lr = CFG["lr_lora"]
            try:
                info.update(train(W, tr, q_orig, params, seed, lr, tag))
                ev, nll = evaluate(W, te, cal); info["lm_nll"] = nll
            finally:
                for h in hooks: h.remove()
                for parent, nm, b, _ in mods: setattr(parent, nm, b)
                del params; gc.collect(); torch.cuda.empty_cache()
            ev.to_csv(f, index=False); meta[tag] = info; save_meta(); print(f"    {tag} {info}", flush=True)
        summarize(OUT)
    del W; gc.collect(); torch.cuda.empty_cache()
    print("DONE", key, round(time.time() - t0), "s", flush=True)
    return OUT
