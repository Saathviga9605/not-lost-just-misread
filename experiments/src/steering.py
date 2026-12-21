"""Steering Gen Z -> formal, and 'sentiment is not lost in translation'. Reuses Runner, LABELS, OFFSETS, MODELS, fit_probe, probe_proba
from mechanism.py (executed before this). 5-fold cross-validation over pairs (seed 0): vectors and probes come from training folds only.
 1. Register direction per layer: mean over training pairs of [mean review-token residual(original) - same for Gen Z], averaged per label then
    across labels (label-balanced, so it carries register, not sentiment).
 2. Steering: add alpha * direction to every review token of the held-out Gen Z run at one layer. Same with a random direction of equal norm.
    The same steering is also applied to the originals (should not hurt them).
 3. Gen Z probe: 3-class probe on mean-pooled Gen Z review representations (training folds), applied to held-out Gen Z sentences.
    If it reads the right label where the model's answer is wrong, the sentiment is present but not used."""
FRACS = [0.2, 0.3, 0.4, 0.5, 0.6]
ALPHAS = [0.5, 1.0, 2.0]


def forward_add(R, ids, adds):
    """adds: list (len B) of None or (L, positions, vector[d]). Adds the vector to the layer-L output at the positions, per row."""
    hooks = []
    def post(L):
        def f(mod, inp, o):
            h = o[0] if isinstance(o, tuple) else o
            for bi, a in enumerate(adds):
                if a and a[0] == L: h[bi, a[1]] += a[2].to(h.device, h.dtype)
        return f
    for L in sorted({a[0] for a in adds if a}): hooks.append(R.layers[L].register_forward_hook(post(L)))
    try:
        lg = R.m(input_ids=ids.repeat(len(adds), 1).to(R.dev), logits_to_keep=1).logits[:, -1].float().cpu()
    finally:
        for h in hooks: h.remove()
    return torch.log_softmax(lg, -1)[:, R.ids] + R.off


def run_steer(key, name, pairs, tag=""):
    out = OUT / f"steer{tag}_{key}.csv"
    if (OUT / f"DONE_steer{tag}_{key}").exists(): print("already done:", key, tag); return
    t0 = time.time(); R = Runner(name, OFFSETS[key]); NL = R.NL; print("loaded", key, flush=True)
    layers = sorted({int(round(f * (NL - 1))) for f in FRACS})
    # 1. mean review residual per layer for every pair, both versions
    reps = {v: np.zeros((len(pairs), NL, R.m.config.hidden_size), np.float32) for v in ("original", "genz")}
    encs = {}
    for i, r in enumerate(pairs.itertuples()):
        for v, t in (("original", r.original_sentence), ("genz", r.genz_sentence)):
            e = R.enc(t); _, c = R.forward(e["ids"], capture=e["rev"]); encs[i, v] = e
            for L in range(NL): reps[v][i, L] = c[L].mean(0).numpy()
        if i % 200 == 0: print(f"  reps {i}/{len(pairs)} {time.time() - t0:.0f}s", flush=True)
    y = pairs.original_sentiment.map(LABELS.index).values
    folds = np.array_split(np.random.default_rng(0).permutation(len(pairs)), 5); rows = []
    rg = torch.Generator().manual_seed(0)
    for fi, te in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(pairs)), te)
        diff = reps["original"][tr] - reps["genz"][tr]                                   # [n, NL, d]
        vec = torch.as_tensor(np.mean([diff[y[tr] == k].mean(0) for k in range(3)], 0))  # label-balanced, [NL, d]
        rnd = {L: (lambda u: u / u.norm() * vec[L].norm())(torch.randn(vec.shape[1], generator=rg)) for L in layers}
        probe = {L: fit_probe(reps["genz"][tr][:, [L]], y[tr]) for L in layers}         # Gen Z probe, per steering layer
        conds = [("none", None, 0.0)] + [(f"steer", L, a) for L in layers for a in ALPHAS] + [(f"random", L, a) for L in layers for a in (1.0, 2.0)]
        for i in te:
            for v in ("genz", "original"):
                e = encs[i, v]
                adds = [None if L is None else (L, e["rev"], a * (vec[L] if kind == "steer" else rnd[L])) for kind, L, a in conds]
                adj = forward_add(R, e["ids"], adds); mm = R.margin(adj, y[i])
                for (kind, L, a), m_, p in zip(conds, mm, adj.argmax(1).tolist()):
                    rows.append(dict(model=key, fold=fi, sample_id=pairs.sample_id.iloc[i], source=pairs.source.iloc[i], label=LABELS[y[i]],
                                     auth_level=pairs.auth_level.iloc[i], version=v, kind=kind, layer=-1 if L is None else L,
                                     depth=np.nan if L is None else round(L / (NL - 1), 2), alpha=a, margin=float(m_), pred=LABELS[p]))
            for L in layers:
                pt = probe_proba(probe[L], 0, torch.as_tensor(reps["genz"][i, L]))
                rows.append(dict(model=key, fold=fi, sample_id=pairs.sample_id.iloc[i], source=pairs.source.iloc[i], label=LABELS[y[i]],
                                 auth_level=pairs.auth_level.iloc[i], version="genz", kind="genz_probe", layer=L, depth=round(L / (NL - 1), 2),
                                 alpha=np.nan, margin=float(pt[y[i]]), pred=LABELS[int(pt.argmax())]))
        print(f"  fold {fi + 1}/5 done {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    (OUT / f"DONE_steer{tag}_{key}").write_text("ok"); print("DONE", key, round(time.time() - t0), "s", flush=True)
    del R, reps; gc.collect(); torch.cuda.empty_cache()


def steer_summary(tag=""):
    print("=" * 30, "PASTE FROM HERE", "=" * 30)
    for key, _ in MODELS:
        f = OUT / f"steer{tag}_{key}.csv"
        if not f.exists(): continue
        d = pd.read_csv(f); d["ok"] = d.pred == d.label
        st = d[d.kind != "genz_probe"]
        base = st[st.kind == "none"].pivot_table(index="sample_id", columns="version", values="ok")
        print(f"\n######## {key}  baseline: original {base.original.mean():.3f}  genz {base.genz.mean():.3f}")
        t = st[st.kind != "none"].pivot_table(index=["kind", "depth"], columns=["version", "alpha"], values="ok").round(3)
        print("accuracy with steering (rows: direction, layer depth; cols: version, alpha):\n" + t.to_string())
        flips = base.index[(base.original == 1) & (base.genz == 0)]
        fx = st[(st.version == "genz") & st.sample_id.isin(flips) & (st.kind != "none")].pivot_table(index=["kind", "depth"], columns="alpha", values="ok").round(2)
        print(f"fraction of the {len(flips)} slang errors fixed:\n" + fx.to_string())
        gp = d[d.kind == "genz_probe"]
        gq = gp.assign(flip=gp.sample_id.isin(flips)).pivot_table(index="depth", columns="flip", values="ok").round(3)
        gq.columns = ["probe acc: Gen Z read right by model" if not c else "probe acc: slang errors" for c in gq.columns]
        print("Gen Z probe (held-out) accuracy by depth:\n" + gq.to_string())
        for src, g in st[(st.kind == "none")].groupby("source"):
            b = g.pivot_table(index="sample_id", columns="version", values="ok"); print(f"  {src}: original {b.original.mean():.3f} genz {b.genz.mean():.3f}")
    print("=" * 30, "PASTE UNTIL HERE", "=" * 30)


def main_steer(pairs, tag=""):
    for key, name in MODELS:
        try: run_steer(key, name, pairs, tag)
        except AssertionError: raise
        except Exception as e: print("FAILED", key, repr(e)[:400], flush=True); gc.collect(); torch.cuda.empty_cache()
    steer_summary(tag)
