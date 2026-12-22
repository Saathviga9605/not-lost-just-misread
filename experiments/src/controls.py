"""Two controls for the circuit and the repair. Run after robustness.py and repair.py (uses their functions), with the
repair run's meta.json, attribution.csv, split.csv and eval_base_s0.csv in ROOT/repair/<key>/.

A. Is the circuit specific to register, or just the model's ordinary sentiment readout?
   Formal contrasts: each training original is paired (seed 0) with a training original of a different label. Attribution
   patching is run exactly as for the register circuit, but from the source sentence into the other sentence, with the
   margin of the source label: which components carry *which sentiment* a formal sentence has. The top 32 heads and
   4 MLPs form the "sentiment set". We report
     - overlap with the register circuit (heads and MLPs in common, chance expectation, hypergeometric p) and the rank
       correlation of the two attribution scores over all components;
     - real patching on the held-out Gen Z flips with the register circuit, the sentiment set and 5 random sets;
     - real patching on 200 held-out formal contrasts with the register circuit, the sentiment set and 5 random sets
       (does the patch make the other sentence take the source label?).
   A register-specific circuit restores Gen Z flips far better than the sentiment set, and transfers formal sentiment
   far worse than it.
B. Does the repair need Gen Z data? Circuit LoRA and all-layer LoRA trained on the formal originals only (cross-entropy
   on the original, no Gen Z text, no KL term), same split, hyper-parameters, ranks and seeds as the repair run.
Resumable: every part writes its own file."""
from scipy.stats import hypergeom, spearmanr

N_CONTRAST_TEST = 8 if LOCAL else 200


def contrasts(df, seed):
    """Pair every row with a row of a different label (seed fixed); returns a frame in the column layout that
    attribution() and patch_run() expect: source -> original_sentence, other -> genz_sentence, source label."""
    g = np.random.default_rng(seed); rows = []
    for r in df.itertuples():
        pool = df[df.original_sentiment != r.original_sentiment]; o = pool.iloc[int(g.integers(len(pool)))]
        rows.append(dict(sample_id=f"{r.sample_id}>{o.sample_id}", original_sentence=r.original_sentence,
                         genz_sentence=o.original_sentence, original_sentiment=r.original_sentiment, other_label=o.original_sentiment))
    return pd.DataFrame(rows)


def train_formal(W, tr, params, seed, lr, tag):
    """As repair.train, but the loss is cross-entropy on the formal original only."""
    torch.manual_seed(seed); g = np.random.default_rng(seed); bs = CFG["bs"]
    y_all = torch.tensor([LABELS.index(l) for l in tr.original_sentiment], device=W.dev)
    to = [render(W.tok, False, TRAIN_PROMPT, t) for t in tr.original_sentence]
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
                    loss = F.cross_entropy(W.logits([to[i] for i in b])[:, W.ids], y_all[b]); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
                hist.append(loss.item()); step += 1
                if step % 50 == 0 or step == steps: print(f"    {tag} step {step}/{steps} loss {np.mean(hist[-50:]):.3f} {time.time() - t0:.0f}s", flush=True)
    finally:
        W.m.gradient_checkpointing_disable(); W.m.eval()
    return dict(train_s=round(time.time() - t0), final_loss=float(np.mean(hist[-50:])), steps=steps)


def top_set(A):
    th = A[A.kind == "head"].nlargest(CFG["k_heads"], "attr"); tm = A[A.kind == "mlp"].nlargest(CFG["k_mlps"], "attr")
    return {"heads": [(int(r.layer), int(r.head)) for r in th.itertuples()], "mlps": sorted(int(l) for l in tm.layer)}


def patch_sets(W, rows, sets, off, f):
    if f.exists(): return pd.read_csv(f)
    recs = []
    for nm, c in sets.items():
        for r in rows.itertuples():
            a, b, p, fx = patch_run(W, r, c, off)
            recs.append(dict(set=nm, sample_id=r.sample_id, m_src=a, m_tgt=b, m_patch=p, hit=fx, recovery=(p - b) / (a - b) if a - b > 1e-6 else np.nan))
    d = pd.DataFrame(recs); d.to_csv(f, index=False); return d


def controls_summary(OUT, key):
    meta = json.loads((OUT / "meta.json").read_text()); c = meta["controls"]
    print("=" * 30, "PASTE FROM HERE", "=" * 30)
    print(f"\n######## {key}: A. register circuit vs formal sentiment set")
    print(f"formal-contrast attribution on {c['n']} train contrasts: corr(estimate, gap) {c['corr_est_gap']:.2f}")
    print(f"overlap: heads {c['heads_common']}/{CFG['k_heads']} (chance {c['heads_chance']:.2f}, p {c['heads_p']:.1e}); "
          f"MLPs {c['mlps_common']}/{CFG['k_mlps']} (chance {c['mlps_chance']:.2f}); register MLPs {c['register_mlps']}, sentiment MLPs {c['sentiment_mlps']}")
    print(f"rank correlation of head attributions (register vs sentiment) {c['spearman_heads']:.2f}; MLPs {c['spearman_mlps']:.2f}")
    for nm, lab in (("patch_genz_flips.csv", "held-out Gen Z flips: share restored (formal -> Gen Z)"),
                    ("patch_formal_contrasts.csv", "held-out formal contrasts: share taking the source label")):
        d = pd.read_csv(OUT / nm); d["grp"] = np.where(d.set.str.startswith("random"), "random (mean of 5)", d.set)
        t = d.groupby(["grp", "sample_id"]).agg(hit=("hit", "mean"), rec=("recovery", "mean")).groupby("grp").agg(
            share=("hit", "mean"), median_recovery=("rec", "median"), n=("hit", "size"))
        print(lab + ":\n" + t.round(3).to_string())
    print(f"\n######## {key}: B. repair trained on formal originals only (no Gen Z text)")
    base = pd.read_csv(OUT / "eval_base_s0.csv"); bw, _, _, _ = predict(base, TRAIN_PROMPT)
    flips = bw.index[bw.original & ~bw.genz]; gr = bw.index[bw.genz]; rows = []
    for f in [OUT / "eval_base_s0.csv"] + sorted(OUT.glob("eval_formalonly_*.csv")):
        w, _, _, bacc = predict(pd.read_csv(f), TRAIN_PROMPT); wa, _, _, _ = predict(pd.read_csv(f), "fewshot6_alt")
        rows.append(dict(run=f.stem[5:], orig=w.original.mean(), genz=w.genz.mean(), cost=100 * (w.original.mean() - w.genz.mean()),
                         fixed=w.loc[flips, "genz"].mean(), broke_genz=1 - w.loc[gr, "genz"].mean(),
                         alt_cost=100 * (wa.original.mean() - wa.genz.mean()), cal_bacc=bacc, lm_nll=meta.get(f.stem[5:], {}).get("lm_nll", np.nan)))
    R = pd.DataFrame(rows); R["method"] = R.run.str.replace(r"_s\d+$", "", regex=True)
    print(R.groupby("method", sort=False)[["orig", "genz", "cost", "fixed", "broke_genz", "alt_cost", "cal_bacc", "lm_nll"]].mean().round(3).to_string())
    print("sd over seeds:\n" + R.groupby("method", sort=False)[["genz", "cost"]].std().round(3).to_string())
    print("=" * 30, "PASTE UNTIL HERE", "=" * 30, flush=True)


def main_controls(pairs, cal, key, name):
    OUT = ROOT / "repair" / key; meta = json.loads((OUT / "meta.json").read_text()); save = lambda: (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    P = make_split(pairs); old = pd.read_csv(OUT / "split.csv")
    assert (P.set_index("sample_id").loc[old.sample_id].split.values == old.split.values).all(), "split differs from the repair run"
    tr, te = P[P.split == "train"].reset_index(drop=True), P[P.split == "test"].reset_index(drop=True)
    base = pd.read_csv(OUT / "eval_base_s0.csv"); bw, _, off, _ = predict(base, TRAIN_PROMPT)
    reg = {"heads": [tuple(h) for h in meta["circuit"]["heads"]], "mlps": meta["circuit"]["mlps"]}
    t0 = time.time(); W = Wrap(name); print("loaded", key, "offsets", off, flush=True)

    # A. formal sentiment attribution
    fa = OUT / "attribution_formal.csv"
    if not fa.exists():
        C = contrasts(tr, 0); C = C.sample(min(CFG["n_attr"], len(C)), random_state=0).reset_index(drop=True)
        A_h, A_m, gap, est = attribution(W, C, off)
        recs = [dict(kind="head", layer=l, head=h, attr=A_h[:, l, h].mean()) for l in range(W.L) for h in range(W.H)]
        recs += [dict(kind="mlp", layer=l, head=-1, attr=A_m[:, l].mean()) for l in range(W.L)]
        pd.DataFrame(recs).to_csv(fa, index=False); meta["controls_attr"] = dict(n=len(C), corr_est_gap=float(np.corrcoef(est, gap)[0, 1])); save()
    Af, Ar = pd.read_csv(fa), pd.read_csv(OUT / "attribution.csv"); sen = top_set(Af)
    hc = len(set(reg["heads"]) & set(sen["heads"])); mc = len(set(reg["mlps"]) & set(sen["mlps"])); NH = W.L * W.H
    m = Ar.merge(Af, on=["kind", "layer", "head"], suffixes=("_reg", "_sen"))
    meta["controls"] = dict(meta.get("controls_attr", {}), heads_common=hc, mlps_common=mc,
                            heads_chance=CFG["k_heads"] ** 2 / NH, mlps_chance=CFG["k_mlps"] ** 2 / W.L,
                            heads_p=float(hypergeom.sf(hc - 1, NH, CFG["k_heads"], CFG["k_heads"])),
                            register_mlps=reg["mlps"], sentiment_mlps=sen["mlps"], sentiment_heads=sen["heads"],
                            spearman_heads=float(spearmanr(m[m.kind == "head"].attr_reg, m[m.kind == "head"].attr_sen)[0]),
                            spearman_mlps=float(spearmanr(m[m.kind == "mlp"].attr_reg, m[m.kind == "mlp"].attr_sen)[0])); save()
    sets = {"register circuit": reg, "sentiment set": sen}
    for s in range(CFG["n_random_valid"]): sets[f"random{s}"] = random_comps(W, CFG["k_heads"], CFG["k_mlps"], 1000 + s)
    tf = te[te.sample_id.isin(bw.index[bw.original & ~bw.genz])]
    patch_sets(W, tf, sets, off, OUT / "patch_genz_flips.csv")
    # held-out formal contrasts that the frozen model gets right on both sentences
    ok = set(bw.index[bw.original]); Ct = contrasts(te[te.sample_id.isin(ok)].reset_index(drop=True), 1)
    Ct = Ct[Ct.sample_id.str.split(">").str[1].isin(ok)].sample(N_CONTRAST_TEST, random_state=0)
    patch_sets(W, Ct, sets, off, OUT / "patch_formal_contrasts.csv")
    print(f"A done {time.time() - t0:.0f}s", flush=True)

    # B. formal-only repair
    per_rank_all = lora_params_per_rank_all(W)
    for seed in CFG["seeds"]:
        for meth in ("circuit", "all"):
            tag = f"formalonly_{meth}_s{seed}"; f = OUT / f"eval_{tag}.csv"
            if f.exists(): continue
            print(f"--- {tag}", flush=True); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if meth == "circuit":
                spec = {"heads": {}, "mlps": reg["mlps"]}
                for l, hh in reg["heads"]: spec["heads"].setdefault(l, []).append(hh)
                r = CFG["rank"]
            else:
                r = max(1, round(circuit_params(W, reg, CFG["rank"]) / per_rank_all))
                spec = {"heads": {l: list(range(W.H)) for l in range(W.L)}, "mlps": list(range(W.L))}
            mods = attach_lora(W, spec, r); params = [p for *_, w in mods for p in (w.A, w.B)]
            info = dict(params=int(sum(w.n_params for *_, w in mods)), rank=r)
            try:
                info.update(train_formal(W, tr, params, seed, CFG["lr_lora"], tag)); ev, nll = evaluate(W, te, cal); info["lm_nll"] = nll
            finally:
                for parent, nm, b, _ in mods: setattr(parent, nm, b)
                del params; gc.collect(); torch.cuda.empty_cache()
            ev.to_csv(f, index=False); meta[tag] = info; save(); print(f"    {tag} {info}", flush=True)
    del W; gc.collect(); torch.cuda.empty_cache()
    controls_summary(OUT, key); print("DONE", key, round(time.time() - t0), "s", flush=True)
    return OUT
