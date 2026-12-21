"""Necessity and preservation tests for the circuit found in the repair run. Run after robustness.py and repair.py.

Same 70/30 split (seed 0) and the same circuit (32 heads + 4 MLPs, copied from the repair run's meta.json), held-out test
pairs only, training prompt, offsets refitted on the calibration set. Every condition is compared with 5 random component
sets of the same size (seeds 1000-1004, as in the repair run's validation).
  noise_flips   : Gen Z -> original patching at the circuit on test flips (original right, Gen Z wrong). Necessity: does
                  inserting the Gen Z activations at only these components break the original prediction?
  noise_ctrl    : the same on pairs both versions get right (subsample of 200). Does it break formal predictions in general?
  denoise_ctrl  : original -> Gen Z patching on those control pairs. Preservation: are correct Gen Z predictions kept?
  mean_orig     : mean ablation (activation at the last n_tmpl prompt positions set to its mean over test originals) of the
                  component set, on all test originals. Is the circuit needed for the task itself?
Resumable: one csv per condition."""

CIRCUITS = {
    "qwen3-8b-base": {"heads": [[19, 31], [21, 19], [22, 5], [23, 26], [27, 8], [19, 10], [24, 29], [23, 25], [23, 0], [29, 11], [22, 10], [26, 24], [20, 8], [28, 0], [23, 2], [30, 7], [27, 19], [25, 13], [26, 27], [30, 5], [19, 28], [29, 14], [21, 4], [20, 15], [35, 26], [23, 3], [33, 31], [28, 28], [21, 11], [24, 30], [19, 3], [22, 15]], "mlps": [22, 23, 27, 28]},
    "deepseek-7b-base": {"heads": [[16, 8], [14, 8], [11, 2], [19, 12], [16, 31], [19, 31], [15, 7], [10, 16], [15, 28], [14, 22], [16, 21], [11, 22], [14, 20], [22, 9], [15, 11], [18, 28], [20, 8], [17, 23], [8, 5], [12, 1], [15, 16], [8, 9], [17, 31], [19, 29], [14, 23], [14, 7], [9, 24], [16, 16], [13, 30], [16, 12], [24, 2], [17, 6]], "mlps": [13, 17, 19, 20]},
}
N_CTRL = 8 if LOCAL else 200


def _masks(W, comps):
    m = {}
    for l, h in comps["heads"]:
        m.setdefault(l, torch.zeros(W.H * W.hd, dtype=torch.bool, device=W.dev))[h * W.hd:(h + 1) * W.hd] = True
    return m


def run_patched(W, ids, comps, off, repl=None, record=False, n=None):
    """One forward pass. record=True returns the activations of comps at the last n positions; repl replaces them."""
    offt = torch.tensor(off, dtype=torch.float32, device=W.dev); hm = _masks(W, comps); store, hs = {}, []
    for l, sl in hm.items():
        def pre(m, a, l=l, sl=sl):
            if record: store[("h", l)] = a[0][0, -n:].clone(); return None
            x = a[0].clone(); x[0, -n:, sl] = repl[("h", l)][:, sl].to(x.dtype); return (x,) + tuple(a[1:])
        hs.append(W.layers[l].self_attn.o_proj.register_forward_pre_hook(pre))
    for l in comps["mlps"]:
        def post(m, a, o, l=l):
            if record: store[("m", l)] = o[0, -n:].clone(); return None
            o = o.clone(); o[0, -n:] = repl[("m", l)].to(o.dtype); return o
        hs.append(W.layers[l].mlp.down_proj.register_forward_hook(post))
    try:
        with torch.no_grad():
            lp = torch.log_softmax(W.m(input_ids=torch.tensor([ids], device=W.dev), logits_to_keep=1).logits[0, -1].float(), -1)[W.ids] + offt
    finally:
        for h in hs: h.remove()
    return store if record else lp


def mean_acts(W, texts):
    n = W.n_tmpl; S = {}; hs = []
    for l in range(W.L):
        hs.append(W.layers[l].self_attn.o_proj.register_forward_pre_hook(
            lambda m, a, l=l: S.__setitem__(("h", l), S.get(("h", l), 0) + a[0][0, -n:].float())))
        hs.append(W.layers[l].mlp.down_proj.register_forward_hook(
            lambda m, a, o, l=l: S.__setitem__(("m", l), S.get(("m", l), 0) + o[0, -n:].float())))
    try:
        with torch.no_grad():
            for t in texts: W.m(input_ids=torch.tensor([W.enc(t)], device=W.dev), logits_to_keep=1)
    finally:
        for h in hs: h.remove()
    return {k: v / len(texts) for k, v in S.items()}


def main_ablation(pairs, cal, key, name):
    OUT = ROOT / "ablation" / key; OUT.mkdir(parents=True, exist_ok=True); print("results ->", OUT, flush=True)
    P = make_split(pairs); te = P[P.split == "test"].reset_index(drop=True)
    t0 = time.time(); W = Wrap(name)
    circ = CIRCUITS[key] if not LOCAL else random_comps(W, CFG["k_heads"], CFG["k_mlps"], 7)
    circ = {"heads": [tuple(x) for x in circ["heads"]], "mlps": list(circ["mlps"])}
    sets = {"circuit": circ}
    for s in range(5): sets[f"random{s}"] = random_comps(W, len(circ["heads"]), len(circ["mlps"]), 1000 + s)

    lp = W.score([render(W.tok, False, TRAIN_PROMPT, t) for t in cal.original_sentence])
    cd = pd.DataFrame(dict(label=cal.sentiment_label.values, lp_positive=lp[:, 0], lp_negative=lp[:, 1], lp_neutral=lp[:, 2]))
    off, bacc = fit_offsets(cd); print("offsets", off, "cal bacc", round(bacc, 3), flush=True)
    ro = [render(W.tok, False, TRAIN_PROMPT, t) for t in te.original_sentence]; rg = [render(W.tok, False, TRAIN_PROMPT, t) for t in te.genz_sentence]
    y = te.original_sentiment.map(LABELS.index).values
    ok_o = (W.score(ro) + off).argmax(1) == y; ok_g = (W.score(rg) + off).argmax(1) == y
    flips = np.where(ok_o & ~ok_g)[0]; both = np.where(ok_o & ok_g)[0]
    ctrl = np.random.default_rng(0).choice(both, min(N_CTRL, len(both)), replace=False)
    print(f"test: {len(flips)} flips, {len(both)} both-correct ({len(ctrl)} used as controls)", flush=True)

    def patch_cond(fn, idx, src, tgt):
        if (OUT / fn).exists(): return
        recs = []
        for nm, c in sets.items():
            for i in idx:
                si, ti = W.enc(src[i]), W.enc(tgt[i]); n = suffix_len(si, ti)
                rep = run_patched(W, si, c, off, record=True, n=n)
                clean = run_patched(W, ti, {"heads": [], "mlps": []}, off, n=n); pt = run_patched(W, ti, c, off, repl=rep, n=n)
                ms = margin(run_patched(W, si, {"heads": [], "mlps": []}, off, n=n), y[i]).item()
                mc, mp = margin(clean, y[i]).item(), margin(pt, y[i]).item()
                recs.append(dict(set=nm, sample_id=te.sample_id[i], m_src=ms, m_clean=mc, m_patch=mp,
                                 ok_clean=int(clean.argmax()) == y[i], ok_patch=int(pt.argmax()) == y[i],
                                 moved=(mc - mp) / (mc - ms) if abs(mc - ms) > 1e-6 else np.nan))
            print(f"  {fn} {nm} {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(recs).to_csv(OUT / fn, index=False)

    patch_cond("noise_flips.csv", flips, rg, ro)     # Gen Z activations into the original run
    patch_cond("noise_ctrl.csv", ctrl, rg, ro)
    patch_cond("denoise_ctrl.csv", ctrl, ro, rg)     # original activations into the Gen Z run

    if not (OUT / "mean_orig.csv").exists():
        M = mean_acts(W, ro); n = W.n_tmpl; recs = []
        for nm, c in sets.items():
            for i in range(len(te)):
                lp = run_patched(W, W.enc(ro[i]), c, off, repl=M, n=n)
                recs.append(dict(set=nm, sample_id=te.sample_id[i], ok_clean=bool(ok_o[i]), ok_patch=int(lp.argmax()) == y[i]))
            print(f"  mean_orig {nm} {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(recs).to_csv(OUT / "mean_orig.csv", index=False)

    print("=" * 30, "PASTE FROM HERE", "=" * 30)
    print(f"\n######## {key}: necessity / preservation on held-out test pairs (circuit vs 5 random sets of the same size)")
    for fn, what in [("noise_flips.csv", "Gen Z->original at the component set, on flips: share of ORIGINAL predictions broken; 'moved' = share of the margin gap moved"),
                     ("noise_ctrl.csv", "Gen Z->original on both-correct pairs: share of original predictions broken"),
                     ("denoise_ctrl.csv", "original->Gen Z on both-correct pairs: share of Gen Z predictions still correct"),
                     ("mean_orig.csv", "mean ablation on all test originals: accuracy (clean vs ablated)")]:
        D = pd.read_csv(OUT / fn); D["grp"] = np.where(D.set.str.startswith("random"), "random", D.set)
        print("\n" + what)
        g = D.groupby("grp")
        if fn == "mean_orig.csv": print(g.agg(clean_acc=("ok_clean", "mean"), ablated_acc=("ok_patch", "mean"), n=("ok_patch", "size")).round(3).to_string())
        elif fn == "denoise_ctrl.csv": print(g.agg(kept=("ok_patch", "mean"), n=("ok_patch", "size")).round(3).to_string())
        else: print(g.agg(broken=("ok_patch", lambda s: 1 - s.mean()), median_moved=("moved", "median"), n=("ok_patch", "size")).round(3).to_string())
        if fn != "mean_orig.csv" or True:
            r = D[D.set.str.startswith("random")].groupby("set").ok_patch.mean().round(3).to_dict(); print("per random draw (correct share):", r)
    print("=" * 30, "PASTE UNTIL HERE", "=" * 30, flush=True)
    del W; gc.collect(); torch.cuda.empty_cache()
    print("DONE", key, round(time.time() - t0), "s", flush=True)
    return OUT
