"""Objective-matched repair control. Run after robustness.py and repair.py (uses their functions), with the repair run's
meta.json, split.csv, eval_base_s0.csv and eval_{circuit,all}_s*.csv and the controls run's eval_formalonly_*.csv in
ROOT/repair/<key>/.

The formal-only runs of notebook 07 differ from the paired repair runs in two ways: they see no Gen Z text, and their
loss has no KL term (the KL term pulls the Gen Z prediction toward the frozen model's prediction on the original, so it
only exists when Gen Z text is present). Here circuit and all-layer LoRA are trained on both versions with the KL term
removed (cross-entropy on the Gen Z text + cross-entropy on the original), same split, ranks, learning rate, steps and
seeds as the repair run. Paired-without-KL vs formal-only then differs only in the Gen Z data; paired-with-KL vs
paired-without-KL isolates the KL term.
Resumable: every (method, seed) result is its own file."""

KL_METHODS = ("circuit", "all")


def _seedmean(OUT, pattern, seeds):
    fs = [OUT / pattern.format(s=s) for s in seeds]; fs = [f for f in fs if f.exists()]
    if not fs: return None
    return sum(predict(pd.read_csv(f), TRAIN_PROMPT)[0].astype(float) for f in fs) / len(fs), len(fs)


def kl_matched_summary(OUT, key):
    base = predict(pd.read_csv(OUT / "eval_base_s0.csv"), TRAIN_PROMPT)[0].astype(float)
    flips = base.index[(base.original == 1) & (base.genz == 0)]; right = base.index[base.genz == 1]
    g = np.random.default_rng(0)
    def boot(d):
        d = d.values; b = d[g.integers(0, len(d), (5000, len(d)))].mean(1)
        return f"{100 * d.mean():+.1f} [{100 * np.percentile(b, 2.5):+.1f}, {100 * np.percentile(b, 97.5):+.1f}]"
    print("=" * 30, "PASTE FROM HERE", "=" * 30)
    print(f"\n######## {key}: objective-matched repair control (692 test pairs, mean over seeds, calibrated, training prompt)")
    print(f"frozen: orig {base.original.mean():.3f} genz {base.genz.mean():.3f} cost {100 * (base.original.mean() - base.genz.mean()):.1f}")
    for meth in KL_METHODS:
        runs = {"paired + KL (repair run)": f"eval_{meth}_s{{s}}.csv", "paired, no KL": f"eval_pairednokl_{meth}_s{{s}}.csv",
                "formal only (no KL)": f"eval_formalonly_{meth}_s{{s}}.csv"}
        W = {}
        for nm, pat in runs.items():
            r = _seedmean(OUT, pat, CFG["seeds"])
            if r is None: print(f"  {meth:7s} {nm:26s} missing"); continue
            w, n = r; W[nm] = w
            print(f"  {meth:7s} {nm:26s} seeds {n}  orig {w.original.mean():.3f}  genz {w.genz.mean():.3f}  cost {100 * (w.original.mean() - w.genz.mean()):.1f}"
                  f"  repaired {w.loc[w.index.intersection(flips), 'genz'].mean():.2f}  broken {1 - w.loc[w.index.intersection(right), 'genz'].mean():.3f}")
        cost = lambda w: w.original - w.genz
        common = base.index
        for w in W.values(): common = common.intersection(w.index)
        W = {k: w.loc[common] for k, w in W.items()}
        for a, b, what in (("paired, no KL", "formal only (no KL)", "effect of Gen Z data, objective matched"),
                           ("paired + KL (repair run)", "paired, no KL", "effect of the KL term")):
            if a in W and b in W:
                print(f"  {meth:7s} {what}: Gen Z acc {boot(W[a].genz - W[b].genz)}; orig acc {boot(W[a].original - W[b].original)};"
                      f" cost {boot(cost(W[a]) - cost(W[b]))}  ({a} minus {b})")
    print("=" * 30, "PASTE UNTIL HERE", "=" * 30, flush=True)


def main_kl_matched(pairs, cal, key, name):
    OUT = ROOT / "repair" / key; meta = json.loads((OUT / "meta.json").read_text()); save = lambda: (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    P = make_split(pairs); old = pd.read_csv(OUT / "split.csv")
    assert (P.set_index("sample_id").loc[old.sample_id].split.values == old.split.values).all(), "split differs from the repair run"
    tr, te = P[P.split == "train"].reset_index(drop=True), P[P.split == "test"].reset_index(drop=True)
    if LOCAL: tr, te = (d.groupby("original_sentiment").sample(3, random_state=0).reset_index(drop=True) for d in (tr, te))
    reg = {"heads": [tuple(h) for h in meta["circuit"]["heads"]], "mlps": meta["circuit"]["mlps"]}
    todo = [(s, m) for s in CFG["seeds"] for m in KL_METHODS if not (OUT / f"eval_pairednokl_{m}_s{s}.csv").exists()]
    t0 = time.time()
    if todo:
        W = Wrap(name); print("loaded", key, flush=True); per_rank_all = lora_params_per_rank_all(W)
        q_dummy = np.full((len(tr), 3), 1 / 3)  # unused: the KL weight is 0
        kl_saved = CFG["kl"]; CFG["kl"] = 0.0
        try:
            for seed, meth in todo:
                tag = f"pairednokl_{meth}_s{seed}"; f = OUT / f"eval_{tag}.csv"
                print(f"--- {tag}", flush=True); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                if meth == "circuit":
                    spec = {"heads": {}, "mlps": reg["mlps"]}
                    for l, hh in reg["heads"]: spec["heads"].setdefault(l, []).append(hh)
                    r = CFG["rank"]
                else:
                    r = max(1, round(circuit_params(W, reg, CFG["rank"]) / per_rank_all))
                    spec = {"heads": {l: list(range(W.H)) for l in range(W.L)}, "mlps": list(range(W.L))}
                mods = attach_lora(W, spec, r); params = [p for *_, w in mods for p in (w.A, w.B)]
                info = dict(params=int(sum(w.n_params for *_, w in mods)), rank=r, kl=0.0)
                try:
                    info.update(train(W, tr, q_dummy, params, seed, CFG["lr_lora"], tag)); ev, nll = evaluate(W, te, cal); info["lm_nll"] = nll
                finally:
                    for parent, nm, b, _ in mods: setattr(parent, nm, b)
                    del params; gc.collect(); torch.cuda.empty_cache()
                ev.to_csv(f, index=False); meta[tag] = info; save(); print(f"    {tag} {info}", flush=True)
        finally:
            CFG["kl"] = kl_saved
        del W; gc.collect(); torch.cuda.empty_cache()
    kl_matched_summary(OUT, key); print("DONE", key, round(time.time() - t0), "s", flush=True)
    return OUT
