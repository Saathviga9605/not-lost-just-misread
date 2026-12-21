"""Position control for the marker knockout. Reuses Runner/prompt/offsets from mechanism.py (executed before this).
Per pair (flips + controls with a located marker), on the Gen Z sentence:
 A. knockout (all layers, in-batch reference): marker tokens | the same number of LAST non-marker review tokens | random tokens
 B. diagnostic text edits (scored only, never added to the dataset): marker removed; end marker moved to the sentence start.
If blocking the last words fixes as much as blocking the marker, or moving the marker to the front fixes the error,
the effect is about position, not slang identity."""
import json, re


def edits(text, spans):
    """Returns (removed, moved_or_None). moved only when a marker ends the sentence (ignoring trailing punctuation/emoji)."""
    clean = lambda t: re.sub(r"\s+", " ", re.sub(r"\s+([,.!?])", r"\1", t)).strip(" ,")
    rem = text
    for a, b in sorted(spans, reverse=True): rem = rem[:a] + rem[b:]
    a, b = max(spans, key=lambda s: s[1])
    moved = None
    if not re.search(r"[a-z0-9]", text[b:].lower()):
        mk = text[a:b]; rest = clean(text[:a] + text[b:])
        moved = mk + " " + rest
    return clean(rem), moved


def run_position(key, name, sel):
    f = OUT / f"position_{key}.csv"
    if (OUT / f"DONE_position_{key}").exists(): print("already done:", key); return
    done = set(pd.read_csv(f).sample_id) if f.exists() else set()
    t0 = time.time(); R = Runner(name, OFFSETS[key]); NL = R.NL; rng = np.random.default_rng(1); print("loaded", key, flush=True)
    sel = sel[sel.mspans != "[]"]
    for n, s in enumerate(sel.itertuples()):
        if s.sample_id in done: continue
        y = LABELS.index(s.label); sp = json.loads(s.mspans)
        tag = dict(model=key, sample_id=s.sample_id, group=s.group, label=s.label, markers=s.markers)
        eg = R.enc(s.genz)
        keys = sorted({k for a, b in sp for k in eg["tk"](eg["a0"] + a, eg["a0"] + b)})
        others = [k for k in eg["rev"] if k not in keys]
        ends = not re.search(r"[a-z0-9]", s.genz[max(b for _, b in sp):].lower())
        tag["marker_at_end"] = ends
        last = others[-len(keys):] if len(others) >= len(keys) else others
        rnd = sorted(rng.choice(others, min(len(keys), len(others)), replace=False).tolist()) if others else []
        allL = set(range(NL)); blk = [None]; names = ["ref"]
        for nm, ks in (("marker", keys), ("last_words", last), ("random", rnd)):
            if ks:
                q = [k for k in range(ks[0] + 1, eg["final"] + 1) if k not in ks]
                blk.append((allL, q, ks)); names.append(nm)
        adj, _ = R.forward(eg["ids"], B=len(blk), block=blk); mm = R.margin(adj, y)
        rows = [dict(tag, kind="knockout", condition=nm, margin=float(v), delta=float(v - mm[0]), text=s.genz) for nm, v in zip(names, mm)]
        rem, mov = edits(s.genz, sp)
        for nm, t in (("original", s.original), ("genz", s.genz), ("marker_removed", rem), ("marker_moved_to_start", mov)):
            if t:
                a2, _ = R.forward(R.enc(t)["ids"]); rows.append(dict(tag, kind="text", condition=nm, margin=float(R.margin(a2, y)[0]), delta=np.nan, text=t))
        pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
        if n % 25 == 0: print(f"  {key}: {n + 1}/{len(sel)} {time.time() - t0:.0f}s", flush=True)
    (OUT / f"DONE_position_{key}").write_text("ok"); print("DONE", key, round(time.time() - t0), "s", flush=True)
    del R; gc.collect(); torch.cuda.empty_cache()


def position_summary():
    print("=" * 30, "PASTE FROM HERE", "=" * 30)
    for key, _ in MODELS:
        f = OUT / f"position_{key}.csv"
        if not f.exists(): continue
        d = pd.read_csv(f); d["correct"] = d.margin > 0
        print(f"\n######## {key}")
        k = d[(d.kind == "knockout") & (d.condition != "ref")]
        print("knockout (all layers): fraction correct after blocking | mean change in margin")
        print(k.pivot_table(index=["group", "marker_at_end"], columns="condition", values=["correct", "delta"]).round(2).to_string())
        t = d[d.kind == "text"]
        print("text edits: fraction correct")
        print(t.pivot_table(index=["group", "marker_at_end"], columns="condition", values="correct", aggfunc="mean").round(2).to_string())
        print("n pairs:", t.groupby(["group", "marker_at_end"]).sample_id.nunique().to_dict())
    print("=" * 30, "PASTE UNTIL HERE", "=" * 30)


def main_position(sel_all):
    for key, name in MODELS:
        try: run_position(key, name, sel_all[sel_all.model == (key if not LOCAL else "qwen3-8b-base")])
        except AssertionError: raise
        except Exception as e: print("FAILED", key, repr(e)[:400], flush=True); gc.collect(); torch.cuda.empty_cache()
    position_summary()
