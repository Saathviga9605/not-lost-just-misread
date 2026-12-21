"""Three-label (positive / negative / neutral) slang cost on human-verified pairs, 3 model families (one source at a time).
Prediction = argmax over the three label-token logits plus per-label offsets fitted on 300 held-out DynaSent sentences
(the three-label analogue of the old two-label cut-off). Batched (left padding), resumable (checkpoint per chunk),
saves to Drive on Colab. LOCAL=1 runs a small Qwen3-0.6B smoke test. The notebook builder embeds this file."""
import gc, os, sys, time, shutil
import numpy as np, pandas as pd, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_grad_enabled(False)

LOCAL = os.environ.get("LOCAL") == "1"
if LOCAL:
    OUT = Path(os.environ["OUT"])
elif Path("/kaggle").exists():
    OUT = Path("/kaggle/working/three_family")
else:  # Colab: save to Drive so a disconnect loses nothing
    from google.colab import drive; drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/genz_three_family")
OUT.mkdir(parents=True, exist_ok=True)

LABELS = ["positive", "negative", "neutral"]
SHOTS = [("The staff were kind and the room was lovely.", "positive"), ("The package arrived late and the box was damaged.", "negative"),
         ("The store opens at nine on weekdays.", "neutral"), ("My order was wrong and nobody helped.", "negative"),
         ("We had a wonderful evening and will return.", "positive"), ("I bought it for my brother last month.", "neutral")]
PROMPT = ("Decide whether the sentiment of each review sentence is positive, negative or neutral.\n\n"
          + "".join(f"Review: {t}\nSentiment: {l}\n\n" for t, l in SHOTS))

MODELS = [  # three families, all ungated
    ("qwen3-8b-base", "Qwen/Qwen3-8B-Base"),
    ("olmo2-7b", "allenai/OLMo-2-1124-7B"),
    ("deepseek-7b-base", "deepseek-ai/deepseek-llm-7b-base"),
]
if LOCAL: MODELS = [("qwen3-0.6b-base", "Qwen/Qwen3-0.6B-Base")]
VERSIONS = ["original", "original_lower", "genz"]


def jobs(pairs, cal):
    """One row per forward pass. original_lower controls for casing (Gen Z text is lowercase)."""
    J = [dict(set="calibration", sample_id=str(r.sentence_id), version="original", label=r.sentiment_label, text=r.original_sentence) for r in cal.itertuples()]
    for r in pairs.itertuples():
        for v, t in zip(VERSIONS, (r.original_sentence, r.original_sentence.lower(), r.genz_sentence)):
            J.append(dict(set="pairs", sample_id=r.sample_id, version=v, label=r.original_sentiment, text=t))
    return pd.DataFrame(J)


def run_model(key, name, J, bs=16, chunk=256):
    final = OUT / f"scores_{key}.csv"
    if final.exists(): print("already done:", key); return
    part = OUT / f"partial_{key}.csv"
    done = pd.read_csv(part) if part.exists() else pd.DataFrame()
    t0 = time.time(); print("loading", name, "| resuming from", len(done), "rows", flush=True)
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if LOCAL else torch.bfloat16,
                                             device_map=None if LOCAL else "auto").eval()
    ids = [tok.encode(" " + w, add_special_tokens=False) for w in LABELS]
    print("  label tokens", dict(zip(LABELS, ids)), flush=True)
    ids = [i[0] for i in ids]; assert len(set(ids)) == 3, "label first tokens collide"
    dev = next(m.parameters()).device

    def score(texts):
        x = tok([PROMPT + f"Review: {t}\nSentiment:" for t in texts], return_tensors="pt", padding=True).to(dev)
        l = m(**x).logits[:, -1].float()
        return torch.log_softmax(l, -1)[:, ids].cpu().numpy()  # log-probs of the 3 label tokens

    # padding check: batched scores must equal one-at-a-time scores
    probe = J.text.iloc[:4].tolist() + J.text.iloc[-4:].tolist()
    a = score(probe); b = np.concatenate([score([t]) for t in probe]); d = np.abs(a - b).max()
    print(f"  batch-vs-single max diff {d:.4f}", flush=True)
    assert d < (0.01 if LOCAL else 0.25), "left padding changes scores: stop and report"

    todo = J.iloc[len(done):]
    for s in range(0, len(todo), chunk):
        c = todo.iloc[s:s + chunk].copy()
        sc = np.concatenate([score(c.text.iloc[i:i + bs].tolist()) for i in range(0, len(c), bs)])
        assert np.isfinite(sc).all()
        for k, lab in enumerate(LABELS): c["lp_" + lab] = sc[:, k]
        done = pd.concat([done, c.drop(columns="text")]); done.to_csv(part, index=False)
        print(f"  {key}: {len(done)}/{len(J)} rows, {time.time() - t0:.0f}s", flush=True)
    done.to_csv(final, index=False); part.unlink()
    print("DONE", key, round(time.time() - t0), "s", flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
    if not LOCAL: shutil.rmtree(Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub", ignore_errors=True)


def fit_offsets(c):
    """Offsets for negative and neutral (positive fixed at 0) maximising balanced accuracy on calibration.
    Ties: smallest offsets. Same idea as the old cut-off, one extra degree of freedom."""
    L = c[["lp_" + l for l in LABELS]].values; y = c.label.map(LABELS.index).values
    grid = np.arange(-8, 8.01, 0.25); best = (-1, 0, 0)
    for a in grid:
        for b in grid:
            p = (L + [0, a, b]).argmax(1)
            acc = np.mean([(p[y == k] == k).mean() for k in range(3)])
            if acc > best[0] + 1e-9 or (abs(acc - best[0]) < 1e-9 and abs(a) + abs(b) < abs(best[1]) + abs(best[2])): best = (acc, a, b)
    return np.array([0, best[1], best[2]]), best[0]


def summary(pairs):
    rng = np.random.default_rng(0); meta = pairs.set_index("sample_id")[["auth_level", "gold", "source"]]
    print("=" * 30, "PASTE FROM HERE", "=" * 30)
    print(f"torch {torch.__version__}, GPUs {torch.cuda.device_count()}", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    for f in sorted(OUT.glob("scores_*.csv")):
        k, d = f.stem[7:], pd.read_csv(f)
        off, cacc = fit_offsets(d[d.set == "calibration"])
        d["pred"] = [LABELS[i] for i in (d[["lp_" + l for l in LABELS]].values + off).argmax(1)]
        d["ok"] = d.pred == d.label
        x = d[d.set == "pairs"]; x.to_csv(OUT / f"predictions_{k}.csv", index=False)
        w = x.pivot(index="sample_id", columns="version", values="ok").join(x.groupby("sample_id").label.first()).join(meta)
        print(f"\n### {k}  offsets(neg,neu)=({off[1]:+.2f},{off[2]:+.2f})  calibration balanced acc={cacc:.3f}")
        groups = [("all", w), ("gold 3/3", w[w.gold]), ("auth 3/2", w[w.auth_level == "3/2"]), ("auth 2/2", w[w.auth_level == "2/2"]),
                  ("DynaSent", w[w.source == "DynaSent"]), ("Amazon", w[w.source != "DynaSent"])] + [(l, w[w.label == l]) for l in LABELS]
        for name, g in groups:
            q = (g.original.astype(int) - g.genz.astype(int)).values; b = q[rng.integers(0, len(q), (10000, len(q)))].mean(1)
            print(f"{name:9s} n={len(g):4d} original={g.original.mean():.3f} lower={g.original_lower.mean():.3f} genz={g.genz.mean():.3f}"
                  f" | slang cost={q.mean():+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}]")
        for v in ("original", "genz"):
            cm = pd.crosstab(x[x.version == v].label, x[x.version == v].pred).reindex(index=LABELS, columns=LABELS, fill_value=0)
            print(f"confusion ({v}; rows=true, cols=pred):", "; ".join(f"{r}: " + " ".join(f"{c[:3]}={cm.loc[r, c]}" for c in LABELS) for r in LABELS))
        fl = w[w.original & w.original_lower & ~w.genz]
        print("misread only in Gen Z:", len(fl), "| reverse (Gen Z right, original wrong):", int((~w.original & w.genz).sum()))
    print("=" * 30, "PASTE UNTIL HERE", "=" * 30)


def main(pairs, cal):
    J = jobs(pairs, cal); print(len(pairs), "pairs,", len(cal), "calibration,", len(J), "forward passes per model", flush=True)
    for key, name in MODELS:
        try: run_model(key, name, J, bs=8 if LOCAL else 16)
        except AssertionError: raise
        except Exception as e: print("FAILED", key, repr(e)[:300], flush=True); gc.collect(); torch.cuda.empty_cache()
    summary(pairs)


if LOCAL and __name__ == "__main__":
    pairs, cal = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
    pairs = pairs.groupby("original_sentiment").sample(10, random_state=0); cal = cal.groupby("sentiment_label").sample(15, random_state=0)
    main(pairs, cal)
