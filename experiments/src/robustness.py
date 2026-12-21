"""Robustness and scale: slang cost under several prompts, for base and instruction-tuned (chat) models of several sizes.
Same scoring as behaviour.py: log-probs of the first tokens of " positive" / " negative" / " neutral" after the prompt, plus
per-label offsets fitted on the 300 held-out DynaSent calibration sentences, separately for every (model, prompt). Raw (no-offset)
results are reported too. Chat models get the instruction (and examples) as the user message, the model's own chat template with
thinking off, and an assistant prefill "Sentiment:" / "Label:" so the next token is the label.
Prompt "fewshot6" for a base model is byte-identical to the prompt of the main runs. Resumable (chunk checkpoints)."""
import gc, os, sys, time, shutil
import numpy as np, pandas as pd, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_grad_enabled(False)

LOCAL = os.environ.get("LOCAL") == "1"
if LOCAL: ROOT = Path(os.environ["OUT"])
elif "COLAB_RELEASE_TAG" not in os.environ and Path("/kaggle").exists(): ROOT = Path("/kaggle/working")
else:
    ROOT = Path("/content")   # Colab: local disk; the zip is downloaded to the laptop at the end
LABELS = ["positive", "negative", "neutral"]
SHOTS_A = [("The staff were kind and the room was lovely.", "positive"), ("The package arrived late and the box was damaged.", "negative"),
           ("The store opens at nine on weekdays.", "neutral"), ("My order was wrong and nobody helped.", "negative"),
           ("We had a wonderful evening and will return.", "positive"), ("I bought it for my brother last month.", "neutral")]
SHOTS_B = [("The shop is next to the train station.", "neutral"), ("The food was fresh and the waiter was friendly.", "positive"),
           ("The battery died after two days.", "negative"), ("Great value, I would buy it again.", "positive"),
           ("The parcel was delivered on Tuesday.", "neutral"), ("I waited an hour and the order was still cold.", "negative")]
PROMPTS = {  # name: (instruction, shots, text key, label key)
    "fewshot6": ("Decide whether the sentiment of each review sentence is positive, negative or neutral.", SHOTS_A, "Review", "Sentiment"),
    "zeroshot": ("Decide whether the sentiment of the review sentence is positive, negative or neutral.", [], "Review", "Sentiment"),
    "fewshot6_alt": ("Classify the review as positive, negative or neutral.", SHOTS_B, "Text", "Label"),
}
VERSIONS = ["original", "original_lower", "genz"]


def render(tok, chat, prompt, text):
    ins, shots, tk, lk = PROMPTS[prompt]
    ex = "".join(f"{tk}: {t}\n{lk}: {l}\n\n" for t, l in shots)
    if not chat:
        return ins + "\n\n" + ex + f"{tk}: {text}\n{lk}:"
    user = ins + ("\n\nExamples:\n\n" + ex.rstrip("\n") if shots else "") + f"\n\n{tk}: {text}\nAnswer with one word: positive, negative or neutral."
    s = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return s + f"{lk}:"


def jobs(pairs, cal):
    J = [dict(set="calibration", sample_id=str(r.sentence_id), version="original", label=r.sentiment_label, source="calibration",
              text=r.original_sentence) for r in cal.itertuples()]
    for r in pairs.itertuples():
        for v, t in zip(VERSIONS, (r.original_sentence, r.original_sentence.lower(), r.genz_sentence)):
            J.append(dict(set="pairs", sample_id=r.sample_id, version=v, label=r.original_sentiment, source=r.source, text=t))
    return pd.DataFrame(J)


def run_model(key, name, chat, prompts, J, OUT, bs=16, chunk=256):
    todo_p = [p for p in prompts if not (OUT / f"scores_{key}__{p}.csv").exists()]
    if not todo_p: print("already done:", key); return
    t0 = time.time(); print("loading", name, flush=True)
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if LOCAL else torch.bfloat16, device_map=None if LOCAL else "auto").eval()
    ids = [tok.encode(" " + w, add_special_tokens=False) for w in LABELS]; print("  label tokens", dict(zip(LABELS, ids)), flush=True)
    ids = [i[0] for i in ids]; assert len(set(ids)) == 3
    dev = next(m.parameters()).device

    def score(texts):
        x = tok(texts, return_tensors="pt", padding=True, add_special_tokens=not chat).to(dev)  # chat templates carry their own BOS
        l = m(**x, logits_to_keep=1).logits[:, -1].float()
        return torch.log_softmax(l, -1)[:, ids].cpu().numpy()

    for p in todo_p:
        final, part = OUT / f"scores_{key}__{p}.csv", OUT / f"partial_{key}__{p}.csv"
        done = pd.read_csv(part) if part.exists() else pd.DataFrame()
        texts = [render(tok, chat, p, t) for t in J.text]
        if p == prompts[0] and not len(done):
            print("  example prompt:\n" + texts[-1][-400:], flush=True)
        probe = texts[:4] + texts[-4:]; a = score(probe); b = np.concatenate([score([t]) for t in probe])
        d, dm = np.abs(a - b).max(), np.abs(a - b).mean(); print(f"  [{p}] batch-vs-single max {d:.3f} mean {dm:.3f}", flush=True)
        assert d < (0.01 if LOCAL else 1.5) and dm < (0.01 if LOCAL else 0.3), "padding changes scores: stop and report"
        rows = [done] if len(done) else []
        for s in range(len(done), len(J), chunk):
            idx = range(s, min(s + chunk, len(J))); lp = []
            order = sorted(idx, key=lambda i: len(texts[i]))   # length-sorted batches: less padding
            res = {}
            for k in range(0, len(order), bs):
                bi = order[k:k + bs]; out = score([texts[i] for i in bi])
                for i, o in zip(bi, out): res[i] = o
            c = J.iloc[list(idx)].drop(columns="text").copy()
            for j, l in enumerate(LABELS): c["lp_" + l] = [res[i][j] for i in idx]
            rows.append(c); pd.concat(rows).to_csv(part, index=False)
            print(f"  {key} [{p}] {min(s + chunk, len(J))}/{len(J)} {time.time() - t0:.0f}s", flush=True)
        pd.concat(rows).to_csv(final, index=False); part.unlink(missing_ok=True)
    del m; gc.collect(); torch.cuda.empty_cache()
    if not LOCAL: shutil.rmtree(Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub", ignore_errors=True)
    print("DONE", key, round(time.time() - t0), "s", flush=True)


def fit_offsets(c):
    L = c[["lp_" + l for l in LABELS]].values; y = c.label.map(LABELS.index).values
    grid = np.arange(-8, 8.01, 0.25); best = (-1, 0, 0)
    for a in grid:
        for b in grid:
            p = (L + [0, a, b]).argmax(1); acc = np.mean([(p[y == k] == k).mean() for k in range(3)])
            if acc > best[0] + 1e-9 or (abs(acc - best[0]) < 1e-9 and abs(a) + abs(b) < abs(best[1]) + abs(best[2])): best = (acc, a, b)
    return np.array([0, best[1], best[2]]), best[0]


def summary(OUT):
    rng = np.random.default_rng(0); rows = []
    print("=" * 30, "PASTE FROM HERE", "=" * 30)
    for f in sorted(OUT.glob("scores_*__*.csv")):
        key, p = f.stem[7:].split("__"); d = pd.read_csv(f)
        off, cacc = fit_offsets(d[d.set == "calibration"])
        for mode, o in (("calibrated", off), ("raw", np.zeros(3))):
            d["pred"] = [LABELS[i] for i in (d[["lp_" + l for l in LABELS]].values + o).argmax(1)]; d["ok"] = d.pred == d.label
            x = d[d.set == "pairs"]
            if mode == "calibrated": x.to_csv(OUT / f"predictions_{key}__{p}.csv", index=False)
            for src in ("all", "DynaSent", "Amazon Reviews 2023"):
                g = x if src == "all" else x[x.source == src]
                w = g.pivot(index="sample_id", columns="version", values="ok"); q = (w.original.astype(int) - w.genz.astype(int)).values
                bt = q[rng.integers(0, len(q), (5000, len(q)))].mean(1)
                rows.append(dict(model=key, prompt=p, mode=mode, source=src, n=len(w), original=w.original.mean(), genz=w.genz.mean(),
                                 cost=q.mean() * 100, lo=np.percentile(bt, 2.5) * 100, hi=np.percentile(bt, 97.5) * 100,
                                 offsets=f"{off[1]:+.2f},{off[2]:+.2f}", cal_bacc=cacc))
    r = pd.DataFrame(rows); r.to_csv(OUT / "robust_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)
    for mode in ("calibrated", "raw"):
        t = r[(r["mode"] == mode) & (r.source == "all")].copy()
        t["cell"] = t.apply(lambda z: f"{z.original:.3f}->{z.genz:.3f} cost {z.cost:+.1f} [{z.lo:+.1f},{z.hi:+.1f}]", axis=1)
        print(f"\n### {mode} offsets, all 2,306 pairs: original->genz accuracy, slang cost (points) [95% CI]")
        print(t.pivot(index="model", columns="prompt", values="cell").to_string())
    t = r[(r["mode"] == "calibrated") & (r.source != "all")]
    print("\n### calibrated, slang cost by source (DynaSent / Amazon)")
    print(t.pivot_table(index=["model", "prompt"], columns="source", values="cost").round(1).to_string())
    print("=" * 30, "PASTE UNTIL HERE", "=" * 30)


def main_robust(pairs, cal, runs, sub):
    OUT = ROOT / sub; OUT.mkdir(parents=True, exist_ok=True); print("results ->", OUT)
    J = jobs(pairs, cal); print(len(pairs), "pairs,", len(cal), "calibration,", len(J), "passes per (model, prompt)", flush=True)
    for key, name, chat, prompts in runs:
        try: run_model(key, name, chat, prompts, J, OUT, bs=4 if LOCAL else 16)
        except AssertionError: raise
        except Exception as e: print("FAILED", key, repr(e)[:400], flush=True); gc.collect(); torch.cuda.empty_cache()
    summary(OUT); return OUT
