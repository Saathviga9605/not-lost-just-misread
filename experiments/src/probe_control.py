"""Is the sentiment of a misread Gen Z rewrite still in the model, once lexical cues are controlled?

For each model, one unbatched pass over all 2,306 pairs (same prompt and offsets as the mechanism runs) records
  * the model's prediction for the original and the rewrite (flip = original right, rewrite wrong), and
  * the residual stream, mean-pooled over the review tokens, at 20/30/40/50/60% depth (as the Gen Z probe in steering.py).
Then, with 5-fold cross-validation over pairs (seed 0, same folds as steering.py), on the held-out flips:
  paper   probe trained on all Gen Z rewrites (replicates the reported probe)
  clean   probe trained and tested only on rewrites without polarity slang: no listed polarity marker and no polarity
          word anywhere in the text (neutral tags such as fr, tbh, ngl, or no listed marker at all)
and, on exactly the same training and test sentences,
  bow       bag-of-words logistic regression on the rewrite's text (unigrams + bigrams): what surface words alone give
  shuffled  the clean probe trained on permuted labels (seeded): what the probe pipeline gives with no signal
  majority  always the most frequent label among the test flips (an upper bound on any label-prior strategy)
The question is whether the representation probe beats the lexical and prior baselines on errors the model makes.
Resumable per model (features cached as .npz). OUT is local; the notebook zips and downloads it."""
import gc, os, re, time, warnings
import numpy as np, pandas as pd, torch
from pathlib import Path
from scipy.stats import binomtest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer
warnings.filterwarnings("ignore"); torch.set_grad_enabled(False)

LOCAL = os.environ.get("LOCAL") == "1"
OUT = Path(os.environ.get("OUT", "/content/probe_control")); OUT.mkdir(parents=True, exist_ok=True)
LABELS = ["positive", "negative", "neutral"]
SHOTS = [("The staff were kind and the room was lovely.", "positive"), ("The package arrived late and the box was damaged.", "negative"),
         ("The store opens at nine on weekdays.", "neutral"), ("My order was wrong and nobody helped.", "negative"),
         ("We had a wonderful evening and will return.", "positive"), ("I bought it for my brother last month.", "neutral")]
HEAD = ("Decide whether the sentiment of each review sentence is positive, negative or neutral.\n\n"
        + "".join(f"Review: {t}\nSentiment: {l}\n\n" for t, l in SHOTS) + "Review: ")
MODELS = [("qwen3-8b-base", "Qwen/Qwen3-8B-Base"), ("olmo2-7b", "allenai/OLMo-2-1124-7B"), ("deepseek-7b-base", "deepseek-ai/deepseek-llm-7b-base")]
OFFSETS = {"qwen3-8b-base": [0, 0.0, -0.75], "olmo2-7b": [0, -0.25, 2.75], "deepseek-7b-base": [0, 0.25, 0.25]}
FRACS = [0.2, 0.3, 0.4, 0.5, 0.6]
# Polarity markers as in analysis/dataset_audit_and_breakdowns.py (smh counted as negative).
POS = {"slaps", "bussin", "fire", "ate", "slay", "goated", "w", "elite", "a vibe", "understood the assignment", "hits different", "no notes", "valid", "sheesh"}
NEG = {"mid", "l", "not it", "the ick", "sus", "cooked", "trash", "ain't it", "aint it", "ratio", "flop", "big yikes", "ick", "smh"}
POLRX = re.compile(r"(?<![a-z0-9])(?:" + "|".join(sorted(map(re.escape, POS | NEG), key=len, reverse=True)) + r")(?![a-z0-9])")


def slang_category(pairs):
    ms = pairs.genz_markers.fillna("").str.lower().str.split(";").apply(lambda x: {t.strip() for t in x if t.strip()})
    cat = ms.apply(lambda s: "positive slang" if s & POS and not s & NEG else "negative slang" if s & NEG and not s & POS
                   else "both" if s & POS and s & NEG else "neutral tags only" if s else "no listed marker")
    clean = cat.isin(["neutral tags only", "no listed marker"]) & ~pairs.genz_sentence.str.lower().str.contains(POLRX)
    return cat.values, clean.values


def features(key, name, pairs):
    f = OUT / f"feats_{key}.npz"
    if f.exists(): print("cached:", f); return dict(np.load(f))
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if LOCAL else torch.bfloat16,
                                             device_map=None if LOCAL else "auto").eval()
    layers = m.model.layers; NL = len(layers); dev = m.model.embed_tokens.weight.device
    Ls = sorted({int(round(fr * (NL - 1))) for fr in FRACS})
    ids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in LABELS]; assert len(set(ids)) == 3
    off = torch.tensor(OFFSETS[key], dtype=torch.float32)
    cap = {}
    hooks = [layers[L].register_forward_hook(lambda mod, i, o, L=L: cap.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0].float().cpu()))
             for L in Ls]
    X = {v: np.zeros((len(pairs), len(Ls), m.config.hidden_size), np.float32) for v in ("original", "genz")}
    pred = {v: np.zeros(len(pairs), int) for v in X}
    try:
        for i, r in enumerate(pairs.itertuples()):
            for v, text in (("original", r.original_sentence), ("genz", r.genz_sentence)):
                x = tok(HEAD + text + "\nSentiment:", return_tensors="pt", return_offsets_mapping=True)
                o = x["offset_mapping"][0].tolist(); a0, a1 = len(HEAD), len(HEAD) + len(text)
                rev = [k for k, (a, b) in enumerate(o) if a < a1 and b > a0 and b > a]
                lg = m(input_ids=x["input_ids"].to(dev), logits_to_keep=1).logits[0, -1].float().cpu()
                pred[v][i] = int((torch.log_softmax(lg, -1)[ids] + off).argmax())
                for j, L in enumerate(Ls): X[v][i, j] = cap[L][rev].mean(0).numpy()
            if i % 200 == 0: print(f"  {key}: {i}/{len(pairs)} {time.time() - t0:.0f}s", flush=True)
    finally:
        for h in hooks: h.remove()
    d = dict(genz=X["genz"].astype(np.float16), original=X["original"].astype(np.float16), pred_original=pred["original"],
             pred_genz=pred["genz"], layers=np.array(Ls), n_layers=np.array(NL))
    np.savez(f, **d); print("saved", f, round(time.time() - t0), "s", flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
    return d


def lr_probe(Xtr, ytr, Xte):
    p = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)); p.fit(Xtr, ytr); return p.predict(Xte)


def analyse(key, pairs, F):
    y = pairs.original_sentiment.map(LABELS.index).values; n = len(y)
    cat, clean = slang_category(pairs)
    flip = (F["pred_original"] == y) & (F["pred_genz"] != y)
    folds = np.array_split(np.random.default_rng(0).permutation(n), 5)
    shuf = np.random.default_rng(1).permutation(n)                              # fixed label permutation for the null probe
    G = F["genz"].astype(np.float32); depth = (F["layers"] / (int(F["n_layers"]) - 1)).round(2)
    rows = []
    for fi, te in enumerate(folds):
        tr = np.setdiff1d(np.arange(n), te)
        for setting, trm, tem in (("paper", np.ones(n, bool), np.ones(n, bool)), ("clean", clean, clean)):
            a, b = tr[trm[tr]], te[tem[te] & flip[te]]
            if not len(b): continue
            texts = pairs.genz_sentence.values
            bow = make_pipeline(CountVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True), LogisticRegression(C=1.0, max_iter=2000))
            bow.fit(texts[a], y[a]); pb = bow.predict(texts[b])
            for j, dp in enumerate(depth):
                pp = lr_probe(G[a, j], y[a], G[b, j])
                ps = lr_probe(G[a, j], y[shuf][a], G[b, j]) if setting == "clean" else np.full(len(b), -1)
                for k, i in enumerate(b):
                    rows.append(dict(model=key, setting=setting, fold=fi, depth=dp, sample_id=pairs.sample_id.iloc[i], label=y[i],
                                     category=cat[i], probe=pp[k] == y[i], bow=pb[k] == y[i], shuffled=ps[k] == y[i]))
    d = pd.DataFrame(rows); d.to_csv(OUT / f"probe_control_{key}.csv", index=False)
    pd.DataFrame(dict(sample_id=pairs.sample_id, label=y, category=cat, clean=clean, flip=flip,
                      pred_original=F["pred_original"], pred_genz=F["pred_genz"])).to_csv(OUT / f"flips_{key}.csv", index=False)
    return d


def summary(key, d):
    print(f"\n######## {key}")
    for setting, g in d.groupby("setting"):
        one = g[g.depth == g.depth.min()]; n = len(one); lab = one.label.value_counts(); maj = lab.max() / n
        bow = one.bow.mean()
        print(f"[{setting}] held-out flips n={n}  labels {dict((LABELS[i], int(c)) for i, c in lab.items())}"
              f"  majority {maj:.3f}  bag-of-words {bow:.3f}" + (f"  shuffled-label probe {g.shuffled.mean():.3f}" if setting == "clean" else ""))
        for dp, h in g.groupby("depth"):
            k = int(h.probe.sum()); bal = np.mean([h[h.label == c].probe.mean() for c in sorted(h.label.unique())])
            b01, b10 = int((h.probe & ~h.bow).sum()), int((~h.probe & h.bow).sum())
            pm = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
            print(f"   depth {dp:.2f}: probe acc {k / n:.3f}  balanced {bal:.3f}  p(vs majority) {binomtest(k, n, maj, alternative='greater').pvalue:.1e}"
                  f"  vs bag-of-words: {b01} probe-only, {b10} bow-only, McNemar p {pm:.1e}")


def main_probe_control(pairs, models=None):
    out = []
    for key, name in (models or MODELS):
        try: F = features(key, name, pairs)
        except Exception as e: print("FAILED", key, repr(e)[:400], flush=True); gc.collect(); torch.cuda.empty_cache(); continue
        out.append((key, analyse(key, pairs, F)))
    cat, clean = slang_category(pairs)
    print("=" * 30, "PASTE FROM HERE", "=" * 30)
    print("pairs without polarity slang (clean):", int(clean.sum()), "of", len(pairs), pd.Series(cat[clean]).value_counts().to_dict())
    for key, d in out: summary(key, d)
    print("=" * 30, "PASTE UNTIL HERE", "=" * 30)
    return OUT


if LOCAL and __name__ == "__main__":
    import sys
    p = pd.read_csv(sys.argv[1]).dropna(subset=["original_sentence"]).groupby(["original_sentiment"]).head(40).reset_index(drop=True)
    OFFSETS["qwen3-0.6b-base"] = OFFSETS["qwen3-8b-base"]; main_probe_control(p, [("qwen3-0.6b-base", "Qwen/Qwen3-0.6B-Base")])
