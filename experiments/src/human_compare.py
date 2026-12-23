"""Human-written vs LLM-written (human-verified) Gen Z rewrites of the same originals. Run after robustness.py
(uses ROOT, LOCAL, LABELS, PROMPTS, render, run_model, fit_offsets).

Input: the two returned annotator sheets (GenZ_HumanRewrite_Annotator_{A,B}.xlsx, 'Sentences' sheet) and the key
data/annotations/human_rewrite_key.csv, which maps (annotator, item) to the sample_id of a retained pair. Each of the
1,000 originals then has two Gen Z versions: the LLM rewrite in the dataset and the annotator's own rewrite.

1. Text comparison (CPU): completion, rule checks (emoji, hashtag, URL, unchanged text), length, vocabulary, polarity
   slang and neutral tags (same marker lists as the dataset audit), how much of the original each version keeps, and how
   similar the two versions are.
2. Behaviour (GPU): every model scores the original, the LLM rewrite and the human rewrite of each pair under every prompt,
   with offsets fitted on the 300 calibration sentences, exactly as in the robustness run. Reported: accuracy, slang cost
   for each version with a paired bootstrap, the human-minus-LLM difference in cost, McNemar on the two rewrites, and the
   overlap of the errors the two versions cause. Breakdowns by source, label and annotator.
Resumable (scores per model and prompt are their own files). The results zip downloads at the end."""
import re, json
from scipy.stats import binomtest

POS = {"slaps", "bussin", "fire", "ate", "slay", "goated", "w", "elite", "a vibe", "understood the assignment", "hits different", "no notes", "valid", "sheesh"}
NEG = {"mid", "l", "not it", "the ick", "sus", "cooked", "trash", "ain't it", "aint it", "ratio", "flop", "big yikes", "ick", "smh"}
TAGS = {"ngl", "fr", "frfr", "lowkey", "highkey", "no cap", "deadass", "tbh", "rn", "iykyk", "bro", "bestie", "it's giving", "on god", "lol",
        "lmao", "bruh", "fam", "istg", "ong", "bet", "btw", "idk", "imo", "omg", "literally", "vibe", "vibes", "lowk", "sm", "pls", "fyi"}
_rx = lambda ws: re.compile(r"(?<![a-z0-9])(?:" + "|".join(sorted(map(re.escape, ws), key=len, reverse=True)) + r")(?![a-z0-9])")
# "w" (with), "l" and "ate" are ordinary words in casual human writing, so the slang counts leave them out.
AMBIG = {"w", "l", "ate"}
RX_POS, RX_NEG, RX_TAG = _rx(POS - AMBIG), _rx(NEG - AMBIG), _rx(TAGS)
RX_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\U0001F1E6-\U0001F1FF]")
words = lambda t: re.findall(r"[a-z0-9']+", str(t).lower())


def load_human(paths, key, pairs):
    """paths: {'A': xlsx, 'B': xlsx}. Returns one row per sentence of the key, with both Gen Z versions."""
    rows = []
    for a, p in paths.items():
        book = pd.read_excel(p, sheet_name=None)     # the 'Sentences' tab, or the only tab if it was renamed
        s = book["Sentences"] if "Sentences" in book else next(d for d in book.values() if "your_genz_version" in map(str, d.columns))
        s.columns = [str(c).strip().lower() for c in s.columns]
        assert {"item", "original_sentence", "your_genz_version"} <= set(s.columns), f"{p}: unexpected columns {list(s.columns)}"
        s = s.assign(annotator=a)
        rows.append(s[["annotator", "item", "original_sentence", "your_genz_version"] + (["comment"] if "comment" in s else [])])
    H = pd.concat(rows).merge(key, on=["annotator", "item"], how="inner", validate="one_to_one")
    assert len(H) == len(key), f"{len(H)} of {len(key)} key rows found in the sheets"
    P = pairs.set_index("sample_id")
    H["llm_sentence"] = P.loc[H.sample_id, "genz_sentence"].values; H["label"] = P.loc[H.sample_id, "original_sentiment"].values
    dyn = H.source == "DynaSent"     # released DynaSent originals must match the sheets exactly
    mism = (H[dyn].original_sentence.str.strip() != P.loc[H[dyn].sample_id, "original_sentence"].str.strip().values).sum()
    assert mism == 0, f"{mism} DynaSent originals differ from the dataset: wrong sheet or edited originals"
    H["human_sentence"] = H.your_genz_version.astype("string").str.strip()
    H["done"] = H.human_sentence.notna() & (H.human_sentence.str.len() > 0)
    if "comment" not in H: H["comment"] = np.nan
    return H.drop(columns="your_genz_version").reset_index(drop=True)


def text_stats(H, OUT):
    d = H[H.done].copy(); out = []
    P = lambda *a: out.append(" ".join(str(x) for x in a))
    P(f"completed {int(H.done.sum())} of {len(H)}; per annotator", H.groupby("annotator").done.sum().to_dict())
    nd = H[~H.done]
    if len(nd): P("left blank, with comments:\n" + nd[["annotator", "item", "comment"]].fillna("").to_string(index=False))
    flags = pd.DataFrame(dict(emoji=d.human_sentence.str.contains(RX_EMOJI), hashtag=d.human_sentence.str.contains(r"#\w"),
                              url=d.human_sentence.str.contains(r"https?://|www\.", case=False),
                              unchanged=d.human_sentence.str.lower().str.replace(r"\W", "", regex=True) == d.original_sentence.str.lower().str.replace(r"\W", "", regex=True)))
    P("rule flags in human rewrites (count):", flags.sum().to_dict())
    for v in ("llm", "human"):
        t = d[f"{v}_sentence"].astype(str); lw = t.str.lower()
        d[f"{v}_len"] = t.map(lambda x: len(words(x))) / d.original_sentence.map(lambda x: max(1, len(words(x))))
        d[f"{v}_pos"], d[f"{v}_neg"], d[f"{v}_tag"] = lw.str.contains(RX_POS), lw.str.contains(RX_NEG), lw.str.contains(RX_TAG)
        d[f"{v}_ntag"] = lw.map(lambda x: len(RX_TAG.findall(x)))
        d[f"{v}_keep"] = [len(set(words(g)) & set(words(o))) / max(1, len(set(words(o)))) for g, o in zip(t, d.original_sentence)]
        d[f"{v}_lower"] = t == t.str.lower(); d[f"{v}_punct_end"] = t.str.strip().str[-1:].isin(list(".!?"))
    d["llm_human_overlap"] = [len(set(words(a)) & set(words(b))) / max(1, len(set(words(a)) | set(words(b)))) for a, b in zip(d.llm_sentence, d.human_sentence)]
    T = pd.DataFrame({v: {"length ratio (median)": d[f"{v}_len"].median(), "share of original words kept": d[f"{v}_keep"].mean(),
                          "any listed neutral tag": d[f"{v}_tag"].mean(), "listed tags per rewrite": d[f"{v}_ntag"].mean(),
                          "positive slang, positive originals": d[d.label == "positive"][f"{v}_pos"].mean(),
                          "negative slang, negative originals": d[d.label == "negative"][f"{v}_neg"].mean(),
                          "polarity slang, neutral originals": (d[d.label == "neutral"][f"{v}_pos"] | d[d.label == "neutral"][f"{v}_neg"]).mean(),
                          "positive slang, negative originals": d[d.label == "negative"][f"{v}_pos"].mean(),
                          "all lowercase": d[f"{v}_lower"].mean(), "ends with . ! ?": d[f"{v}_punct_end"].mean()} for v in ("llm", "human")})
    P("text comparison (LLM vs human rewrites of the same originals):\n" + T.round(3).to_string())
    P(f"word overlap between the two rewrites (Jaccard): median {d.llm_human_overlap.median():.2f}")
    for v in ("llm", "human"):
        vocab = pd.Series([w for t, o in zip(d[f"{v}_sentence"], d.original_sentence) for w in set(words(t)) - set(words(o))]).value_counts()
        P(f"{v}: most frequent words not in the original:", vocab.head(25).to_dict())
    d.to_csv(OUT / "text_comparison.csv", index=False)
    (OUT / "TEXT_SUMMARY.txt").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out))
    return d


def jobs_h(H, cal):
    J = [dict(set="calibration", sample_id=str(r.sentence_id), version="original", label=r.sentiment_label, source="calibration",
              annotator="", text=r.original_sentence) for r in cal.itertuples()]
    for r in H[H.done].itertuples():
        for v, t in (("original", r.original_sentence), ("llm", r.llm_sentence), ("human", r.human_sentence)):
            J.append(dict(set="pairs", sample_id=r.sample_id, version=v, label=r.label, source=r.source, annotator=r.annotator, text=str(t)))
    return pd.DataFrame(J)


def boot(q, rng, n=5000):
    bt = q[rng.integers(0, len(q), (n, len(q)))].mean(1); return 100 * q.mean(), 100 * np.percentile(bt, 2.5), 100 * np.percentile(bt, 97.5)


def behaviour_summary(OUT, J):
    rng = np.random.default_rng(0); rows, out = [], []
    meta = J[J.set == "pairs"].drop_duplicates("sample_id").set_index("sample_id")[["source", "label", "annotator"]]
    for f in sorted(OUT.glob("scores_*__*.csv")):
        key, p = f.stem[7:].split("__"); d = pd.read_csv(f); off, _ = fit_offsets(d[d.set == "calibration"])
        x = d[d.set == "pairs"].copy(); x["ok"] = (x[["lp_" + l for l in LABELS]].values + off).argmax(1) == x.label.map(LABELS.index)
        w = x.pivot(index="sample_id", columns="version", values="ok").astype(int).join(meta)
        for grp, g in [("all", w)] + [(f"source={s}", g) for s, g in w.groupby("source")] + [(f"label={s}", g) for s, g in w.groupby("label")] + \
                      [(f"annotator={s}", g) for s, g in w.groupby("annotator")]:
            cl, ch = boot((g.original - g.llm).values, rng), boot((g.original - g.human).values, rng); dd = boot((g.llm - g.human).values, rng)
            b01, b10 = int(((g.llm == 1) & (g.human == 0)).sum()), int(((g.llm == 0) & (g.human == 1)).sum())
            fl, fh = set(g.index[(g.original == 1) & (g.llm == 0)]), set(g.index[(g.original == 1) & (g.human == 0)])
            rows.append(dict(model=key, prompt=p, group=grp, n=len(g), original=g.original.mean(), llm=g.llm.mean(), human=g.human.mean(),
                             cost_llm=cl[0], cost_llm_lo=cl[1], cost_llm_hi=cl[2], cost_human=ch[0], cost_human_lo=ch[1], cost_human_hi=ch[2],
                             human_minus_llm_cost=dd[0], diff_lo=dd[1], diff_hi=dd[2],
                             mcnemar_p=binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0,
                             flips_llm=len(fl), flips_human=len(fh), flips_both=len(fl & fh), jaccard=len(fl & fh) / max(1, len(fl | fh))))
    R = pd.DataFrame(rows); R.to_csv(OUT / "behaviour_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 30)
    c = lambda z, v: f"{z[f'cost_{v}']:+.1f} [{z[f'cost_{v}_lo']:+.1f},{z[f'cost_{v}_hi']:+.1f}]"
    A = R[R.group == "all"].copy()
    A["acc orig/llm/human"] = A.apply(lambda z: f"{z.original:.3f} / {z.llm:.3f} / {z.human:.3f}", axis=1)
    A["cost LLM"], A["cost human"] = A.apply(lambda z: c(z, "llm"), axis=1), A.apply(lambda z: c(z, "human"), axis=1)
    A["human - LLM"] = A.apply(lambda z: f"{z.human_minus_llm_cost:+.1f} [{z.diff_lo:+.1f},{z.diff_hi:+.1f}]", axis=1)
    A["shared errors"] = A.apply(lambda z: f"{z.flips_both} of {z.flips_llm}/{z.flips_human} (J {z.jaccard:.2f})", axis=1)
    out.append(f"## Behaviour on {int(A.n.iloc[0])} pairs: cost (points) on LLM vs human rewrites of the same originals [95% CI]")
    out.append(A[["model", "prompt", "acc orig/llm/human", "cost LLM", "cost human", "human - LLM", "mcnemar_p", "shared errors"]].to_string(index=False))
    B = R[(R.group != "all") & (R.prompt == "fewshot6")]
    out.append("\n## Main prompt, by source, label and annotator: cost LLM / cost human (points)")
    out.append(B.assign(cell=B.apply(lambda z: f"{z.cost_llm:+.1f} / {z.cost_human:+.1f}", axis=1)).pivot(index="group", columns="model", values="cell").to_string())
    txt = "\n".join(out); (OUT / "BEHAVIOUR_SUMMARY.txt").write_text(txt + "\n", encoding="utf-8")
    print("=" * 30, "PASTE FROM HERE", "=" * 30); print((OUT / "TEXT_SUMMARY.txt").read_text(encoding="utf-8")); print(txt); print("=" * 30, "PASTE UNTIL HERE", "=" * 30)
    return R


def main_human(H, cal, runs):
    OUT = ROOT / "human_vs_llm"; OUT.mkdir(parents=True, exist_ok=True); print("results ->", OUT)
    H.to_csv(OUT / "human_rewrites_merged.csv", index=False); text_stats(H, OUT)
    J = jobs_h(H, cal); print(len(J), "texts to score per model and prompt", flush=True)
    for key, name, chat, prompts in runs:
        try: run_model(key, name, chat, prompts, J.drop(columns="annotator"), OUT)
        except AssertionError: raise
        except Exception as e: print("FAILED", key, repr(e)[:400], flush=True); gc.collect(); torch.cuda.empty_cache()
    behaviour_summary(OUT, J); return OUT
