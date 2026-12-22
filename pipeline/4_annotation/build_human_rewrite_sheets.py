"""Human-written Gen Z rewrites: sheets for the two annotators.

1,000 originals are drawn from the 2,306 retained pairs (data/restored/pairs.csv): 500 DynaSent and 500 Amazon,
balanced over labels (167 / 167 / 166 per source, seed 20261222). Within every source x label stratum the sampled
sentences are shuffled and dealt alternately (one running count per source), so each annotator gets 500 different sentences (250 per source, labels
balanced). Annotators see only the original and its label, never the LLM rewrite. The rules are the meaning and
sentiment constraints the generator followed, without its marker lists, so the human rewrites are written freely.

    python pipeline/4_annotation/build_human_rewrite_sheets.py   (run scripts/restore_amazon.py first)

Writes work/human_rewrites/GenZ_HumanRewrite_Annotator_{A,B}.xlsx (contain Amazon text: do not commit) and
data/annotations/human_rewrite_key.csv (ids only)."""
from pathlib import Path
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

R = Path(__file__).resolve().parents[2]; OUT = R / "work" / "human_rewrites"; OUT.mkdir(parents=True, exist_ok=True)
SEED, PER_LABEL = 20261222, {"positive": 167, "negative": 167, "neutral": 166}
pairs = pd.read_csv(R / "data" / "restored" / "pairs.csv"); assert pairs.original_sentence.notna().all()
rng = np.random.default_rng(SEED); rows = []
for src in ("DynaSent", "Amazon Reviews 2023"):
    k = 0
    for lab, n in PER_LABEL.items():
        g = pairs[(pairs.source == src) & (pairs.original_sentiment == lab)]
        pick = g.iloc[rng.permutation(len(g))[:n]]
        for r in pick.itertuples():
            rows.append(dict(sample_id=r.sample_id, source=r.source, label=lab, original_sentence=r.original_sentence, annotator="AB"[k % 2])); k += 1
S = pd.DataFrame(rows)
for a in "AB": S.loc[S.annotator == a, "order"] = rng.permutation((S.annotator == a).sum())
S = S.sort_values(["annotator", "order"]).reset_index(drop=True)
S["item"] = S.groupby("annotator").cumcount() + 1
S[["annotator", "item", "sample_id", "source", "label"]].to_csv(R / "data" / "annotations" / "human_rewrite_key.csv", index=False)

RULES = [
    ("What to do", "Rewrite each sentence the way YOU would naturally say it as a Gen Z person texting a friend or posting a casual review. "
                   "Write it yourself, from scratch. Do not use ChatGPT or any other AI tool, and do not look up slang lists."),
    ("1. Keep the meaning", "Keep every fact: products, places, people, numbers, prices, times, quantities. Do not add or drop details, reasons or claims."),
    ("2. Keep the sentiment", "The label column shows the sentiment. Positive stays positive, negative stays negative, neutral stays neutral, "
                              "and the strength stays about the same (mild praise stays mild). Do not add praise or criticism to a neutral sentence. "
                              "If a sentence has both praise and criticism, keep both."),
    ("3. Make it sound Gen Z", "It should read clearly as Gen Z English, not just lowercased or with contractions. Use whatever slang, phrasing and "
                               "grammar feel natural to you; there is no list to follow and no required number of slang words."),
    ("4. No sarcasm or irony", "A positive sentence must sound sincerely positive, and a negative one sincerely negative."),
    ("5. Text only", "No emojis, hashtags, @mentions or links."),
    ("6. One sentence", "One sentence (or two very short ones), about the same length as the original, at most about twice as long."),
    ("7. If you cannot", "If a sentence cannot be rewritten without changing its meaning, leave the rewrite empty and write the reason in the comment column."),
    ("Payment", "One rupee per completed sentence (500 sentences)."),
    ("Privacy", "Please do not share these sentences or your rewrites outside the study."),
]
EX = [("neutral", "The store opens at nine on weekdays.", "store opens at 9 on weekdays btw"),
      ("negative", "My order was wrong and nobody helped.", "they messed up my order and nobody even bothered to help, not it")]
# The two examples are illustrations written for this sheet; neither sentence appears in the dataset.

hdr, wrap = PatternFill("solid", fgColor="DDEBF7"), Alignment(wrap_text=True, vertical="top")
for a in "AB":
    wb = Workbook(); ws = wb.active; ws.title = "Instructions"
    ws["A1"] = f"Gen Z rewriting task - Annotator {a}"; ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = "Please read these rules once before starting. Your rewrites go in the 'Sentences' sheet, column D."
    r = 4
    for t, d in RULES:
        ws.cell(r, 1, t).font = Font(bold=True); ws.cell(r, 2, d).alignment = wrap; r += 1
    r += 1; ws.cell(r, 1, "Examples (only to show the format)").font = Font(bold=True); r += 1
    for lab, o, g in EX:
        ws.cell(r, 1, lab); ws.cell(r, 2, f"{o}  ->  {g}").alignment = wrap; r += 1
    ws.column_dimensions["A"].width = 26; ws.column_dimensions["B"].width = 110
    sh = wb.create_sheet("Sentences"); cols = ["item", "label", "original_sentence", "your_genz_version", "comment"]
    for j, c in enumerate(cols, 1):
        x = sh.cell(1, j, c); x.font = Font(bold=True); x.fill = hdr
    for i, row in enumerate(S[S.annotator == a].itertuples(), 2):
        sh.cell(i, 1, int(row.item)); sh.cell(i, 2, row.label); sh.cell(i, 3, row.original_sentence).alignment = wrap
        sh.cell(i, 4).alignment = wrap; sh.cell(i, 5).alignment = wrap
    for c, w in zip("ABCDE", (7, 10, 70, 70, 30)): sh.column_dimensions[c].width = w
    sh.freeze_panes = "D2"
    f = OUT / f"GenZ_HumanRewrite_Annotator_{a}.xlsx"; wb.save(f); print("written", f, (S.annotator == a).sum(), "rows")
print(pd.crosstab([S.annotator, S.source], S.label))
