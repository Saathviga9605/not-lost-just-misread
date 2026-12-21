"""Build the 2,000-pair annotation set (master + annotator A/B) from the frozen dataset.

Uses the pilot workbooks as templates so layout, dropdowns and instructions match.
Pilot rows are excluded. Sampling is stratified by source x sentiment x split.
Requires openpyxl. Run from the project root.
"""
import csv, random
from collections import Counter, defaultdict
from copy import copy
from pathlib import Path
from openpyxl import load_workbook

SEED, N = 20261213, 2000
PILOT, OUT = Path("data/pilot_75"), Path("data/annotation_2000")
SOURCE = Path("data/processed/final/genz_dataset_final.csv")


def allocate(total, sizes):
    """Largest-remainder proportional allocation; ties resolved by key order."""
    whole = sum(sizes.values())
    out = {k: total * v // whole for k, v in sizes.items()}
    order = sorted(sizes, key=lambda k: (-(total * sizes[k] % whole), k))
    for k in order[: total - sum(out.values())]:
        out[k] += 1
    return out


def sample():
    ws = load_workbook(PILOT / "GenZ_Pilot_75_Master.xlsx")["Pilot_Master"]
    pilot = {str(r[0]) for r in ws.iter_rows(min_row=2, min_col=2, max_col=2, values_only=True)}
    with open(SOURCE, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    strata, full = defaultdict(list), Counter()
    for r in rows:
        k = (r["source_dataset"], r["sentiment"], r["split"])
        full[k] += 1
        if r["row_id"] not in pilot:
            strata[k].append(r)
    # 1000 per source; 333/334 per sentiment within source, so sentiments total 667/667/666
    quota = {("Amazon Reviews 2023", "negative"): 334, ("Amazon Reviews 2023", "neutral"): 333,
             ("Amazon Reviews 2023", "positive"): 333, ("DynaSent", "negative"): 333,
             ("DynaSent", "neutral"): 333, ("DynaSent", "positive"): 334}
    rng, picked = random.Random(SEED), []
    for (src, sent), q in quota.items():
        sizes = {s: full[(src, sent, s)] for s in ("train", "validation", "test")}
        for split, n in allocate(q, sizes).items():
            picked += rng.sample(strata[(src, sent, split)], n)
    rng.shuffle(picked)
    assert len(picked) == N
    return [{**r, "sample_id": f"S{i:04d}", "row_id": int(r["row_id"]),
             "original_sentiment": r["sentiment"], "genz_markers": r["genz_markers"] or None}
            for i, r in enumerate(picked, 1)]


def fill(ws, rows, annotator=None):
    """Replace the pilot data rows, carrying over row-2 styles and dropdowns."""
    ws["A1"] = "sample_id"
    head = [c.value for c in ws[1]]
    styles = [copy(c._style) for c in ws[2]]
    for i in [i for i in ws.row_dimensions if i > 1]:
        del ws.row_dimensions[i]
    for i, r in enumerate(rows, 2):
        for j, name in enumerate(head, 1):
            c = ws.cell(i, j)
            c.value = annotator if name == "annotator_id" else r.get(name)
            c._style = copy(styles[j - 1])
    last = len(rows) + 1
    ws.auto_filter.ref = f"A1:{ws.cell(1, len(head)).column_letter}{last}"
    for dv in ws.data_validations.dataValidation:
        col = str(dv.sqref).split(":")[0].rstrip("0123456789")
        dv.sqref = type(dv.sqref)(f"{col}2:{col}{last}")


def main():
    rows = sample()
    OUT.mkdir(parents=True, exist_ok=True)
    targets = [OUT / f"GenZ_2000_{n}.xlsx" for n in ("Master", "Annotator_A", "Annotator_B")]
    existing = [str(t) for t in targets if t.exists()]
    if existing:  # never clobber files that may hold annotations
        raise SystemExit(f"Refusing to overwrite: {existing}")

    wb = load_workbook(PILOT / "GenZ_Pilot_75_Master.xlsx")
    wb["Pilot_Master"].title = "Master"
    fill(wb["Master"], rows)
    fill(wb["Annotator_View"], rows)
    wb.save(targets[0])

    for who, target in zip("AB", targets[1:]):
        wb = load_workbook(PILOT / f"GenZ_Pilot_Annotator_{who}.xlsx")
        fill(wb["Annotation"], rows, who)
        for row in wb["Instructions"].iter_rows(max_col=2):
            if row[0].value == "Pilot":
                row[0].value = "Main set"
                row[1].value = (f"These {N:,} pairs are the main annotation set; none of the pilot pairs are repeated. "
                                "Please annotate independently and do not discuss items with the other annotator. Feedback on "
                                "unclear cases or guidelines is welcome after independent annotation is complete.")
        wb.save(target)


if __name__ == "__main__":
    main()
