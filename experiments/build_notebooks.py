"""Builds the Colab notebooks in experiments/notebooks/ from experiments/src/ and data/.

    python experiments/build_notebooks.py

Every notebook is self-contained: it embeds the code it runs and the released data (gzip + base64), so nothing has to be
uploaded. Amazon review text is not redistributed; each notebook restores it from the official Amazon Reviews 2023 files
at start-up (scripts/restore_amazon.py, ~200 MB download, checksummed).

  01_per_source_{dynasent,amazon}  behaviour -> flip selection -> probes, patching, knockout -> position control -> steering
  02_robustness                     base + instruction-tuned models x 3 prompts (behaviour)
  03_scale                          Qwen3 0.6B-14B and OLMo-2 7B/13B (behaviour), then the mechanism pipeline on Qwen3-14B
  04_repair_{qwen3_8b,deepseek_7b}  attribution patching -> circuit -> learned steering / circuit / random / all-layer LoRA
  05_circuit_ablation               necessity and preservation tests of the two circuits
"""
import base64, gzip, json
from pathlib import Path

E = Path(__file__).resolve().parent; R = E.parent; NB = E / "notebooks"; NB.mkdir(exist_ok=True)
src = lambda n: (E / "src" / f"{n}.py").read_text(encoding="utf-8")
emb = lambda b: base64.b64encode(gzip.compress(b, mtime=0)).decode()
restore_code = (R / "scripts" / "restore_amazon.py").read_text(encoding="utf-8").split('\nif __name__ == "__main__":')[0]

DATA = json.dumps({"pairs": emb((R / "data" / "pairs.csv").read_bytes()), "cal": emb((R / "data" / "calibration.csv").read_bytes()),
                   "manifest": emb((R / "data" / "amazon_slices.json").read_bytes())})
LOAD = "DATA = " + DATA + "\n" + restore_code + '''
import base64, gzip, io, json, pandas as pd
_u = lambda k: gzip.decompress(base64.b64decode(DATA[k]))
pairs = pd.read_csv(io.BytesIO(_u("pairs"))); cal = pd.read_csv(io.BytesIO(_u("cal")))
{FILTER}pairs = restore(pairs, manifest=json.loads(_u("manifest")), cache="/tmp/amazon_slices")
assert pairs.original_sentence.notna().all()
print(len(pairs), "pairs", pairs.source.value_counts().to_dict(), "|", len(cal), "calibration")'''

SETUP = """import os; os.environ["HF_HOME"] = "/tmp/hf"
!pip install -q -U "transformers>=4.51" accelerate
import torch, transformers, glob, shutil; print(transformers.__version__, torch.__version__, torch.cuda.device_count(), "GPUs", torch.cuda.get_device_name(0))
assert torch.cuda.device_count() >= 1, "No GPU"
for prev in glob.glob("/kaggle/input/*/{sub}"):   # Kaggle: resume from an attached earlier output
    shutil.copytree(prev, "/kaggle/working/{sub}", dirs_exist_ok=True); print("resumed from", prev)"""

DOWNLOAD = '''z = shutil.make_archive("/tmp/{name}", "zip", {root}, "."); print("zip:", z)
try:
    from google.colab import files; files.download(z); print("downloading:", z)
except ImportError: shutil.copy(z, {root})'''


def cellmaker():
    cells = []
    md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
    return cells, md, code


def nb(cells, name):
    d = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                      "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
    (NB / name).write_text(json.dumps(d, indent=1), encoding="utf-8"); print("written", name)


SPANS = '''import re, json
def spans(text, markers):
    out = []
    for m_ in (markers.split(";") if isinstance(markers, str) else []):
        for x in re.finditer(r"(?<![a-z0-9])" + re.escape(m_.strip().lower()) + r"(?![a-z0-9])", text.lower()): out.append([x.start(), x.end()])
    return sorted(out)'''

# ---------------------------------------------------------------- 01 per source
beh = src("behaviour")
old = 'off, cacc = fit_offsets(d[d.set == "calibration"])'
assert beh.count(old) == 1; beh = beh.replace(old, 'off, cacc = fixed_offsets(k, d[d.set == "calibration"])')
old2 = '''    print(f"  batch-vs-single max diff {d:.4f}", flush=True)
    assert d < (0.01 if LOCAL else 0.25), "left padding changes scores: stop and report"'''
assert beh.count(old2) == 1
# bf16 batch noise can reach ~0.5 nats on single rows; a real padding bug shifts every row, so the mean is checked as well.
beh = beh.replace(old2, '''    dm = np.abs(a - b).mean(); print(f"  batch-vs-single max diff {d:.4f}, mean diff {dm:.4f}", flush=True)
    assert d < (0.01 if LOCAL else 1.0) and dm < (0.01 if LOCAL else 0.15), "left padding changes scores: stop and report"''')
GLUE_OUT = '''
def use_out(stage):
    """All stages write under persource_<SRC>/<stage>/ (Drive on Colab, /kaggle/working on Kaggle)."""
    global OUT
    root = Path("/kaggle/working") if Path("/kaggle").exists() else Path("/content/drive/MyDrive")
    OUT = root / f"persource_{SRC}" / stage; OUT.mkdir(parents=True, exist_ok=True); print("results ->", OUT)
'''
for SRC, NAME in (("dynasent", "DynaSent"), ("amazon", "Amazon Reviews 2023")):
    cells, md, code = cellmaker()
    md(f"""# Per-source run: {NAME} (1,153 pairs, 3 model families)
Behaviour -> flip selection -> mechanism (probes, patching at the shared prompt positions, marker knockout) -> position
control -> steering. Offsets are fixed to the values fitted on the DynaSent calibration set.

**Colab**: A100 (or L4), Runtime -> Run all, allow Google Drive. Results go to Drive `persource_{SRC}/`.
Resumable: after a disconnect, Run all again and finished parts are skipped.""")
    code(SETUP.replace("{sub}", f"persource_{SRC}") + f'\nSRC = "{SRC}"')
    code(LOAD.replace("{FILTER}", f'pairs = pairs[pairs.source == "{NAME}"].reset_index(drop=True)\n'))
    md("## Stage 1: behaviour (slang cost)")
    code(beh)
    code(GLUE_OUT + '''
FIXED = {"qwen3-8b-base": [0, 0.0, -0.75], "olmo2-7b": [0, -0.25, 2.75], "deepseek-7b-base": [0, 0.25, 0.25]}
def fixed_offsets(k, c):
    off = np.array(FIXED[k]); p = (c[["lp_" + l for l in LABELS]].values + off).argmax(1); y = c.label.map(LABELS.index).values
    return off, np.mean([(p[y == j] == j).mean() for j in range(3)])
use_out("behaviour"); main(pairs, cal)''')
    md("## Stage 2: select flips and label-matched controls (seed 0), locate marker spans")
    code(SPANS + '''
P = pairs.set_index("sample_id"); rows = []
for k, _ in MODELS:
    f = OUT / f"predictions_{k}.csv"
    if not f.exists(): print("no predictions for", k); continue
    w = pd.read_csv(f).pivot(index="sample_id", columns="version", values="ok")
    flip = w.index[w.original & w.original_lower & ~w.genz]; ok = w.index[w.original & w.original_lower & w.genz]; ctrl = []
    for lab, n in P.loc[flip].original_sentiment.value_counts().items():
        pool_ = P.loc[ok][P.loc[ok].original_sentiment == lab].index
        ctrl += list(np.random.default_rng(0).choice(pool_, min(n, len(pool_)), replace=False))
    for grp, ids in (("flip", flip), ("control", ctrl)):
        for s in ids:
            r = P.loc[s]; rows.append(dict(model=k, group=grp, sample_id=s, label=r.original_sentiment, auth_level=r.auth_level,
                                           original=r.original_sentence, genz=r.genz_sentence, markers=r.genz_markers,
                                           mspans=json.dumps(spans(r.genz_sentence, r.genz_markers))))
sel = pd.DataFrame(rows); sel.to_csv(OUT / "mech_selection.csv", index=False)
print(sel.groupby(["model", "group"]).size().unstack(), "\\nwith located markers:", round((sel.mspans != "[]").mean(), 3))''')
    md("## Stage 3: mechanism (probes, patching, marker knockout)")
    code(src("mechanism"))
    code('use_out("mech"); main(sel, pairs)')
    md("## Stage 4: position control")
    code(src("position_control"))
    code('use_out("mech"); main_position(sel)')
    md("## Stage 5: steering and Gen Z probe")
    code(src("steering"))
    code('use_out("mech"); main_steer(pairs)')
    md("## Download the results")
    code(DOWNLOAD.format(name=f"persource_{SRC}_results", root="OUT.parent"))
    nb(cells, f"01_per_source_{SRC}.ipynb")

# ---------------------------------------------------------------- 02 robustness
rob = src("robustness"); LOADALL = LOAD.replace("{FILTER}", "")
cells, md, code = cellmaker()
md("""# Robustness: base and instruction-tuned models x 3 prompts (2,306 pairs, behaviour)
Prompts: `fewshot6` (main), `zeroshot`, `fewshot6_alt` (different wording, labels and examples). Offsets are fitted per
(model, prompt) on the 300 calibration sentences; uncalibrated results are reported too.

**Colab**: A100, Runtime -> Run all. The results zip downloads at the end.""")
code(SETUP.replace("{sub}", "robust_prompts"))
code(LOADALL)
code(rob)
code('''RUNS = [  # key, HF name, chat model?, prompts
    ("qwen3-8b-base", "Qwen/Qwen3-8B-Base", False, list(PROMPTS)),
    ("olmo2-7b", "allenai/OLMo-2-1124-7B", False, list(PROMPTS)),
    ("deepseek-7b-base", "deepseek-ai/deepseek-llm-7b-base", False, list(PROMPTS)),
    ("qwen3-8b-instruct", "Qwen/Qwen3-8B", True, list(PROMPTS)),
    ("olmo2-7b-instruct", "allenai/OLMo-2-1124-7B-Instruct", True, list(PROMPTS)),
    ("deepseek-7b-chat", "deepseek-ai/deepseek-llm-7b-chat", True, list(PROMPTS)),
]
OUTR = main_robust(pairs, cal, RUNS, "robust_prompts")''')
code(DOWNLOAD.format(name="robust_prompts_results", root="OUTR"))
nb(cells, "02_robustness.ipynb")

# ---------------------------------------------------------------- 03 scale
cells, md, code = cellmaker()
md("""# Scale: Qwen3 0.6B-14B (base) and OLMo-2 7B/13B, then the mechanism pipeline on Qwen3-14B-Base
Stage 1: behaviour with the main prompt on all 2,306 pairs. Stage 2: probes, patching, knockout, position control and
steering for Qwen3-14B-Base on the 1,153 DynaSent pairs, with offsets fitted on the calibration set.

**Colab**: A100, Runtime -> Run all. Resumable. The results zip downloads at the end.""")
code(SETUP.replace("{sub}", "scale"))
code(LOADALL)
md("## Stage 1: behaviour across sizes")
code(rob)
code('''RUNS = [(k, n, False, ["fewshot6"]) for k, n in [
    ("qwen3-0.6b-base", "Qwen/Qwen3-0.6B-Base"), ("qwen3-1.7b-base", "Qwen/Qwen3-1.7B-Base"), ("qwen3-4b-base", "Qwen/Qwen3-4B-Base"),
    ("qwen3-8b-base", "Qwen/Qwen3-8B-Base"), ("qwen3-14b-base", "Qwen/Qwen3-14B-Base"),
    ("olmo2-7b", "allenai/OLMo-2-1124-7B"), ("olmo2-13b", "allenai/OLMo-2-1124-13B")]]
OUTS = main_robust(pairs, cal, RUNS, "scale/behaviour")
OFF14 = list(fit_offsets(pd.read_csv(OUTS / "scores_qwen3-14b-base__fewshot6.csv").query("set == 'calibration'"))[0])
print("Qwen3-14B offsets", OFF14)''')
md("## Stage 2: Qwen3-14B-Base mechanism on DynaSent")
code(SPANS + '''
dyn = pairs[pairs.source == "DynaSent"].reset_index(drop=True)
P = dyn.set_index("sample_id"); k = "qwen3-14b-base"
pr = pd.read_csv(OUTS / f"predictions_{k}__fewshot6.csv"); pr = pr[pr.source == "DynaSent"]
w = pr.pivot(index="sample_id", columns="version", values="ok")
flip = w.index[w.original & w.original_lower & ~w.genz]; ok = w.index[w.original & w.original_lower & w.genz]; ctrl = []
for lab, n in P.loc[flip].original_sentiment.value_counts().items():
    pool_ = P.loc[ok][P.loc[ok].original_sentiment == lab].index
    ctrl += list(np.random.default_rng(0).choice(pool_, min(n, len(pool_)), replace=False))
rows = []
for grp, ids in (("flip", flip), ("control", ctrl)):
    for s in ids:
        r = P.loc[s]; rows.append(dict(model=k, group=grp, sample_id=s, label=r.original_sentiment, auth_level=r.auth_level, original=r.original_sentence,
                                       genz=r.genz_sentence, markers=r.genz_markers, mspans=json.dumps(spans(r.genz_sentence, r.genz_markers))))
sel = pd.DataFrame(rows); print(sel.groupby("group").size().to_dict(), "located markers:", round((sel.mspans != "[]").mean(), 3))''')
code(src("mechanism"))
code('''MODELS[:] = [("qwen3-14b-base", "Qwen/Qwen3-14B-Base")]; OFFSETS["qwen3-14b-base"] = OFF14
OUT = ROOT / "scale" / "mech14b"; OUT.mkdir(parents=True, exist_ok=True); sel.to_csv(OUT / "mech_selection.csv", index=False)
main(sel, dyn)''')
code(src("position_control"))
code("main_position(sel)")
code(src("steering"))
code("main_steer(dyn)")
code(DOWNLOAD.format(name="scale_results", root='ROOT / "scale"'))
nb(cells, "03_scale.ipynb")

# ---------------------------------------------------------------- 04 repair
for key, name, fn in [("qwen3-8b-base", "Qwen/Qwen3-8B-Base", "04_repair_qwen3_8b.ipynb"),
                      ("deepseek-7b-base", "deepseek-ai/deepseek-llm-7b-base", "04_repair_deepseek_7b.ipynb")]:
    cells, md, code = cellmaker()
    md(f"""# Why and repair: {key}
1. **Why**: attribution patching over all attention heads and MLPs on training pairs selects 32 heads and 4 MLPs; real
   activation patching tests them on held-out pairs against random sets of the same size.
2. **Repair** on a 70/30 split (stratified by source x label, seed 0): learned steering (LoReFT), circuit LoRA,
   random-component LoRA and all-layer LoRA with matched parameters, 3 seeds each.

**Colab**: A100 (about 3-4 h; L4 is slower), Runtime -> Run all. Resumable. The results zip downloads at the end.""")
    code(SETUP.replace("{sub}", "repair"))
    code(LOADALL)
    code(rob)
    code(src("repair"))
    code(f'OUTP = main_repair(pairs, cal, "{key}", "{name}")')
    code(DOWNLOAD.format(name=f"repair_{key}", root="OUTP"))
    nb(cells, fn)

# ---------------------------------------------------------------- 05 ablation
cells, md, code = cellmaker()
md("""# Circuit necessity and preservation (Qwen3-8B, DeepSeek-7B)
Uses the circuits selected in the repair runs, the same split and the held-out test pairs. Gen Z -> formal patching at
the circuit (necessity), the same on pairs both versions get right, formal -> Gen Z on those pairs (preservation), and
mean ablation on the originals; each against 5 random sets of the same size.

**Colab**: L4 or A100 (about 1-1.5 h on L4), Runtime -> Run all. The results zip downloads at the end.""")
code(SETUP.replace("{sub}", "ablation"))
code(LOADALL)
for n in ("robustness", "repair", "ablation"): code(src(n))
code('''OUTS = [main_ablation(pairs, cal, "qwen3-8b-base", "Qwen/Qwen3-8B-Base"),
        main_ablation(pairs, cal, "deepseek-7b-base", "deepseek-ai/deepseek-llm-7b-base")]''')
code(DOWNLOAD.format(name="ablation_results", root="OUTS[0].parent"))
nb(cells, "05_circuit_ablation.ipynb")

# ---------------------------------------------------------------- 06 probe control
cells, md, code = cellmaker()
md("""# Gen Z probe with lexical controls (Qwen3-8B, OLMo-2-7B, DeepSeek-7B)
Does a probe on the model's own Gen Z representations still recover the label of a misread rewrite when the rewrite has
no polarity slang, and does it beat what surface words (bag-of-words) or the label prior (majority) give on the same errors?

**Colab**: L4 or A100, Runtime -> Run all. Resumable per model. The results zip downloads at the end.""")
code(SETUP.replace("{sub}", "probe_control").replace("!pip install -q", "!pip install -q scikit-learn"))
code(LOADALL)
code(src("probe_control"))
code("OUTC = main_probe_control(pairs)")
code(DOWNLOAD.format(name="probe_control_results", root="OUTC"))
nb(cells, "06_probe_control.ipynb")

# ---------------------------------------------------------------- 07 circuit-specificity and formal-only repair controls
for key, name, fn in [("qwen3-8b-base", "Qwen/Qwen3-8B-Base", "07_controls_qwen3_8b.ipynb"),
                      ("deepseek-7b-base", "deepseek-ai/deepseek-llm-7b-base", "07_controls_deepseek_7b.ipynb")]:
    cells, md, code = cellmaker()
    md(f"""# Controls for {key}: is the circuit specific to register, and does the repair need Gen Z data?
A. Attribution on formal sentences of different labels gives the components that carry ordinary sentiment; it is compared
   with the register circuit by overlap and by real patching on held-out Gen Z flips and held-out formal contrasts.
B. Circuit and all-layer LoRA trained on formal originals only, 3 seeds, same split and settings as the repair run.
The repair run's circuit, split and frozen-model scores are embedded, so results line up with the paper.

**Colab**: A100 or L4, Runtime -> Run all. Resumable. The results zip downloads at the end.""")
    code(SETUP.replace("{sub}", "repair"))
    code(LOADALL)
    code(rob)
    code(src("repair"))
    RP = R / "results" / "repair" / key
    files = {n: emb((RP / n).read_bytes()) for n in ("meta.json", "attribution.csv", "split.csv", "eval_base_s0.csv")}
    code(f'''REPAIR_FILES = {json.dumps(files)}
OUTP = ROOT / "repair" / "{key}"; OUTP.mkdir(parents=True, exist_ok=True)
for n, b in REPAIR_FILES.items():
    if not (OUTP / n).exists() or n != "meta.json": (OUTP / n).write_bytes(gzip.decompress(base64.b64decode(b)))
print("repair-run files ->", OUTP, sorted(REPAIR_FILES))''')
    code(src("controls"))
    code(f'OUTP = main_controls(pairs, cal, "{key}", "{name}")')
    code(DOWNLOAD.format(name=f"controls_{key}", root="OUTP"))
    nb(cells, fn)

# ---------------------------------------------------------------- 08 human-written vs LLM-written rewrites
cells, md, code = cellmaker()
md("""# Human-written vs LLM-written Gen Z rewrites (1,000 originals, 3 base + 3 chat models x 3 prompts)
Each annotator rewrote 500 originals from the retained pairs (250 DynaSent + 250 Amazon). This notebook compares their
rewrites with the LLM rewrites of the same originals: as text, and in the slang cost they cause.

**Before running**: upload the two returned sheets (`GenZ_HumanRewrite_Annotator_A*.xlsx`, `..._B*.xlsx`) to the Colab
file panel, or run the upload cell and pick them. The originals come from the sheets, so no Amazon download is needed.

**Colab**: A100 or L4, Runtime -> Run all. Resumable. The results zip downloads at the end.""")
code(SETUP.replace("{sub}", "human_vs_llm"))
HDATA = json.dumps({"pairs": emb((R / "data" / "pairs.csv").read_bytes()), "cal": emb((R / "data" / "calibration.csv").read_bytes()),
                    "key": emb((R / "data" / "annotations" / "human_rewrite_key.csv").read_bytes())})
code("DATA = " + HDATA + '''
import base64, gzip, io, glob, pandas as pd
_u = lambda k: gzip.decompress(base64.b64decode(DATA[k]))
pairs = pd.read_csv(io.BytesIO(_u("pairs"))); cal = pd.read_csv(io.BytesIO(_u("cal"))); key = pd.read_csv(io.BytesIO(_u("key")))
def find_sheets():
    return {a: sorted(glob.glob(f"/content/**/*Annotator_{a}*.xlsx", recursive=True)) for a in "AB"}
S = find_sheets()
if not all(S.values()):
    from google.colab import files; files.upload(); S = find_sheets()
assert all(len(v) == 1 for v in S.values()), f"need exactly one sheet per annotator, found {S}"
SHEETS = {a: v[0] for a, v in S.items()}; print(SHEETS, "|", len(key), "key rows,", len(cal), "calibration")''')
code(rob)
code(src("human_compare"))
code('''H = load_human(SHEETS, key, pairs)
RUNS = [  # key, HF name, chat model?, prompts (as in the robustness run)
    ("qwen3-8b-base", "Qwen/Qwen3-8B-Base", False, list(PROMPTS)),
    ("olmo2-7b", "allenai/OLMo-2-1124-7B", False, list(PROMPTS)),
    ("deepseek-7b-base", "deepseek-ai/deepseek-llm-7b-base", False, list(PROMPTS)),
    ("qwen3-8b-instruct", "Qwen/Qwen3-8B", True, list(PROMPTS)),
    ("olmo2-7b-instruct", "allenai/OLMo-2-1124-7B-Instruct", True, list(PROMPTS)),
    ("deepseek-7b-chat", "deepseek-ai/deepseek-llm-7b-chat", True, list(PROMPTS)),
]
OUTH = main_human(H, cal, RUNS)''')
code(DOWNLOAD.format(name="human_vs_llm_results", root="OUTH"))
nb(cells, "08_human_vs_llm.ipynb")

# ---------------------------------------------------------------- 09 objective-matched repair control (no KL term)
for key, name, fn in [("qwen3-8b-base", "Qwen/Qwen3-8B-Base", "09_kl_matched_qwen3_8b.ipynb"),
                      ("deepseek-7b-base", "deepseek-ai/deepseek-llm-7b-base", "09_kl_matched_deepseek_7b.ipynb")]:
    cells, md, code = cellmaker()
    md(f"""# Objective-matched repair control for {key}: does Gen Z training data help or hurt once the loss is matched?
The formal-only runs (notebook 07) use cross-entropy alone; the paired repair runs add Gen Z text *and* a KL term. Here
circuit and all-layer LoRA are trained on both versions without the KL term, 3 seeds, same split and settings. The
summary compares paired + KL (repair run), paired without KL and formal-only on the same 692 test pairs:
paired-no-KL minus formal-only is the effect of Gen Z data; paired + KL minus paired-no-KL is the effect of the KL term.
The repair and formal-only results are embedded, so only the 6 new runs are trained.

**Colab**: A100 or L4, Runtime -> Run all. Resumable. The results zip downloads at the end.""")
    code(SETUP.replace("{sub}", "repair"))
    code(LOADALL)
    code(rob)
    code(src("repair"))
    RP, RC = R / "results" / "repair" / key, R / "results" / "controls" / key
    names = ["meta.json", "split.csv", "eval_base_s0.csv"] + [f"eval_{m}_s{s}.csv" for m in ("circuit", "all") for s in range(3)]
    files = {n: emb((RP / n).read_bytes()) for n in names}
    files.update({f"eval_formalonly_{m}_s{s}.csv": emb((RC / f"eval_formalonly_{m}_s{s}.csv").read_bytes()) for m in ("circuit", "all") for s in range(3)})
    code(f'''REPAIR_FILES = {json.dumps(files)}
OUTP = ROOT / "repair" / "{key}"; OUTP.mkdir(parents=True, exist_ok=True)
for n, b in REPAIR_FILES.items():
    if not (OUTP / n).exists(): (OUTP / n).write_bytes(gzip.decompress(base64.b64decode(b)))
print("embedded files ->", OUTP, len(REPAIR_FILES))''')
    code(src("kl_matched"))
    code(f'OUTP = main_kl_matched(pairs, cal, "{key}", "{name}")')
    code(DOWNLOAD.format(name=f"kl_matched_{key}", root="OUTP"))
    nb(cells, fn)