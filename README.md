# Not Lost, Just Misread: The Cost of Gen Z English in Language Models' Sentiment Judgements

<p align="center">
  <img src="assets/teaser.png" width="620" alt="A review sentence is classified as positive; its Gen Z rewrite, with the same meaning, is classified as neutral.">
</p>

A sentence can change register without changing what it says. This repository contains the data, code and raw
results of a study that asks what such a change does to a language model's sentiment judgement, where inside the model
the effect arises, and whether it can be repaired. Review sentences are rewritten into Gen Z English with the same
meaning and label, every pair is checked by two Gen Z annotators, and three open model families are compared on the
two versions with behavioural tests, probes, activation patching, attention knockout and targeted fine-tuning.

## Key findings

| | Qwen3-8B | DeepSeek-7B | OLMo-2-7B |
|---|---|---|---|
| Slang cost (accuracy points, DynaSent / Amazon) | 7.5 / 5.0 | 10.6 / 6.8 | -0.3 / 2.0 (n.s.) |
| Slang cost on human-written rewrites, 1,000 originals (LLM rewrites of the same originals) | 2.8 (6.5) | 5.9 (8.5) | -2.0 (0.1), n.s. |
| Sufficiency: held-out errors repaired by patching 32 heads + 4 MLPs (random sets) | 67/70 (32%) | 96/97 (27%) | - |
| Necessity: formal predictions broken by inserting Gen Z activations there (random sets) | 82% (9%) | 94% (6%) | - |
| Specificity: heads shared with the set that carries ordinary formal sentiment (chance ~1) | 26/32 | 24/32 | - |
| Repair: share of the Gen Z accuracy gain recovered by training on formal text alone | 78-91% | 86-89% | - |

1. **There is a cost.** Two of three families lose 3-12 accuracy points on meaning-preserving rewrites, across three
   prompts, base and chat models, Qwen3 from 1.7B to 14B, and decision thresholds refitted on Gen Z text. On rewrites
   written by Gen Z annotators it recurs clearly for DeepSeek and less robustly for Qwen.
2. **The sentiment is not lost.** The original label stays linearly decodable from the states of misread rewrites,
   also when the rewrite contains no polarity slang.
3. **The error passes through the ordinary readout.** A small set of components explains the error, but it is largely
   the set that reads out sentiment for any formal sentence, so the misreading most likely arises upstream of it.
4. **Repair is mostly task tuning.** Fine-tuning these components reduces the cost, but formal text alone recovers
   most of the gain; with the training objective matched, Gen Z text adds at most about two points.

Full tables: [`results/README.md`](results/README.md).

## Dataset

| Source | Positive | Negative | Neutral | Pairs | Gold |
|---|---|---|---|---|---|
| DynaSent (Round 1, Yelp) | 447 | 377 | 329 | 1,153 | 473 |
| Amazon Reviews 2023 | 462 | 398 | 293 | 1,153 | 306 |
| **Total** | **909** | **775** | **622** | **2,306** | **779** |

- **Generation.** Review sentences were rewritten by Claude Sonnet 5.5 under a written specification
  ([`data/generation/rewrite_instructions.md`](data/generation/rewrite_instructions.md)) that keeps facts, polarity and
  strength unchanged.
- **Verification.** Two Gen Z annotators independently rated 3,650 pairs for meaning preservation and authenticity;
  2,306 pass the inclusion rule, and 779 *gold* pairs receive the top rating on both scales.
- **Human-written rewrites.** The same annotators also wrote their own Gen Z versions of 1,000 retained originals.
- **Calibration set.** 300 further DynaSent originals (100 per label), disjoint from the pairs, used only to fit
  decision thresholds.

| Label | Original | Gen Z rewrite |
|---|---|---|
| positive | The beer and pho were great. | the beer and pho lowkey slapped |
| negative | Food came out really slow though. | grub took forever to come out tho |
| neutral | Went here with my family tonight. | brought the fam here tonight |

File formats, annotation columns and agreement statistics: [`data/README.md`](data/README.md).

## Repository layout

```
data/          released pairs, all 5,000 rewrites, annotations, calibration set, rewrite instructions
scripts/       restore_amazon.py: rebuilds the Amazon original sentences from the official release
experiments/   experiment code (src/) and the self-contained Colab notebooks that produced every result
results/       raw outputs of every run (per-sentence scores, probe, patching and repair outputs, summaries)
analysis/      CPU scripts that recompute every reported number from data/ and results/
pipeline/      provenance: how source sentences were sampled, filtered and sent for annotation
assets/        figure used in this README
```

## Reproducing the results

### Setup

```bash
git clone https://github.com/Saathviga9605/genz.git
cd genz
pip install -r requirements.txt     # CPU is enough for the next step
python scripts/restore_amazon.py    # Amazon text is not redistributed; ~200 MB download, checksummed
```

### Recomputing the reported numbers (CPU, about two minutes in total)

Each script reads `data/` and `results/` and prints the corresponding numbers. Only
`dataset_audit_and_breakdowns.py` needs the restored Amazon text.

| Result | Command |
|---|---|
| Annotation agreement and inclusion rule | `python analysis/annotation_agreement.py` |
| Rewrite audit, per-class and per-slang-type costs, error overlap | `python analysis/dataset_audit_and_breakdowns.py` |
| Slang cost, probes, patching, marker knockout, position control, steering | `python analysis/per_source_summary.py dynasent` (and `amazon`) |
| Human check of the Amazon labels | `python analysis/amazon_label_check.py` |
| Slang cost with thresholds refitted on Gen Z text | `python analysis/genz_calibration.py` |
| Human-written vs LLM-written rewrites, with refitted thresholds | `python analysis/human_calibration.py` |
| Component sufficiency, necessity and mean ablation; repair table with paired CIs | `python analysis/repair_and_ablation_summary.py` |
| Component specificity; formal-only repair | `python analysis/controls_summary.py` |
| Objective-matched repair control | `python analysis/kl_matched_summary.py` |

The probe baselines (majority, bag-of-words, shuffled labels) are summarised in
`results/probe_control/SUMMARY.txt`.

### Re-running the models (GPU)

Every file in `results/` was produced by a notebook in [`experiments/notebooks/`](experiments/notebooks). Each
notebook embeds its code and the released data, restores the Amazon text itself, resumes after a disconnect and
downloads a zip of its outputs when it finishes. Open it in Google Colab with an A100 or L4 runtime and choose
*Runtime -> Run all*.

| Notebook | Experiment |
|---|---|
| `01_per_source_{dynasent,amazon}` | Behaviour, probes, patching, marker knockout, position control, register steering |
| `02_robustness` | Base and chat models under three prompts |
| `03_scale` | Qwen3 0.6B-14B and OLMo-2 7B/13B |
| `04_repair_{qwen3_8b,deepseek_7b}` | Attribution patching, component selection and validation, steering and LoRA repair |
| `05_circuit_ablation` | Necessity, preservation and mean-ablation tests |
| `06_probe_control` | Probe baselines |
| `07_controls_{qwen3_8b,deepseek_7b}` | Component specificity; formal-only repair |
| `08_human_vs_llm` | Human-written vs LLM-written rewrites (requires the human-written rewrites, see below) |
| `09_kl_matched_{qwen3_8b,deepseek_7b}` | Objective-matched repair control |

Hardware, run times and settings are listed in [`experiments/README.md`](experiments/README.md). To check the code
without a GPU, set `LOCAL=1`: each module then runs a small smoke test with Qwen3-0.6B on CPU. After changing
`experiments/src/` or `data/`, rebuild the notebooks with `python experiments/build_notebooks.py`.

## Experimental settings

- **Models.** Qwen3-8B-Base, DeepSeek-LLM-7B-base and OLMo-2-1124-7B, their chat/instruct variants, the Qwen3 base
  series from 0.6B to 14B and OLMo-2 13B, all from the Hugging Face Hub in bf16.
- **Prediction.** The argmax over the log-probabilities of the first tokens of " positive", " negative" and
  " neutral" after a six-shot prompt, plus per-label offsets fitted on the 300 calibration sentences (grid -8 to 8,
  step 0.25, maximising balanced accuracy). Offsets are never fitted on the pairs.
- **Statistics.** Paired bootstrap intervals (5,000 resamples), McNemar's test and Wilson intervals.
- **Determinism.** All seeds are fixed (0 unless stated). Repair runs use seeds 0-2 on a 70/30 split of 1,614 / 692
  pairs.

## Data licences

- **DynaSent** pairs are released under CC BY 4.0, following the source.
- **Amazon Reviews 2023** has no licence assigned and is provided by its maintainers for research purposes. This
  repository therefore contains no Amazon review text: Amazon pairs ship with the Gen Z rewrite, the label and the source
  sentence id, and `scripts/restore_amazon.py` recovers the original sentence from the official files. Use the restored
  text under the dataset's own terms.
- The Gen Z rewrites were generated with Claude Sonnet 5.5 and verified by two annotators.
- The human-written rewrites are not included in this release; `data/annotations/human_rewrite_key.csv` lists which
  originals each annotator rewrote, and `results/human_vs_llm/` holds the model scores on them.
