# Not Lost, Just Misread: The Cost of Gen Z English in Language Models' Sentiment Judgements

Code, data and results for a study of what happens to a language model's sentiment judgement when a sentence is
rewritten into Gen Z English without changing its meaning, where inside the model the effect arises, and whether it
can be repaired.

**Dataset.** 2,306 meaning-preserving pairs (1,153 DynaSent, 1,153 Amazon Reviews 2023), each a review sentence and
its Gen Z rewrite, accepted by two Gen Z annotators out of 3,650 annotated pairs. For comparison, the same annotators
also wrote their own Gen Z versions of 1,000 retained originals.

**Findings in brief.**

| | Qwen3-8B | DeepSeek-7B | OLMo-2-7B |
|---|---|---|---|
| Slang cost (accuracy points, DynaSent / Amazon) | 7.5 / 5.0 | 10.6 / 6.8 | -0.3 / 2.0 (n.s.) |
| Slang cost on human-written rewrites, 1,000 originals (LLM rewrites of the same originals) | 2.8 (6.5) | 5.9 (8.5) | -2.0 (0.1), n.s. |
| Circuit sufficiency: held-out errors repaired by patching 32 heads + 4 MLPs (random sets) | 67/70 (32%) | 96/97 (27%) | - |
| Circuit necessity: formal predictions broken by inserting Gen Z activations there (random sets) | 82% (9%) | 94% (6%) | - |
| Circuit specificity: heads shared with the set that carries ordinary formal sentiment (chance ~1) | 26/32 | 24/32 | - |
| Repair: share of the Gen Z accuracy gain recovered by training on formal text alone (objective-matched) | 78-91% | 86-89% | - |

The cost holds across three prompts, in instruction-tuned models, in Qwen3 from 1.7B to 14B and after refitting the
decision thresholds on Gen Z text. On human-written rewrites it recurs clearly for DeepSeek and less robustly for Qwen.
The original label stays linearly decodable in misread rewrites, even without polarity slang. The components that
explain the error are largely the model's ordinary sentiment readout, so the misreading most likely arises upstream of
it. Fine-tuning reduces the cost, but most of the gain is ordinary task tuning; with the training objective matched,
Gen Z text adds at most about two points. Full numbers: [`results/README.md`](results/README.md).

## Repository layout

```
data/            released pairs, all 5,000 rewrites, annotations, calibration set, rewrite instructions  -> data/README.md
scripts/         restore_amazon.py: rebuilds the Amazon original sentences from the official files
experiments/     experiment code (src/) and the self-contained Colab notebooks that produced the results  -> experiments/README.md
results/         raw outputs of every run reported in the paper                                           -> results/README.md
analysis/        scripts that turn data/ and results/ into the numbers in the paper (CPU only)
pipeline/        provenance: how the source sentences were sampled, filtered and sent for annotation       -> pipeline/README.md
```

## Quick start

```bash
pip install -r requirements.txt

# 1. Amazon review text is not redistributed. Rebuild it from Amazon Reviews 2023 (~200 MB download, checksummed):
python scripts/restore_amazon.py                     # -> data/restored/{pairs,rewrites}.csv

# 2. Reproduce the paper's numbers from the released results (CPU, seconds):
python analysis/annotation_agreement.py              # agreement over 3,650 pairs; inclusion rule -> 2,306 pairs, 779 gold
python analysis/dataset_audit_and_breakdowns.py      # rewrite audit, per-class results, breakdowns, error overlap
python analysis/per_source_summary.py dynasent       # behaviour, probes, patching, knockout, position control, steering
python analysis/per_source_summary.py amazon
python analysis/amazon_label_check.py                # human check of the Amazon labels
python analysis/repair_and_ablation_summary.py       # repair table with paired CIs; circuit necessity and preservation
python analysis/genz_calibration.py                  # slang cost with decision thresholds refitted on Gen Z text
python analysis/controls_summary.py                  # circuit specificity; formal-only repair
python analysis/kl_matched_summary.py                # objective-matched repair control (no KL term)
python analysis/human_calibration.py                 # human vs LLM rewrites, with refitted thresholds
```

To re-run an experiment, open the matching notebook in `experiments/notebooks/` in Google Colab (GPU runtime) and use
**Runtime -> Run all**. Each notebook embeds its code and data and restores the Amazon text itself; see
[`experiments/README.md`](experiments/README.md) for hardware and run times.

## Models

Qwen3-8B-Base, DeepSeek-LLM-7B-base and OLMo-2-1124-7B (base), their chat/instruct variants, Qwen3 0.6B-14B base and
OLMo-2 13B, all from the Hugging Face Hub in bf16. Predictions are the argmax over the log-probabilities of the first
tokens of " positive", " negative" and " neutral" after a six-shot prompt, plus per-label offsets fitted on 300 held-out
DynaSent sentences. All seeds are fixed (0 unless stated).

## Data licences

- **DynaSent** pairs are released under CC BY 4.0, following the source.
- **Amazon Reviews 2023** has no licence assigned and is provided by its maintainers for research purposes. This
  repository therefore contains no Amazon review text: Amazon pairs ship with the Gen Z rewrite, the label and the source
  sentence id, and `scripts/restore_amazon.py` recovers the original sentence from the official files. Use the restored
  text under the dataset's own terms.
- The Gen Z rewrites were generated with Claude Sonnet 5.5 and verified by two annotators.
- The human-written rewrites are not included in this release; `data/annotations/human_rewrite_key.csv` lists which
  originals each annotator rewrote, and `results/human_vs_llm/` holds the model scores on them.

## Citation

Paper under review. A citation will be added on publication.
