# Experiments

All model runs were done in Google Colab (A100 or L4) in bf16. Each notebook in `notebooks/` is self-contained: it
embeds the code from `src/` and the released data, restores the Amazon text from the official files at start-up, and
downloads a zip of its outputs at the end. Runs are resumable: after a disconnect, **Run all** again and finished parts
are skipped. Raw outputs of every run are in `results/`.
Measured on an L4: repair 3.6 h (Qwen3-8B) and 0.9 h (DeepSeek-7B); ablation 0.8 h for both models.

| Notebook | What it runs | Paper | Results |
|---|---|---|---|
| `01_per_source_dynasent` | Behaviour (3 models) -> flip selection -> probes, patching at the shared prompt positions, marker knockout -> position control -> register steering, on the 1,153 DynaSent pairs | §4, §5.1-5.3, §6 (steering) | `results/per_source/dynasent` |
| `01_per_source_amazon` | The same on the 1,153 Amazon pairs | §4, §5.1-5.3, §6 (steering) | `results/per_source/amazon` |
| `02_robustness` | Base and instruction-tuned models x 3 prompts, all 2,306 pairs (behaviour) | §4.3, App. C-D | `results/robustness` |
| `03_scale` | Qwen3 0.6B-14B and OLMo-2 7B/13B (behaviour), then the mechanism pipeline on Qwen3-14B | §4.3, App. E | `results/scale` |
| `04_repair_qwen3_8b` | Attribution patching -> 32 heads + 4 MLPs -> real-patching validation; learned steering, circuit / random / all-layer LoRA, 3 seeds, 70/30 split | §5.4, §6 | `results/repair/qwen3-8b-base` |
| `04_repair_deepseek_7b` | The same for DeepSeek-7B | §5.4, §6 | `results/repair/deepseek-7b-base` |
| `05_circuit_ablation` | Necessity, specificity and preservation tests of both circuits, and mean ablation | §5.4 | `results/ablation` |
| `06_probe_control` | Gen Z probe with lexical controls: rewrites without polarity slang, against bag-of-words, shuffled-label and majority baselines | §5.1 | `results/probe_control` |
| `07_controls_{qwen3_8b,deepseek_7b}` | Circuit specificity (formal sentiment attribution) and formal-only repair baselines | §4.4, §5 | `results/controls` |
| `08_human_vs_llm` | Human-written vs LLM-written rewrites of 1,000 originals: text comparison and slang cost, 6 models x 3 prompts; threshold refit in `analysis/human_calibration.py` | §4.3, App. D | `results/human_vs_llm` |
| `09_kl_matched_{qwen3_8b,deepseek_7b}` | Objective-matched repair control: circuit and all-layer LoRA on both versions without the KL term, 3 seeds, vs paired + KL and formal-only | §6, Table 7 | `results/kl_matched` (summary: `analysis/kl_matched_summary.py`) |

## Code (`src/`)

| File | Contents |
|---|---|
| `behaviour.py` | Prompting, batched scoring of the three label tokens (originals, lowercased originals, rewrites), offset fitting, slang cost |
| `mechanism.py` | Reproduction check, linear probes, activation patching (final token and shared prompt suffix), marker knockout |
| `position_control.py` | Knockout of the marker vs the last words vs random tokens; marker removed or moved |
| `steering.py` | Register direction (5-fold CV over pairs), steering vs a random direction of equal norm, Gen Z-trained probe |
| `robustness.py` | Prompt variants, chat templates, per-(model, prompt) calibration, uncalibrated results |
| `repair.py` | Split, attribution patching, circuit selection and validation, LoReFT and masked LoRA, training and evaluation |
| `ablation.py` | Gen Z -> formal patching at the circuit, controls, formal -> Gen Z preservation, mean ablation |
| `probe_control.py` | Gen Z probe on rewrites without polarity slang, with bag-of-words, shuffled-label and majority baselines |
| `controls.py` | Formal sentiment attribution (circuit specificity) and formal-only repair |
| `human_compare.py` | Loading the human-written rewrites, text comparison, slang cost on human vs LLM rewrites |
| `kl_matched.py` | Paired repair without the KL term, and its comparison with paired + KL and formal-only |

The notebooks are generated from these files: after changing `src/` or `data/`, run `python experiments/build_notebooks.py`.
Setting the environment variable `LOCAL=1` makes the code run a small CPU smoke test with Qwen3-0.6B.

## Main settings

- Prediction: argmax over the log-probabilities of the first tokens of " positive", " negative", " neutral" after a
  six-shot prompt (App. C), plus per-label offsets fitted on `data/calibration.csv` by maximising balanced accuracy over
  a grid from -8 to 8 in steps of 0.25.
- Patching and knockout act only on positions shared by the two versions (the end-aligned prompt suffix) or on the
  marker tokens, so the two runs never need token-level alignment of the sentences themselves.
- Repair: 1,614 training / 692 test pairs, stratified by source x label (seed 0). Loss = cross-entropy on both versions
  + KL from the frozen model's formal prediction to the Gen Z prediction. AdamW, 2 epochs, batch 8, learning rate
  3e-4 (LoRA) / 2e-3 (LoReFT), LoRA rank 8, LoReFT rank 4, seeds 0-2.
