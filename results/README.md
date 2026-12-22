# Results

Raw outputs of every run in the paper. Ids (`sample_id`) refer to `data/pairs.csv`; models are keyed as
`qwen3-8b-base`, `olmo2-7b`, `deepseek-7b-base` (and `-instruct` / `-chat` variants). The scripts in `analysis/`
recompute every summary below from these files.

| Folder | Produced by | Summary |
|---|---|---|
| `per_source/{dynasent,amazon}/` | `01_per_source_*` | `SUMMARY.txt` (= `python analysis/per_source_summary.py <source>`) |
| `robustness/` | `02_robustness` | `robust_summary.csv` |
| `scale/` | `03_scale` | `scale/README.md` |
| `repair/{qwen3-8b-base,deepseek-7b-base}/` | `04_repair_*` | `repair_summary.csv`; `python analysis/repair_and_ablation_summary.py` |
| `ablation/{qwen3-8b-base,deepseek-7b-base}/` | `05_circuit_ablation` | `python analysis/repair_and_ablation_summary.py` |

## 1. Slang cost (per source, 1,153 pairs each, six-shot prompt)

Accuracy on originals -> Gen Z rewrites; cost in points [95% paired-bootstrap CI]; McNemar p.

| | DynaSent | Amazon |
|---|---|---|
| Qwen3-8B | .879 -> .803, 7.5 [5.3, 9.8], p = 1e-10 | .955 -> .905, 5.0 [3.4, 6.7], p = 4e-9 |
| DeepSeek-7B | .812 -> .706, 10.6 [7.8, 13.4], p = 2e-13 | .871 -> .803, 6.8 [4.5, 9.1], p = 3e-8 |
| OLMo-2-7B | .793 -> .796, -0.3 [-2.9, 2.2], p = .84 | .882 -> .862, 2.0 [-0.1, 4.1], p = .065 |

Lowercasing the originals alone changes accuracy by -2.1 to +1.0 points across all conditions, so casing does not explain the cost.
Robustness (all 2,306 pairs, offsets fitted per model and prompt):

| | six-shot | alternative six-shot | zero-shot |
|---|---|---|---|
| Qwen3-8B-Base | +6.3 [4.9, 7.7] | +9.5 [7.8, 11.1] | +5.6 [4.2, 7.1] |
| Qwen3-8B (chat) | +11.5 [9.9, 13.2] | +10.3 [8.6, 12.0] | +8.0 [6.5, 9.5] |
| DeepSeek-7B-base | +6.7 [4.9, 8.6] | +3.9 [2.1, 5.9] | +7.4 [5.2, 9.5] |
| DeepSeek-7B-chat | +3.4 [1.8, 5.0] | +2.8 [1.1, 4.5] | +8.4 [6.8, 10.0] |
| OLMo-2-7B | +1.0 [-0.7, 2.6] | -1.2 [-2.9, 0.5] | +3.9 [2.3, 5.6] |
| OLMo-2-7B-Instruct | +4.1 [2.7, 5.5] | -2.6 [-4.5, -0.7] | +1.1 [-0.6, 2.7] |

## 2. Mechanism (per source: DynaSent / Amazon)

| | Qwen3-8B | OLMo-2-7B | DeepSeek-7B |
|---|---|---|---|
| Patching at shared positions: depth where median recovery >= .5 | .54 / .54 | .52 / .52 | .34 / .28 |
| Marker knockout, flips fixed: marker vs random tokens | .28 vs .15 / .44 vs .18 | .34 vs .25 / .62 vs .34 | .46 vs .12 / .66 vs .12 |
| Sentence-final markers: block marker vs last words | .29 vs .12 / .54 vs .20 | .35 vs .23 / .64 vs .20 | .58 vs .07 / .70 vs .08 |
| Register steering, errors fixed: steer vs random direction | .23 vs .08 / .29 vs .12 | .21 vs .16 / .35 vs .21 | .18 vs .06 / .26 vs .07 |
| Probe trained on Gen Z, accuracy on slang errors (chance .33) | .56-.66 / .78-.82 | .52-.59 / .82-.86 | .71-.76 / .90-.91 |

## 3. Circuit (held-out test flips, 70/30 split)

| | Qwen3-8B | DeepSeek-7B |
|---|---|---|
| Sufficiency: formal -> Gen Z patching at 32 heads + 4 MLPs, errors repaired | 67/70 (random sets 32%) | 96/97 (27%) |
| Necessity: Gen Z -> formal patching, formal predictions broken | 55/67 = 82% (random 9%) | 92/98 = 94% (6%) |
| On 200 pairs both versions get right: formal broken / Gen Z kept | 0% / 99.0% | 1.5% / 99.5% |
| Mean ablation of the circuit: formal accuracy | .92 -> .67 (random .92) | .84 -> .60 (random .85) |

## 4. Repair (692 test pairs, mean over 3 seeds)

| | Method | Params | Original | Gen Z | Cost | Errors repaired | Correct broken | Unseen-prompt cost | LM NLL |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | frozen | 0 | .923 | .838 | 8.5 | - | - | 7.9 | 3.880 |
| | learned steering (LoReFT) | 33K | .944 | .901 | 4.3 | .58 | .017 | 10.3 | 3.880 |
| | circuit LoRA | 1.0M | .941 | .903 | 3.8 | .63 | .025 | 5.5 | 3.879 |
| | random-component LoRA | 1.1-1.3M | .944 | .919 | 2.5 | .78 | .020 | 6.2 | 3.860 |
| | all-layer LoRA | 0.9M | .946 | .913 | 3.3 | .76 | .024 | 5.4 | 3.865 |
| DeepSeek-7B | frozen | 0 | .840 | .757 | 8.2 | - | - | 3.6 | 3.487 |
| | learned steering (LoReFT) | 33K | .927 | .868 | 5.8 | .79 | .065 | 4.8 | 3.488 |
| | circuit LoRA | 1.0M | .916 | .853 | 6.4 | .80 | .083 | 3.7 | 3.487 |
| | random-component LoRA | 1.1-1.2M | .934 | .830 | 10.3 | .81 | .111 | 5.7 | 3.485 |
| | all-layer LoRA | 0.7M | .930 | .803 | 12.7 | .81 | .146 | 5.4 | 3.486 |

Paired bootstrap, Gen Z accuracy of circuit LoRA minus each alternative (points):

| | Qwen3-8B | DeepSeek-7B |
|---|---|---|
| vs frozen | +6.5 [4.3, 8.7] | +9.5 [6.2, 12.9] |
| vs learned steering | +0.2 [-0.7, 1.3] | -1.6 [-3.0, -0.1] |
| vs random-component LoRA | -1.6 [-2.9, -0.3] | +2.2 [1.0, 3.5] |
| vs all-layer LoRA | -1.0 [-2.3, 0.4] | +5.0 [3.3, 6.6] |

## 5. Amazon label check (200 originals)

Annotators agree with each other at κ = .955 and with the dataset labels at κ = .92 / .93. Restricting to the 187
human-confirmed items leaves the slang cost essentially unchanged (`python analysis/amazon_label_check.py`).

## Gen Z probe with lexical controls (`probe_control/`)

Held-out flips on the 1,912 rewrites without polarity slang; probe on mean-pooled Gen Z review tokens, best of 20-60% depth range shown as a range.

| Model | n flips | Majority | Bag-of-words | Shuffled-label probe | Probe |
|---|---|---|---|---|---|
| Qwen3-8B | 189 | .624 | .656 | .320 | .688-.730 |
| OLMo-2-7B | 169 | .633 | .663 | .317 | .704-.746 |
| DeepSeek-7B | 288 | .656 | .726 | .388 | .760-.795 |

The probe beats the majority baseline at every depth (p <= .04); it beats bag-of-words significantly only for DeepSeek at 40-50% depth (McNemar p = .03-.05). Full output: `probe_control/SUMMARY.txt`. Cached features (~190 MB per model) are not included; the notebook recreates them.