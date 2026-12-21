# Scale run (`experiments/notebooks/03_scale.ipynb`)

The raw output files of this run were not retained; the numbers below are the run's printed summaries.

## Behaviour: all 2,306 pairs, six-shot prompt, offsets fitted per model

Slang cost in accuracy points [95% paired-bootstrap CI].

| Model | Calibrated: original -> Gen Z, cost | Uncalibrated cost | DynaSent | Amazon |
|---|---|---|---|---|
| Qwen3-0.6B-Base | .811 -> .725, +8.7 [6.8, 10.5] | +4.9 [3.4, 6.5] | 8.9 | 8.4 |
| Qwen3-1.7B-Base | .874 -> .817, +5.7 [4.1, 7.3] | +6.2 [4.6, 7.7] | 7.4 | 4.1 |
| Qwen3-4B-Base | .908 -> .850, +5.8 [4.3, 7.3] | +5.9 [4.4, 7.3] | 6.0 | 5.6 |
| Qwen3-8B-Base | .916 -> .853, +6.3 [4.9, 7.7] | +5.8 [4.4, 7.2] | 8.2 | 4.4 |
| Qwen3-14B-Base | .905 -> .844, +6.1 [4.8, 7.4] | +5.1 [3.6, 6.5] | 7.4 | 4.8 |
| OLMo-2-7B | .838 -> .829, +1.0 [-0.7, 2.6] | +0.9 [0.2, 1.6] | -0.3 | 2.2 |
| OLMo-2-13B | .792 -> .777, +1.5 [-0.3, 3.3] | +0.2 [-0.6, 1.0] | -1.2 | 4.2 |

Qwen3-14B offsets: [0, -1.0, -0.75]. Batch-vs-single bf16 noise was at most 0.25 nats for every model.

## Qwen3-14B-Base mechanism (DynaSent; 113 flips, 113 label-matched controls; 40 layers)

- Reproduction: flips original right .97, Gen Z wrong 1.00; controls both right .96.
- Patching formal -> Gen Z at the shared prompt positions, flips fixed: L16 .15, L20 .34, L24 .86, L28 .92
  (median recovery .81 at L24, 60% of depth). Final token alone: .74 at L24.
- Probe P(true label) at the final token, layers 24-39: flip Gen Z .56-.61, control Gen Z .86-.87, originals .90-.93.
- Marker knockout (all layers), flips fixed: marker .26 vs random tokens .22.
- Position control (flips with a sentence-final marker): block marker .27, last words .15, random .26;
  marker removed .34, moved to the start .39.
- Steering (5-fold CV, alpha 2), slang errors fixed: .09-.15 vs random direction .07-.13; Gen Z accuracy .813 -> at best .827.
- Probe trained on Gen Z, on slang errors: .61-.68 (chance .33).

Reading: the cost does not shrink from 1.7B to 14B and the mid-depth hand-off persists, but at 14B marker knockout and
register steering no longer beat their controls.
