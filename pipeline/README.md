# Dataset construction (provenance)

These scripts built the source-sentence pools and the annotation sets. They are kept for transparency and document
every sampling and filtering decision; they ran in the original working layout (`data/raw`, `data/intermediate`,
`data/processed`, ...), which is not part of this repository because it holds raw third-party text. Everything needed to
use the dataset is in `data/`; the released files can be checked against the raw annotations with
`analysis/annotation_agreement.py`.

| Folder | Stage |
|---|---|
| `configs/` | Seeds, targets, filters, categories and model ids for each stage |
| `1_sources_v1/` | DynaSent extraction (Round 1, >= 4/5 worker agreement), first Amazon sampling, rule-based quality filters (`qc_rules.py`) |
| `2_sources_v2/` | Amazon resampling from 200 seeded 1 MB byte ranges at a pinned dataset revision; three-classifier labelling; tests and reports |
| `3_final_selection/` | Final 2,500 + 2,500 originals: label balance, near-duplicate removal, neutral-class recovery, transformation-ready set |
| `4_annotation/` | Annotation batches (2,000 pairs; 1,650 pairs + 40 hidden repeats), retained and gold sets, calibration set, Amazon label check |

Order: `1_sources_v1/run_pipeline.sh`, `2_sources_v2/run_pipeline_v2.sh`, `3_final_selection/run_final.sh` and
`run_transform_ready.sh`, then the rewriting (instructions in `data/generation/`), then `4_annotation/`.
