# Data

| File | Rows | Contents |
|---|---|---|
| `pairs.csv` | 2,306 | The released pairs (1,153 per source): original, Gen Z rewrite, label, markers, both annotators' scores |
| `rewrites.csv` | 5,000 | Every generated rewrite (2,500 per source), including those not annotated or not retained |
| `calibration.csv` | 300 | Held-out DynaSent originals (100 per label) used only to fit the per-label offsets |
| `annotations/batch{1,2}_annotator_{A,B}.csv` | 2,000 + 1,690 | Each annotator's ratings and comments for both annotation batches |
| `annotations/amazon_label_check.csv` | 200 | Two annotators' blind labels for 200 Amazon originals |
| `annotations/human_rewrite_key.csv` | 1,000 | Which retained originals each annotator rewrote by hand (ids, source, label). The human-written rewrites themselves are not released |
| `generation/rewrite_instructions.md` | | The full rewriting instructions given to the generator |
| `generation/genz_lexicon.json` | | Marker lexicon (neutral, positive-only and negative-only slang) used in the instructions and audits |
| `amazon_slices.json` | 200 | Byte ranges, revision and SHA-256 of the Amazon Reviews 2023 slices the sentences come from |

**Amazon text is not included.** In `pairs.csv` and `rewrites.csv` the `original_sentence` of Amazon rows is empty.
Run `python scripts/restore_amazon.py` to write complete copies to `data/restored/` (ignored by git).

## Construction

1. **Sources.** Single review sentences, balanced over positive / negative / neutral:
   - *DynaSent* Round 1 (Yelp) with crowdworker gold labels on which at least 4 of 5 workers agree.
   - *Amazon Reviews 2023*, 8 categories, sentence labels from the agreement of three independent classifiers (star
     ratings were not used as labels). A human check of 200 of these labels is in `annotations/amazon_label_check.csv`.

   At most one sentence per review. Sentences that already contained slang, emojis, hashtags, URLs or chat
   abbreviations were excluded. Scripts: `pipeline/`.
2. **Rewriting.** Claude Sonnet 5.5 rewrote every sentence, given `generation/rewrite_instructions.md` once and then the
   sentences in batches of about 50. The instructions require it to keep every fact, the polarity and its strength;
   to use polarity slang only where the polarity already is and only neutral slang in neutral sentences; and to avoid
   emojis, hashtags and sarcasm.
3. **Annotation.** Two Gen Z annotators (volunteers, aged 20-22) rated each pair for *authenticity* (does it sound like
   real Gen Z writing, 1-3) and *meaning preservation* (same meaning and sentiment, 1-3), in two batches: 2,000 pairs,
   then 1,650 further pairs plus 40 hidden repeats to check self-consistency (`repeat_of`).
4. **Inclusion rule.** A pair is retained only if *both* annotators rate meaning 3 and *both* rate authenticity at
   least 2: 2,306 of 3,650 pairs (63%). Pairs rated 3 on both scales by both annotators form the gold subset (779,
   `gold == True`). `python analysis/annotation_agreement.py` re-derives both sets from the raw annotations.

## Columns

`pairs.csv`

| Column | Meaning |
|---|---|
| `sample_id` | Pair id used throughout `results/` |
| `row_id` | Id in `rewrites.csv` and in the annotation sheets |
| `source` | `DynaSent` or `Amazon Reviews 2023` |
| `source_sentence_id` | `ds1_<DynaSent text_id>` or `ds2_<review_id>_s<sentence index>` |
| `original_sentiment` | Gold label of the original (and, by construction, of the rewrite) |
| `original_sentence`, `genz_sentence` | The pair (Amazon originals empty until restored) |
| `genz_markers` | Gen Z markers the generator listed for the rewrite, `;`-separated |
| `auth_A`, `auth_B` | Authenticity scores (1-3) of annotators A and B |
| `mean_A`, `mean_B` | Meaning-preservation scores (1-3) |
| `dec_A`, `dec_B` | Each annotator's overall decision (Accept / Review / Reject) |
| `auth_level` | Authenticity scores of the two annotators, e.g. `3/2` |
| `gold` | Both annotators gave 3 on both scales |
| `batch` | Annotation batch (1 or 2) |

Annotation sheets: `authenticity_score`, `meaning_preservation_score` (1-3), the annotator's free-text reasons for each,
`overall_decision` and `confidence`. The original sentence is omitted; join on `row_id` with `rewrites.csv`.

## Agreement

Over the 3,650 annotated pairs: authenticity κ = .31 (linear weighted .37, Gwet's AC1 .41, raw agreement .59);
meaning κ = .21 (weighted .22, AC1 .81, raw agreement .83). Meaning ratings are almost all 3, so κ understates
agreement there. Amazon label check: annotators agree with each other at κ = .955 and with the dataset labels at
κ = .92 and .93.
