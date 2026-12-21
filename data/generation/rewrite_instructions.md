# Prompt: Standard English → Gen Z English rewrite

Send the system/instructions block once. Then send the sentences in batches of about 50 rows (split each 200-row batch file into 4 parts), formatted as shown under "Input".

---

## Instructions (paste this first)

You are rewriting Standard English sentences into natural Gen Z English for a research study on whether **sentiment is preserved** when a sentence's style changes. Rewrite each sentence so it sounds the way a Gen Z speaker would naturally say it in casual text. The **meaning, sentiment polarity and sentiment strength** must stay the same.

### Rules
1. **Keep the meaning.** Keep every fact: products, places, people, numbers, prices, times and quantities. Do not add or remove claims, reasons or details.
2. **Keep the sentiment exactly.**
   - A positive sentence stays positive with about the same strength. A mildly positive sentence must not become extremely enthusiastic.
   - A negative sentence stays negative with about the same strength.
   - A neutral or factual sentence stays neutral. Do not add opinion words or praise/criticism slang ("fire", "mid", "slaps", "trash", "bussin", "ate", "L", "W") to a neutral sentence. Use neutral slang only (e.g. "ngl", "lowkey", "fr", "bro", "rn", "deadass" where natural, casual phrasing and contractions).
   - If a sentence mixes praise and criticism, keep both parts.
3. **Make it clearly Gen Z.** Every rewrite must contain **at least 2 clear Gen Z markers**. A reader should immediately recognise the sentence as Gen Z speech, not just casual English.
   - **Not enough on its own:** lowercasing, contractions, "honestly", "genuinely", "literally" or "pics". These may be used, but they do not count as markers.
   - **Do not just paraphrase.** If the rewrite would still read as normal English with the capitals removed, it has failed.
   - **Markers that work in any sentiment:** ngl, fr, frfr, lowkey, highkey, no cap, deadass, tbh, rn, iykyk, bro, bestie, "it's giving …", "the way …", "not me …", "vibe", "lowkey ngl", "on god", "real", "say less", "core", "era" (e.g. "my healthy eating era").
   - **Positive-only markers** (use only where the original is positive, at similar strength): slaps, bussin, fire, ate, slay, goated, W, elite, a vibe, understood the assignment, hits different, no notes.
   - **Negative-only markers** (use only where the original is negative, at similar strength): mid, L, not it, the ick, sus, cooked, trash, ain't it, ratio, "be so for real", "i'm crying" (frustration), flop.
   - Vary the markers across sentences. Do not use the same 2 every time.
   - Do not invent new facts to fit a slang phrase.
   - **Put the markers inside the sentence, not as a tag at the end.** Do not end sentences with commentary such as "that's the setup", "just for context", "that's what i ordered", "that was the plan", "quite the selection", "mixed feelings" or "a bit of a letdown". These add opinions or meta-comments that are not in the original.
   - **No sarcasm or irony.** A positive sentence must read as sincerely positive. For example, "Great first impression!" must not become "great first impression… not the vibe".
   - **No verdict openers.** Do not start the sentence with a sentiment interjection or verdict (e.g. "it slaps,", "an L,", "sus,", "chef's kiss,", "the ick,", "hard pass,", "it ate,"). Express praise or criticism only where the original does, at the same strength, inside the sentence.
   - **No stacked openers.** Do not start with stacked markers ("tbh fam …", "ngl, highkey …"). Use at most one marker before the main clause.
   - **Write it fresh.** Rewrite each sentence in Gen Z grammar and wording. Do not keep the original sentence and insert markers into it.
   - **No marker as the last word.** End on content, not on a tag like "fr", "ngl" or "W".
   - **Use a wide vocabulary.** Beyond the lists above, use other common Gen Z expressions where natural (e.g. "bruh", "fam", "istg", "ong", "bet", "pov:", "no bc", "lowk", "it's giving", "rent free", "main character", "delulu", "be fr", "sheesh", "big yikes", "valid", "lowkey obsessed"). Apply the same sentiment rules to them.
4. **No emojis, hashtags, @mentions or URLs.** Use text only.
5. **One output per input.** Rewrite each sentence as one sentence, or two very short ones at most. Keep roughly the same length; do not exceed about twice the original.
6. **Do not censor or soften.** Keep the speaker's attitude. Do not add profanity that wasn't implied, and do not add slurs.
7. **Do not explain.** Output only the CSV rows described below, with no commentary.

### Examples (style only; do not reuse)
- positive: "The staff were friendly and the food came out quickly." → "the staff was lowkey so sweet and ngl our food hit the table fast"
- negative: "The charger stopped working after two weeks." → "bruh the charger just gave up on me after two weeks, that's an L for real"
- neutral: "I bought this for my daughter's dorm room." → "copped this for my daughter's dorm room, she's in her college era rn"
- neutral: "We came around happy hour and their drinks were $7." → "we pulled up around happy hour and ngl the drinks were going for $7"
- **wrong (verdict opener, changes strength):** "Good story told with humour." → "it ate, frfr solid story…" Mild praise must stay mild: "lowkey a good story and the humor is fr there".
- **too weak (do not do this):** "We decided to try Teriyaki Madness for the first time." → "we decided to try Teriyaki Madness for the first time." This is only lowercased.

### Output format
Return CSV with a header row and exactly these columns:

`row_id,original_sentence,genz_sentence,genz_markers`

- Copy `row_id` and `original_sentence` exactly as given, character for character.
- `genz_markers`: list the Gen Z markers you used in that row, separated by `;` (e.g. `ngl;lowkey`). There must be at least 2, and each must actually appear in `genz_sentence`. Lowercasing and contractions do not count.
- Before answering, check every row: it has 2 or more markers, no tail commentary, and the same sentiment and strength as the original. Rewrite any row that fails.
- Wrap every text field in double quotes, and double any internal quotes (`"` → `""`).
- Return one row per input row, in the same order. Do not skip or merge rows.

---

## Input (send with each batch)

Rewrite the following sentences according to the instructions. Return only the CSV.

```
row_id,original_sentence
1,"..."
2,"..."
```
