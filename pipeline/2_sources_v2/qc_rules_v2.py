"""V2 quality-control rules. Distinguishes defects from legitimate language (see v2_initial_audit.md §D).
V1 rules (scripts/qc_rules.py) are untouched."""
import re, unicodedata
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Study inclusion policy: the source must not already contain the target (Gen Z / internet-chat) register.
SLANG = ["lit", "fam", "slay", "slayed", "slaps", "bussin", "no cap", "deadass", "lowkey", "low key", "highkey",
         "sus", "periodt", "yeet", "stan", "bae", "on fleek", "rizz", "simp", "vibe check", "vibes", "vibing", "goated",
         "bruh", "yass", "yas", "finna", "cringe", "mid", "based", "fr fr", "ate that", "big yikes", "hella", "totes",
         "obvi", "glow up", "it's giving", "main character", "understood the assignment", "touch grass", "delulu", "slayy"]
CHAT_ABBREV = ["lol", "lmao", "lmfao", "rofl", "omg", "omfg", "wtf", "wth", "tbh", "idk", "smh", "ngl", "af", "imo",
               "imho", "jk", "nvm", "ikr", "fr", "rn", "u", "ur", "pls", "plz", "thx", "b4", "gr8", "2day", "4ever", "pov", "fomo"]
STRONG_PROFANITY = ["fuck", "fucking", "fucked", "fucker", "motherfucker", "shit", "shitty", "bullshit", "bitch", "asshole", "cunt"]
SLURS = ["retard", "retards", "retarded", "fag", "fags", "faggot", "tranny", "nigga", "nigger", "spic", "chink", "dyke"]
FOREIGN_FUNC = set("el la los las que es muy para por con una uno del al lo pero como esta este est le les et des une pour avec "
                   "dans sur qui pas der die das und ist nicht ein eine mit auf für não uma com por mais isso".split())
CONTEXT_START = ["also", "so", "and", "but", "then", "otherwise", "instead", "plus", "besides", "still", "anyway", "anyways",
                 "which", "same", "yes", "no", "nope", "yeah", "again", "thus", "therefore", "hence", "meanwhile",
                 "additionally", "in addition", "that said", "even so", "as well", "or", "because", "although", "though"]
DEMONSTRATIVE_START = re.compile(r"^[\"'(]?(that|this|these|those)(\s+one|\s+ones)?(\s+(is|was|were|are|'s|has|had|would|will|did|does|just|really|also|seems|made|makes|sounds|looks)\b|'s\b|\s*[.!?,])", re.I)
CONTEXT_PHRASES = ["the other", "the first one", "the second one", "the previous", "the old one", "the new one",
                   "the last one", "the same", "this time", "last time", "anymore", "as mentioned", "as i said",
                   "mentioned above", "see above", "update:", "edit:", "opposite", "like the others", "than the last",
                   "than before", "the rest of them", "neither", "either."]
# Evaluative cues: a neutral-labelled sentence containing any of these may carry implicit polarity.
EVAL_CUES = ["broke", "broken", "break", "breaks", "stopped", "stop working", "quit", "doesn't", "didn't", "don't", "won't",
             "can't", "cannot", "couldn't", "wouldn't", "isn't", "wasn't", "aren't", "not", "never", "no longer", "only",
             "tiny", "cheap", "cheaply", "flimsy", "return", "returned", "returning", "refund", "problem", "problems", "issue",
             "issues", "leak", "leaks", "leaked", "defect", "defective", "missing", "wrong", "too", "disappointed",
             "disappointing", "different", "guess", "average", "constantly", "fell", "falls apart", "fall apart", "loose",
             "hard to", "difficult", "annoying", "waste", "poor", "poorly", "worse", "worst", "unfortunately", "however",
             "but", "although", "though", "otherwise", "failed", "fails", "damaged", "damage", "scratched", "scratches",
             "cracked", "crack", "ripped", "stained", "noisy", "loud", "slow", "late", "expensive", "pricey", "overpriced",
             "beware", "be aware", "warning", "careful", "pop out", "pops out", "popped out", "come out", "comes out",
             "came off", "comes off", "wobbly", "wobbles", "spits", "smell", "smells", "rough", "small", "short",
             "works", "worked", "working", "great", "good", "well", "nice", "love", "loved", "like", "liked", "perfect",
             "perfectly", "recommend", "happy", "pleased", "easy", "easily", "sturdy", "fits", "comfortable", "quality",
             "best", "better", "excellent", "fine", "as intended", "as described", "as expected", "does the job",
             "enjoy", "enjoyed", "helpful", "useful", "cute", "beautiful", "awesome", "amazing", "fun", "glad", "hope",
             "unfortunate", "luckily", "fortunately", "sadly", "thankfully", "wish", "should have", "supposed to"]

def _rx(words):
    return re.compile(r"(?<![\w'])(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")(?![\w'])", re.I)
RX_SLANG, RX_ABBR, RX_PROF, RX_SLUR, RX_CTX_START, RX_CTX_PHRASE, RX_EVAL = map(
    _rx, [SLANG, CHAT_ABBREV, STRONG_PROFANITY, SLURS, CONTEXT_START, CONTEXT_PHRASES, EVAL_CUES])
RX_GLUED_PROF = re.compile(r"(shit|fuck|bitch)", re.I)
RX_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")
RX_EMOTICON = re.compile(r"(?<!\w)([:;=8][\-o\*']?[\)\]\(\[dDpP/\\|@3]|<3|\^_\^|xD|XD)(?!\w)")
RX_HASH_AT_URL = re.compile(r"(#[A-Za-z]\w*|@\w+|https?://|www\.|\w\.com\b)", re.I)
RX_HTML = re.compile(r"(<[^>]+>|&[a-z]+;|&#\d+;)", re.I)
RX_ELONG = re.compile(r"([A-Za-z])\1\1")
RX_SEVERE_PUNCT = re.compile(r"(!{3,}|\?{3,}|[!?]{2,}[!?]|\?!|!\?|,,|\.{5,})")
RX_GLUED = re.compile(r"[a-z]\.{2,}[A-Za-z]|[a-z][.!?][A-Z][a-z]|[a-z],[A-Za-z]")
RX_LOWER_RESTART = re.compile(r"[a-z]{2}[.!?]\s+[a-z]")
MOJIBAKE = ["�", "Ã", "â€", "Â"]

def tokens(s): return re.findall(r"[A-Za-z0-9']+", s)

def check(s):
    """Return (reason, stage) of the first defect, or (None, None)."""
    if s is None or not str(s).strip(): return "empty_sentence", "basic"
    s = str(s).strip()
    if any(m in s for m in MOJIBAKE) or any(unicodedata.category(c) in ("Cc", "Co", "Cs") for c in s):
        return "invalid_encoding_or_control_chars", "basic"
    if RX_HTML.search(s): return "html_markup", "basic"
    w = tokens(s)
    if len(w) < 2: return "too_short_uninterpretable", "length"
    if len(w) > 40 or len(s) > 300: return "too_long", "length"
    if s[-1] not in ".!?" and not (len(s) > 1 and s[-1] in "\"')" and s[-2] in ".!?"):
        return "no_terminal_punctuation_incomplete", "fragment"
    if sum(c.isalpha() for c in s) / len(s) < 0.6: return "low_alphabetic_ratio", "fragment"
    lw = [t.lower() for t in w]
    en = sum(t in ENGLISH_STOP_WORDS for t in lw); fo = sum(t in FOREIGN_FUNC for t in lw)
    if re.search(r"[ñ¿¡]", s) or (fo >= 2 and fo > en) or (en == 0 and len(w) >= 6):
        return "non_english", "language"
    if RX_GLUED.search(s): return "glued_text_malformed", "fragment"
    if RX_LOWER_RESTART.search(s): return "run_on_lowercase_restart", "fragment"
    if RX_SEVERE_PUNCT.search(s): return "severe_punctuation", "register"
    if RX_EMOJI.search(s) or RX_EMOTICON.search(s): return "emoji_or_emoticon", "social_media"
    if RX_HASH_AT_URL.search(s): return "hashtag_mention_or_url", "social_media"
    m = RX_SLUR.search(s)
    if m: return f"slur:{m.group(1).lower()}", "inclusion_policy"
    m = RX_PROF.search(s) or RX_GLUED_PROF.search(s)
    if m: return f"strong_profanity:{m.group(1).lower()}", "inclusion_policy"
    m = RX_SLANG.search(s)
    if m: return f"genz_slang:{m.group(1).lower()}", "inclusion_policy"
    m = RX_ABBR.search(s)
    if m: return f"chat_abbreviation:{m.group(1).lower()}", "inclusion_policy"
    if RX_ELONG.search(s): return "elongated_word", "register"
    caps = [t for t in w if len(t) >= 3 and t.isalpha()]
    if caps and sum(t.isupper() for t in caps) / len(caps) > 0.5: return "excessive_all_caps", "register"
    return None, None

def context_sufficiency(s):
    """Heuristic. Returns (value, note). value in self_contained / context_dependent / unclear."""
    s = str(s).strip(); w = tokens(s)
    m = RX_CTX_START.match(s.lstrip("\"'("))
    if m: return "context_dependent", f"starts_with_discourse_connective:{m.group(1).lower()}"
    if DEMONSTRATIVE_START.match(s): return "context_dependent", "bare_demonstrative_reference"
    m = RX_CTX_PHRASE.search(s)
    if m: return "context_dependent", f"external_reference:{m.group(1).lower()}"
    if len(w) <= 2 and re.match(r"^(it|they|he|she|this|that)\b", s, re.I): return "unclear", "very_short_pronominal"
    if re.match(r"^(it|they|he|she|its|their|his|her)\b", s, re.I):
        return "self_contained", "genre_resolvable_pronoun (refers to reviewed item/business/staff)"
    return "self_contained", ""

def eval_cue(s):
    m = RX_EVAL.search(str(s)); return m.group(1).lower() if m else ""

def norm(s): return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(s).lower())).strip()

import hashlib as _h
def hkey(seed, *parts):
    """Stable per-record pseudo-random key: ordering does not shift when other records are added/removed."""
    return _h.sha256(("|".join([str(seed)] + [str(p) for p in parts])).encode()).hexdigest()
