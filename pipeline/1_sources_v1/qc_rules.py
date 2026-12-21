"""Transparent, rule-based linguistic quality filters shared by both datasets.
Each check returns a rejection reason string or None. Contractions are allowed."""
import re, unicodedata

# Gen Z slang / internet register (word-boundary, case-insensitive). Ambiguous everyday
# words ("fire", "bet", "extra", "salty", "goat", "basic", "tea") are deliberately NOT listed
# because they are overwhelmingly standard usage in review text.
SLANG = ["lit", "fam", "slay", "slayed", "slaps", "bussin", "no cap", "deadass", "lowkey", "low key",
         "highkey", "high key", "sus", "periodt", "yeet", "stan", "bae", "on fleek", "rizz", "simp",
         "vibe check", "vibes", "vibing", "goated", "bruh", "bro", "sis", "yass", "yas", "finna", "gonna",
         "wanna", "gotta", "ya'll", "y'all", "cringe", "mid", "based", "fr fr", "ate that", "big yikes",
         "yikes", "legit", "dope", "sick af", "hella", "totes", "obvi", "noob", "epic fail", "meh", "glow up",
         "it's giving", "main character", "understood the assignment", "touch grass", "ratio", "delulu"]
ABBREV = ["lol", "lmao", "lmfao", "rofl", "omg", "omfg", "wtf", "wth", "btw", "imo", "imho", "tbh", "idk",
          "smh", "ngl", "af", "irl", "fyi", "jk", "nvm", "ikr", "tho", "thru", "u", "ur", "r", "pls", "plz",
          "thx", "ty", "b4", "gr8", "2day", "4ever", "cuz", "bc", "w/", "w/o", "ppl", "prob", "def", "fr", "rn",
          "asap", "dm", "pov", "fomo", "goat"]
PROFANITY = ["fuck", "fucking", "fucked", "shit", "shitty", "bullshit", "ass", "asshole", "bitch", "crap",
             "crappy", "damn", "dammit", "hell", "piss", "pissed", "sucks", "sucked", "suck"]
OFFENSIVE = ["retard", "retards", "retarded", "fag", "fags", "faggot", "slut", "whore", "tranny", "nigga", "nigger", "spic", "chink", "dyke"]
SOCIAL = ["instagram", "insta", "tiktok", "tik tok", "twitter", "tweet", "snapchat", "facebook", "youtube",
          "youtuber", "influencer", "hashtag", "follow me", "like and subscribe", "selfie", "meme", "reddit"]
CONTRAST = ["but", "however", "although", "though", "yet", "except", "nevertheless", "whereas"]

def _rx(words):
    return re.compile(r"(?<![\w'])(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")(?![\w'])", re.I)

RX_SLANG, RX_ABBREV, RX_PROF, RX_SOCIAL, RX_CONTRAST, RX_OFF = map(_rx, [SLANG, ABBREV, PROFANITY, SOCIAL, CONTRAST, OFFENSIVE])
RX_GLUED = re.compile(r"\w\.{2,}\w|\w[!?]\w|\w,\w(?<!\d,\d)")
RX_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")
RX_EMOTICON = re.compile(r"(?<!\w)([:;=8][\-o\*']?[\)\]\(\[dDpP/\\|@3]|<3|\^_\^|xD|XD)(?!\w)")
RX_HASH_AT_URL = re.compile(r"(#\w+|@\w+|https?://|www\.|\.com\b)", re.I)
RX_HTML = re.compile(r"(<[^>]+>|&[a-z]+;|&#\d+;)", re.I)
RX_REPEAT_CHAR = re.compile(r"([A-Za-z])\1\1")
RX_REPEAT_PUNCT = re.compile(r"(!!|\?\?|\?!|!\?|\.{4,}|,,)")
MOJIBAKE = ["�", "Ã", "â€", "Â"]

def word_tokens(s):
    return re.findall(r"[A-Za-z0-9']+", s)

def check(s):
    """Return (reason, stage) for the first failed check, else (None, None)."""
    if s is None or not str(s).strip():
        return "empty_sentence", "basic"
    s = str(s).strip()
    if any(m in s for m in MOJIBAKE) or any(unicodedata.category(c) in ("Cc", "Co", "Cs") for c in s if c not in "\t"):
        return "invalid_encoding_or_control_chars", "basic"
    if RX_HTML.search(s):
        return "html_markup", "basic"
    w = word_tokens(s)
    if len(w) < 5 or len(s) < 20:
        return "too_short_fragment", "length"
    if len(w) > 40 or len(s) > 300:
        return "too_long", "length"
    if not (s[0].isupper() or s[0].isdigit() or (s[0] in "\"'" and len(s) > 1 and s[1].isupper())):
        return "no_initial_capital_fragment", "fragment"
    if s[-1] not in ".!?\"')":
        return "no_terminal_punctuation_fragment", "fragment"
    if sum(c.isalpha() for c in s) / len(s) < 0.6:
        return "low_alphabetic_ratio", "fragment"
    if RX_EMOJI.search(s) or RX_EMOTICON.search(s):
        return "emoji_or_emoticon", "social_media"
    if RX_HASH_AT_URL.search(s):
        return "hashtag_mention_or_url", "social_media"
    if RX_SOCIAL.search(s):
        return "social_media_reference", "social_media"
    m = RX_SLANG.search(s)
    if m:
        return f"slang:{m.group(1).lower()}", "register"
    m = RX_ABBREV.search(s)
    if m:
        return f"internet_abbreviation:{m.group(1).lower()}", "register"
    m = RX_OFF.search(s)
    if m:
        return f"offensive_term:{m.group(1).lower()}", "register"
    if RX_GLUED.search(s):
        return "glued_punctuation_malformed", "fragment"
    m = RX_PROF.search(s)
    if m:
        return f"profanity_informal:{m.group(1).lower()}", "register"
    if RX_REPEAT_CHAR.search(s):
        return "elongated_word", "register"
    if RX_REPEAT_PUNCT.search(s):
        return "excessive_punctuation", "register"
    caps = [t for t in w if len(t) >= 3 and t.isalpha()]
    if caps and sum(t.isupper() for t in caps) / len(caps) > 0.25:
        return "excessive_all_caps", "register"
    if s.count("!") > 1:
        return "excessive_punctuation", "register"
    m = RX_CONTRAST.search(s)
    if m:
        return f"contrastive_marker_mixed_sentiment_risk:{m.group(1).lower()}", "sentiment_clarity"
    return None, None

def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()


# ---------------- Audit revision v2 (added after manual audit of the stratified sample) ----------------
# Failures found in audit: non-English sentence, glued profanity ("someshit"), fragments ending
# in ')' or '..', and lower-case sentence starts after a full stop (". not a fan").
EN_FUNC = set("the a an i it is was to and of this that my for in on with not be are have has had they you we he she "
              "but so as at very do does did will would can could just all no me our your his her them its".split())
RX_GLUED_PROF = re.compile(r"(shit|fuck|bitch)", re.I)
RX_DOUBLE_DOT = re.compile(r"(?<!\.)\.\.(?!\.)")
RX_LOWER_START = re.compile(r"[.!?]\s+[a-z]")
RX_NON_LATIN = re.compile(r"[ñ¿¡àèìòùáéíóúâêîôûäëïöüç]", re.I)

def check_audit_v2(s):
    s = str(s).strip()
    toks = [t.lower() for t in word_tokens(s)]
    if not any(t in EN_FUNC for t in toks) or RX_NON_LATIN.search(s):
        return "non_english_or_non_standard_script", "audit_v2"
    if RX_GLUED_PROF.search(s):
        return "profanity_informal:glued", "audit_v2"
    if s[-1] not in ".!?" and not (s[-1] in "\"')" and len(s) > 1 and s[-2] in ".!?"):
        return "no_terminal_punctuation_fragment", "audit_v2"
    if RX_DOUBLE_DOT.search(s):
        return "malformed_double_period", "audit_v2"
    if RX_LOWER_START.search(s):
        return "lowercase_sentence_start_run_on", "audit_v2"
    return None, None
