"""
submission/text_analysis.py -- turning raw text into index terms, used
identically for documents and queries.

Text is optionally ASCII-folded first ("Müller" -> "Muller"), then cut into
raw tokens (lowercase alphanumeric runs, submission.lm_utils.tokenize).
Pipeline for one raw token:
  1. optionally split at letter/digit boundaries ("cov2" -> "cov", "2");
  2. flag stopwords (checked on the surface form, before stemming);
  3. stem non-stopwords with the chosen stemmer.

Stopwords are kept (unstemmed) and only flagged, so callers decide whether
to drop them: queries and documents can be treated differently.

Stemmers are implemented here from their published descriptions
(standard library only; the grader has no internet):
  - "porter": M. F. Porter, "An algorithm for suffix stripping", Program
    14(3), 1980 -- the original rules, not the later "Porter2" variant.
  - "s": D. Harman's S-stemmer ("How effective is suffixing?", JASIS 1991),
    plural removal only.
  - "none".
Analysis is memoised per raw token, so a corpus costs one stemmer call per
distinct word, not per occurrence.
"""
import re
import unicodedata
from typing import Callable, Dict, FrozenSet, List, Tuple

from submission.lm_utils import tokenize

_ALNUM_PART_RE = re.compile(r"[a-z]+|[0-9]+")

# Latin letters that Unicode does not decompose into base letter + accent.
_LATIN_EXTRA = str.maketrans({
    "ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D",
    "ð": "d", "Ð": "D", "þ": "th", "Þ": "Th", "ł": "l", "Ł": "L", "ı": "i",
})
_COMBINING_RE = re.compile(r"[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f]")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7f]")


def ascii_fold(text: str) -> str:
    """ASCII-fold Latin text so "Müller", "Søren" and "Straße" match "Muller",
    "Soren" and "Strasse": map the letters Unicode does not decompose, split
    the rest into base letter + combining mark (NFKD), drop the marks, and
    turn every other non-ASCII character into a space. The space keeps curly
    apostrophes and dashes as token boundaries, as the [a-z0-9] tokenizer
    treats them without folding."""
    if text.isascii():
        return text
    decomposed = unicodedata.normalize("NFKD", text.translate(_LATIN_EXTRA))
    return _NON_ASCII_RE.sub(" ", _COMBINING_RE.sub("", decomposed))

# Hand-written list of 154 common English function words; no stopword library
# or corpus is loaded. Unlike the usual published lists it has no contraction
# fragments ("don", "ll") and no single letters that carry meaning in this
# domain ("vitamin d", "t cell", "hepatitis b").
STOPWORDS: FrozenSet[str] = frozenset(
    """
    a about above after again against all also am among an and any are as at
    be because been before being below between both but by can could did do
    does doing down during each either else etc few for from further had has
    have having he her here hers herself him himself his how however i if in
    into is it its itself just may me might more most must my myself neither
    no nor not now of off on once only or other ought our ours ourselves out
    over own per rather s same shall she should since so some such than that
    the their theirs them themselves then there therefore these they this
    those though through thus to too under until up upon very via was we were
    what whatever when where whereas whether which while who whom whose why
    will with within without would yet you your yours yourself yourselves
    """.split()
)

# Question-phrasing words that are not function words but rarely carry the
# topic of a question ("what KINDS of complications ...", "what EVIDENCE is
# there for ..."). Optionally dropped from queries only.
QUERY_FILLER: FrozenSet[str] = frozenset(
    """
    known kind kinds type types evidence information possible available exist
    exists existing related associated specific different various certain
    overall
    """.split()
)


# ---------------------------------------------------------------------------
# Porter (1980)
# ---------------------------------------------------------------------------
def _cv_pattern(word: str) -> str:
    """'c'/'v' per letter; 'y' is a vowel only when it follows a consonant."""
    pattern = []
    for i, ch in enumerate(word):
        if ch in "aeiou" or (ch == "y" and i > 0 and pattern[i - 1] == "c"):
            pattern.append("v")
        else:
            pattern.append("c")
    return "".join(pattern)


def _measure(stem: str) -> int:
    """Porter's m: the number of VC sequences in [C](VC)^m[V]."""
    pattern = _cv_pattern(stem)
    return sum(1 for i in range(1, len(pattern)) if pattern[i - 1] == "v" and pattern[i] == "c")


def _has_vowel(stem: str) -> bool:
    return "v" in _cv_pattern(stem)


def _ends_double_consonant(stem: str) -> bool:
    return len(stem) >= 2 and stem[-1] == stem[-2] and _cv_pattern(stem)[-1] == "c"


def _ends_cvc(stem: str) -> bool:
    """*o: ends consonant-vowel-consonant, last consonant not w, x or y."""
    return len(stem) >= 3 and _cv_pattern(stem)[-3:] == "cvc" and stem[-1] not in "wxy"


_STEP2 = (
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
    ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"),
    ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
    ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
    ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
)
_STEP3 = (
    ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
    ("ical", "ic"), ("ful", ""), ("ness", ""),
)
_STEP4 = (
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment",
    "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
)


def _replace_first_match(word: str, rules, min_measure: int) -> str:
    """Only the first rule whose suffix matches is considered; it fires if
    the remaining stem has m > min_measure (Porter's rule-list semantics)."""
    for suffix, replacement in rules:
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            return stem + replacement if _measure(stem) > min_measure else word
    return word


def porter_stem(word: str) -> str:
    if len(word) <= 2:
        return word

    # Step 1a
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies"):
        word = word[:-2]
    elif word.endswith("ss"):
        pass
    elif word.endswith("s"):
        word = word[:-1]

    # Step 1b
    removed = False
    if word.endswith("eed"):
        if _measure(word[:-3]) > 0:
            word = word[:-1]
    elif word.endswith("ed") and _has_vowel(word[:-2]):
        word, removed = word[:-2], True
    elif word.endswith("ing") and _has_vowel(word[:-3]):
        word, removed = word[:-3], True
    if removed:
        if word.endswith(("at", "bl", "iz")):
            word += "e"
        elif _ends_double_consonant(word) and word[-1] not in "lsz":
            word = word[:-1]
        elif _measure(word) == 1 and _ends_cvc(word):
            word += "e"

    # Step 1c
    if word.endswith("y") and _has_vowel(word[:-1]):
        word = word[:-1] + "i"

    # Steps 2 and 3
    word = _replace_first_match(word, _STEP2, 0)
    word = _replace_first_match(word, _STEP3, 0)

    # Step 4
    for suffix in _STEP4:
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            if _measure(stem) > 1 and (suffix != "ion" or stem.endswith(("s", "t"))):
                word = stem
            break

    # Step 5a
    if word.endswith("e"):
        stem = word[:-1]
        m = _measure(stem)
        if m > 1 or (m == 1 and not _ends_cvc(stem)):
            word = stem

    # Step 5b
    if word.endswith("ll") and _measure(word) > 1:
        word = word[:-1]
    return word


# ---------------------------------------------------------------------------
# Harman's S-stemmer
# ---------------------------------------------------------------------------
def s_stem(word: str) -> str:
    if len(word) > 3 and word.endswith("ies") and not word.endswith(("eies", "aies")):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and not word.endswith(("aes", "ees", "oes")):
        return word[:-1]
    if len(word) > 2 and word.endswith("s") and not word.endswith(("us", "ss")):
        return word[:-1]
    return word


STEMMERS: Dict[str, Callable[[str], str]] = {
    "porter": porter_stem,
    "s": s_stem,
    "none": lambda word: word,
}


class Analyzer:
    """Raw text -> terms. `analyze_token` is memoised; `terms` applies it to
    every token of a text and optionally drops stopwords."""

    def __init__(
        self,
        stemmer: str = "porter",
        split_alnum: bool = True,
        stopwords: FrozenSet[str] = STOPWORDS,
        fold_accents: bool = False,
    ):
        if stemmer not in STEMMERS:
            raise ValueError(f"unknown stemmer {stemmer!r}; choose from {sorted(STEMMERS)}")
        self._stem = STEMMERS[stemmer]
        self.split_alnum = split_alnum
        self.stopwords = stopwords
        self.fold_accents = fold_accents
        self._cache: Dict[str, Tuple[Tuple[str, bool], ...]] = {}

    def tokens(self, text: str) -> List[str]:
        """Raw tokens of `text`, ASCII-folded first when fold_accents is set."""
        return tokenize(ascii_fold(text) if self.fold_accents else text)

    def analyze_token(self, raw: str) -> Tuple[Tuple[str, bool], ...]:
        """(term, is_stopword) pairs for one raw token."""
        cached = self._cache.get(raw)
        if cached is None:
            parts = _ALNUM_PART_RE.findall(raw) if self.split_alnum else [raw]
            cached = tuple(
                (part, True) if part in self.stopwords else (self._stem(part), False)
                for part in parts
            )
            self._cache[raw] = cached
        return cached

    def terms(self, text: str, drop_stopwords: bool, skip: FrozenSet[str] = frozenset()) -> List[str]:
        """Terms of `text`; raw tokens listed in `skip` are dropped before
        analysis."""
        out = []
        for raw in self.tokens(text):
            if raw in skip:
                continue
            for term, is_stop in self.analyze_token(raw):
                if not (drop_stopwords and is_stop):
                    out.append(term)
        return out
