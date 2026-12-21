"""Deterministic text cleaning, block splitting, gloss stripping, and structural checks.

Design rules:
- Strip internal Vetera Novis wiki cross-links ``[[display|target]]`` -> ``display``
  so models never learn or hallucinate internal site slugs.
- Strip inline bracketed Latin glosses ``[*term*]`` (House Style Rule 11) from
  training targets while preserving inline footnotes ``^[...]`` and Markdown links.
- Support both ``markdown`` mode (preserving Markdown emphasis and ``^[...]`` footnotes)
  and ``plain`` mode (clean prose without Markdown markup or footnotes).
"""

from __future__ import annotations

import re

# Vetera Novis internal citation links: [[display text|work:locus]] or [[display]]
_WIKI_LINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")
# Vatican-edition double-parentheses used as quote marks: ((...)) -> "..."
_DOUBLE_PARENS_RE = re.compile(r"\(\(([^()]+)\)\)")
# Simpson inline paragraph-number cross-refs & Vatican editorial tags not present in Latin
_SIMPSON_REF_RE = re.compile(
    r"\s*\[(?:nn?\.\s*\d+(?:[-–,;\s]+\d+)*|\*Interpolation\*|\*Interpolated\*\s*\*text\*|"
    r"\*Note\*\s*(?:\*added\*\s*)?\*by\*\s*\*Scotus\*)\]"
)
_EDITORS_NOTE_RE = re.compile(r"\bEditor['’]s\s+note\b", re.IGNORECASE)

# Bracketed italic Latin glosses like " [*ratio*]", " [*esse*]", " [*per se*]".
# Explicitly excludes footnotes (preceded by '^') and Markdown links (followed by '(').
_GLOSS_RE = re.compile(r"(?<!\^)\s*\[\*(?:[^*\[\]]|\*(?!\]))+\*\](?!\()")
# Also catch occasional double-bracket/space variants like " [*term*, *term2*]" or "[*term*]"
_GLOSS_DETECT_RE = re.compile(r"(?<!\^)\[\*[^\[\]]+\*\](?!\()")

# Citation numeral anchors (common scholastic & biblical citation abbreviations)
_CITE_NUM_RE = re.compile(
    r"\b(?:q\.|qq\.|a\.|art\.|d\.|dist\.|c\.|cap\.|ch\.|lib\.|bk\.|disp\.|dub\.|"
    r"sect\.|par\.|n\.|no\.|nn\.|p\.|pp\.|v\.|vv\.|fol\.|col\.|tit\.|tom\.|t\.|"
    r"prop\.|lect\.|tr\.|tract\.|qu\.|obj\.|ad|ch\.|chap\.|bk\.)\s*(\d+(?:[-–]\d+)?)",
    re.IGNORECASE,
)
_CHAPTER_VERSE_RE = re.compile(r"\b(\d{1,3}:\d{1,3}(?:[-–]\d{1,3})?)\b")

# Repetition loop detector (O(n) check, avoids catastrophic regex backtracking)


def has_loop(text: str, min_chunk: int = 30, repeats: int = 3) -> bool:
    """Return True if text contains a degenerate repetition loop (3+ consecutive repeats of >=30 chars)."""
    n = len(text)
    if n < min_chunk * repeats:
        return False
    # Fast O(n) anchor scan: check if any 16-char window repeats consecutively 3+ times
    seen: dict[str, list[int]] = {}
    for pos in range(0, n - 16):
        key = text[pos : pos + 16]
        prevs = seen.get(key)
        if prevs is not None:
            for p0 in prevs[-4:]:
                period = pos - p0
                if min_chunk <= period <= 600 and p0 + period * repeats <= n:
                    chunk = text[p0 : p0 + period]
                    if text[p0 : p0 + period * repeats] == chunk * repeats:
                        return True
            prevs.append(pos)
        else:
            seen[key] = [pos]
    return False

# High-confidence Latin-only function/scholastic words (rare or absent as standalone English words)
_LATIN_STRONG = frozenset(
    {
        "quod", "enim", "autem", "ergo", "igitur", "etiam", "sicut", "velut",
        "secundum", "propter", "praeterea", "respondeo", "dicendum", "videlicet",
        "scilicet", "unde", "tamen", "quia", "quoniam", "utrum", "aliquis",
        "aliquid", "aliqua", "aliquod", "omnis", "omnia", "omnium", "omnibus",
        "potest", "possunt", "oportet", "dicitur", "dicuntur", "sequitur",
        "patet", "manifestum", "huiusmodi", "eiusdem", "neque", "sive", "sed",
        "nam", "dum", "ubi", "ibi", "haec", "illa", "ille", "illud", "ipse",
        "ipsa", "ipsum", "suum", "suam", "suis", "eius", "eorum", "earum",
        "quae", "quem", "quam", "quibus", "quorum", "quarum", "sunt", "erat",
        "fuit", "esset", "essent", "fiat", "nec", "est", "vel", "cum", "tunc",
        "nunc", "ideo", "igitur", "itaque", "quidem", "quoque", "adhuc",
        "semper", "numquam", "nunquam", "nihil", "nullus", "nulla", "nullum",
        "solum", "tantum", "magis", "minus", "potius", "praeter", "inter",
        "circiter", "circa", "iuxta", "contra", "supra", "infra", "extra",
        "intra", "apud", "ante", "post", "sine", "absque", "propterea",
        "quapropter", "quatenus", "quamvis", "etsi", "licet", "nisi", "donec",
        "usque", "simul", "statim", "prius", "posterius", "primo", "secundo",
        "tertio", "quarto", "habere", "habet", "habent", "facit", "faciunt",
        "dicit", "dicunt", "videtur", "videntur", "intelligitur", "ostendit",
        "probat", "probatur", "ponit", "ponitur", "accipitur", "significat",
        "pertinet", "convenit", "competit", "consistit", "existit", "subsistit",
        "operatur", "causatur", "determinatur", "ordinatur", "comparatur",
        "differt", "repugnat", "implicat", "sufficit", "requiritur", "debet",
        "debent", "necesse", "impossibile", "possibile", "verum", "falsum",
        "bonum", "malum", "unum", "multa", "totum", "partem", "partis",
        "rationem", "ratione", "rationis", "essentiam", "essentiae", "naturam",
        "naturae", "formam", "formae", "materiam", "materiae", "potentiam",
        "potentiae", "actum", "actu", "virtutem", "virtute", "intellectus",
        "intellectum", "intellectu", "voluntas", "voluntatem", "voluntate",
        "animam", "animae", "corpus", "corporis", "corpore", "deus", "deum",
        "dei", "deo", "christus", "christi", "christo", "spiritus", "gratiam",
        "gratiae", "peccatum", "peccati", "legem", "legis", "fidem", "fidei",
        "caritatem", "caritatis", "scientiam", "scientiae", "veritatem",
        "veritatis", "principium", "principii", "finem", "finis", "causam",
        "causae", "effectum", "effectus", "modum", "modi", "locum", "loci",
        "tempus", "temporis", "motum", "motus", "rerum", "rebus", "hominis",
        "hominem", "homines", "hominibus", "angelus", "angeli", "angelorum",
    }
)
# Neutral connectors/prepositions allowed inside a Latin run
_LATIN_WEAK = frozenset(
    {
        "in", "ad", "ex", "de", "ab", "per", "pro", "sub", "et", "ut", "si",
        "non", "hoc", "his", "is", "id", "ea", "eo", "se", "a", "e", "o",
        "esse", "ens", "res", "rei", "rem", "vim", "vis", "vi", "via", "lex",
        "ars", "vox", "ius", "mos", "pars", "finis", "modus", "actus", "forma",
        "causa", "ratio", "natura", "anima", "mens", "ordo", "genus", "species",
        "materia", "potentia", "scientia", "veritas", "gratia", "persona",
    }
)
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")


def strip_wiki_links(text: str) -> str:
    """Replace Vetera Novis internal links ``[[display|target]]`` with ``display``."""
    return _WIKI_LINK_RE.sub(r"\1", text)


def strip_latin_glosses(text: str) -> tuple[str, int]:
    """Remove inline bracketed italic Latin glosses (``[*term*]``) without touching footnotes.

    Returns ``(cleaned_text, num_removed)``.
    """
    count = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return ""

    out = _GLOSS_RE.sub(_repl, text)
    # Clean any double spaces introduced right before punctuation
    out = re.sub(r"  +", " ", out)
    out = re.sub(r" ([.,;:?!])", r"\1", out)
    return out, count


def count_latin_glosses(text: str) -> int:
    """Count inline bracketed italic glosses ``[*...*]`` (excluding footnotes and links)."""
    return len(_GLOSS_DETECT_RE.findall(text))


def extract_footnotes(text: str) -> list[str]:
    """Extract balanced inline Markdown footnotes ``^[...]`` in document order."""
    notes: list[str] = []
    i = 0
    n = len(text)
    while i < n - 1:
        if text[i] == "^" and text[i + 1] == "[":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                ch = text[j]
                if ch == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                j += 1
            if depth == 0:
                notes.append(text[i + 2 : j - 1].strip())
                i = j
                continue
        i += 1
    return notes


def strip_footnotes(text: str) -> str:
    """Remove all balanced inline ``^[...]`` footnotes cleanly."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if i < n - 1 and text[i] == "^" and text[i + 1] == "[":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                ch = text[j]
                if ch == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                j += 1
            if depth == 0:
                i = j
                continue
        out.append(text[i])
        i += 1
    s = "".join(out)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r" ([.,;:?!])", r"\1", s)
    return s.strip()


def to_plain(text: str) -> str:
    """Convert Markdown scholastic text into clean plain prose (no markup, no footnotes, no glosses)."""
    s = strip_wiki_links(text)
    s = strip_footnotes(s)
    s, _ = strip_latin_glosses(s)
    # Strip Markdown links [label](url) -> label
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    # Strip heading markers and blockquote prefixes
    s = re.sub(r"(?m)^#{1,6}\s+", "", s)
    s = re.sub(r"(?m)^>\s?", "", s)
    # Strip bold/italic wrappers while keeping inner text
    s = re.sub(r"\*\*\*([^*]+)\*\*\*", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*\n]+)\*", r"\1", s)
    s = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"\1", s)
    # Collapse internal whitespace
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def count_editors_notes(text: str) -> int:
    """Count explicit ``Editor's note`` editorial footnotes in a block."""
    return len(_EDITORS_NOTE_RE.findall(text))


def normalize_inline_breaks(text: str) -> str:
    """Collapse hard PDF single-line wraps inside a single paragraph block into spaces.

    Preserves list-item/heading line boundaries if any remain inside a chunk.
    """
    lines = [ln.strip() for ln in text.split("\n")]
    out: list[str] = []
    for ln in lines:
        if not ln:
            continue
        if out and not re.match(r"^(?:[-*+#>]|\d+\.)\s+", ln):
            out[-1] = out[-1] + " " + ln
        else:
            out.append(ln)
    return "\n".join(out)


def normalize_source_quirks(text: str, *, is_english: bool = False) -> str:
    """Normalize corpus-specific formatting quirks without altering translation wording.

    - Collapses single intra-paragraph hard PDF line wraps into spaces (e.g. Simpson Ordinatio).
    - Converts Vatican-edition double-parentheses ``((...))`` to standard quotes ``"..."``.
    - Removes Simpson-specific inline cross-reference tags (``[n.466]``, ``[*Interpolation*]``)
      from English targets so the model learns his translation style, not his PDF annotations.
    """
    s = normalize_inline_breaks(text)
    s = _DOUBLE_PARENS_RE.sub(r'"\1"', s)
    if is_english:
        s = _SIMPSON_REF_RE.sub("", s)
    s = re.sub(r"  +", " ", s)
    s = re.sub(r" ([.,;:?!])", r"\1", s)
    return s.strip()


def clean_markdown(text: str, *, strip_glosses: bool = False, is_english: bool = False) -> str:
    """Normalize a Markdown block for training/eval (strip wiki links, quirks, optional glosses)."""
    s = strip_wiki_links(text).replace("\r\n", "\n").replace("\r", "\n")
    s = normalize_source_quirks(s, is_english=is_english)
    if strip_glosses:
        s, _ = strip_latin_glosses(s)
    return s.strip()


def split_blocks(md: str) -> list[str]:
    """Split a Markdown section into top-level alignment blocks.

    Matches Vetera Novis's block contract: blank-line-separated paragraphs/headings,
    splitting top-level Markdown list items into separate alignment units when a list
    block contains multiple ``- `` / ``* `` / ``1. `` items.
    """
    text = md.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    raw_chunks = [c.strip() for c in re.split(r"\n\s*\n+", text) if c.strip()]
    blocks: list[str] = []
    list_item_re = re.compile(r"^(?:[-*+]\s+|\d+\.\s+)")
    for chunk in raw_chunks:
        lines = chunk.split("\n")
        # Check if chunk is a multi-item top-level list
        if len(lines) > 1 and list_item_re.match(lines[0]):
            item_starts = [idx for idx, ln in enumerate(lines) if list_item_re.match(ln)]
            if len(item_starts) > 1:
                for k, start in enumerate(item_starts):
                    end = item_starts[k + 1] if k + 1 < len(item_starts) else len(lines)
                    item = "\n".join(lines[start:end]).strip()
                    if item:
                        blocks.append(item)
                continue
        # Skip horizontal rules
        if re.fullmatch(r"[-*_]{3,}", chunk):
            continue
        blocks.append(chunk)
    return blocks


def extract_citation_numerals(text: str) -> list[str]:
    """Extract numerals tied to scholarly/biblical citations for fidelity checks."""
    nums = [m.group(1) for m in _CITE_NUM_RE.finditer(text)]
    nums.extend(m.group(1) for m in _CHAPTER_VERSE_RE.finditer(text))
    return nums


_ENGLISH_STOP = frozenset(
    {
        "the", "and", "of", "to", "that", "is", "for", "with", "as", "which",
        "from", "by", "it", "this", "these", "those", "are", "be", "been",
        "was", "were", "have", "has", "had", "not", "but", "or", "if", "we",
        "they", "he", "she", "his", "her", "its", "their", "our", "all", "any",
        "some", "one", "two", "such", "also", "only", "more", "most", "than",
        "then", "when", "where", "what", "who", "whom", "whose", "how", "does",
        "do", "did", "can", "may", "must", "will", "would", "should", "could",
        "being", "because", "therefore", "however", "thus", "since", "hence",
        "though", "although", "while", "between", "through", "into", "upon",
        "without", "within", "under", "over", "about", "against", "before",
        "after", "above", "below", "same", "other", "another", "each", "every",
        "both", "either", "neither", "whether", "according", "says", "said",
        "shows", "proves", "conclusion", "object", "knows", "proper", "teaches",
    }
)
_LATIN_SUFFIX_RE = re.compile(
    r"(?:ae|am|arum|as|em|endum|andum|erunt|ibus|ii|is|ium|ntur|orum|os|tur|um|us)$"
)


def find_latin_leaks(en_text: str, min_run: int = 5, min_strong: int = 3) -> list[str]:
    """Detect untranslated Latin runs in English output (ignoring footnotes and short glosses).

    Returns a list of matched Latin word-run strings (empty if clean).
    """
    body = strip_footnotes(en_text)
    # Remove short parenthetical Latin phrases like (per se), (secundum quid)
    body = re.sub(r"\([^()]{1,40}\)", " ", body)
    words = _WORD_RE.findall(body)
    leaks: list[str] = []
    run: list[str] = []
    strong = 0
    gap = 0

    def _flush() -> None:
        nonlocal run, strong, gap
        if len(run) >= min_run and strong >= min_strong:
            leaks.append(" ".join(run))
        run = []
        strong = 0
        gap = 0

    for w in words:
        lw = w.lower()
        if lw in _LATIN_STRONG:
            run.append(w)
            strong += 1
            gap = 0
        elif lw in _LATIN_WEAK or (lw not in _ENGLISH_STOP and _LATIN_SUFFIX_RE.search(lw)):
            if run or lw in _LATIN_WEAK:
                run.append(w)
                gap = 0
        elif run and lw not in _ENGLISH_STOP and gap < 2:
            # Allow up to 2 inflected Latin words (-e, -i, -o) between strong Latin anchors
            run.append(w)
            gap += 1
        else:
            _flush()
    _flush()
    return leaks


def word_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    """Normalized lowercase word n-grams for train/test leak detection."""
    words = [w.lower() for w in _WORD_RE.findall(to_plain(text))]
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}
