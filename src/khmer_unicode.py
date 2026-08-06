"""
khmer_unicode.py — Khmer Unicode utilities for the OCR thesis.

Why this file exists (read this, it matters):

Khmer is written by *composing* glyphs. A base consonant can carry a subscript
consonant (`coeng`, U+17D2 + a consonant) stacked BELOW it, plus vowel signs
attached above/below/left/right. The SAME visible cluster can be typed as
different byte sequences. If your ground-truth labels are stored inconsistently,
your Character Error Rate (CER) will be wrong for reasons that have nothing to do
with your model.

So: **every label must be normalized to a canonical form (Unicode NFC) before it
is used for training or evaluation.** That is the single most important thing this
module does. Everything else here is analysis helpers.

This module uses only the Python standard library, so it runs anywhere.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Iterator

# --- Khmer Unicode block (U+1780 .. U+17FF) code-point ranges ---------------
# Ranges are approximate category boundaries; they are good enough for
# normalization checks and dataset statistics.

COENG = "្"          # the subscript marker: COENG + consonant = subscript

_CONSONANT = range(0x1780, 0x17A3)          # ក .. អ  (base consonants)
_INDEP_VOWEL = range(0x17A3, 0x17B6)         # independent vowels
_DEP_VOWEL = range(0x17B6, 0x17C6)           # dependent vowel signs
_SIGN = set(range(0x17C6, 0x17D2)) | {0x17D3, 0x17DD}  # diacritics/signs
_DIGIT = range(0x17E0, 0x17EA)               # Khmer digits ០ .. ៩
_PUNCT = set(range(0x17D4, 0x17DD))          # Khmer punctuation/symbols


def _cp(ch: str) -> int:
    return ord(ch[0]) if ch else -1


# --- character predicates ---------------------------------------------------

def is_khmer(ch: str) -> bool:
    """True if ch is in the Khmer Unicode block."""
    return 0x1780 <= _cp(ch) <= 0x17FF


def is_consonant(ch: str) -> bool:
    return _cp(ch) in _CONSONANT


def is_independent_vowel(ch: str) -> bool:
    return _cp(ch) in _INDEP_VOWEL


def is_dependent_vowel(ch: str) -> bool:
    return _cp(ch) in _DEP_VOWEL


def is_sign(ch: str) -> bool:
    return _cp(ch) in _SIGN


def is_coeng(ch: str) -> bool:
    return ch == COENG


def is_digit(ch: str) -> bool:
    return _cp(ch) in _DIGIT


def is_base(ch: str) -> bool:
    """A base that can start an orthographic cluster."""
    return is_consonant(ch) or is_independent_vowel(ch)


# --- the important part: normalization --------------------------------------

def normalize(text: str, collapse_spaces: bool = True) -> str:
    """
    Canonicalize a Khmer string for training / evaluation.

    - Applies Unicode **NFC** normalization, which reorders combining marks into a
      canonical order (so visually-identical clusters compare equal).
    - Optionally collapses runs of ASCII/space whitespace to a single space and
      strips the ends (Khmer uses spaces to separate phrases, not words).

    ALWAYS run labels through this before computing CER/WER or feeding a model.
    """
    text = unicodedata.normalize("NFC", text)
    if collapse_spaces:
        text = " ".join(text.split())
    return text


def is_normalized(text: str) -> bool:
    """True if text is already NFC-normalized (no reordering needed)."""
    return unicodedata.is_normalized("NFC", text)


# --- analysis helpers (for dataset stats, not required for training) --------

def iter_clusters(text: str) -> Iterator[str]:
    """
    Split text into rough Khmer orthographic syllable clusters.

    A cluster = a base (consonant / independent vowel), followed by any number of
    (COENG + consonant) subscripts, followed by any trailing vowel signs /
    diacritics. Non-Khmer characters are yielded one at a time.

    This is an approximation for analysis (e.g. "how many stacked clusters are in
    my data?"), not a rendering-accurate segmenter.
    """
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if is_base(ch):
            j = i + 1
            # consume coeng + following consonant, possibly repeated
            while j + 1 < n and text[j] == COENG:
                j += 2
            # consume trailing dependent vowels / signs
            while j < n and (is_dependent_vowel(text[j]) or is_sign(text[j])):
                j += 1
            yield text[i:j]
            i = j
        else:
            yield ch
            i += 1


def describe(text: str) -> dict:
    """Return counts of character categories in text (for dataset statistics)."""
    counts = Counter()
    for ch in text:
        if is_coeng(ch):
            counts["coeng"] += 1
        elif is_consonant(ch):
            counts["consonant"] += 1
        elif is_independent_vowel(ch):
            counts["independent_vowel"] += 1
        elif is_dependent_vowel(ch):
            counts["dependent_vowel"] += 1
        elif is_sign(ch):
            counts["sign"] += 1
        elif is_digit(ch):
            counts["digit"] += 1
        elif _cp(ch) in _PUNCT:
            counts["khmer_punct"] += 1
        elif ch.isspace():
            counts["space"] += 1
        else:
            counts["other"] += 1
    counts["clusters"] = sum(1 for _ in iter_clusters(text))
    counts["code_points"] = len(text)
    return dict(counts)


# --- self-test --------------------------------------------------------------

if __name__ == "__main__":
    # Windows terminals default to cp1252 and cannot print Khmer — force UTF-8.
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    # "ខ្មែរ" (Khmer) contains a coeng-stacked cluster: ខ + [COENG + ម] + ែ + រ
    sample = "ខ្ញុំស្រឡាញ់ភាសាខ្មែរ"  # "I love the Khmer language"
    print("sample:", sample)
    print("already NFC?", is_normalized(sample))
    norm = normalize(sample)
    print("normalized == sample:", norm == unicodedata.normalize("NFC", sample))
    print("clusters:", list(iter_clusters(norm)))
    print("describe:", describe(norm))

    # normalization must be idempotent
    assert normalize(normalize(sample)) == normalize(sample)
    # a coeng cluster should be detected
    assert any(COENG in c for c in iter_clusters(norm)), "expected a coeng cluster"
    print("OK: khmer_unicode self-test passed")
