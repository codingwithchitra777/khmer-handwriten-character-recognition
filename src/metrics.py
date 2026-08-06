"""
metrics.py — Character Error Rate (CER) and Word Error Rate (WER) for Khmer OCR.

CER is THE standard OCR metric: it compares the predicted text to the ground
truth using edit (Levenshtein) distance, normalized by the reference length:

    CER = (insertions + deletions + substitutions) / (number of characters in truth)

0.0 is perfect; 0.1 means about one character error per ten characters. CER works
even when the prediction and truth have different lengths (plain accuracy can't).

Important Khmer notes:
- Compute CER on **Unicode code points** of the *normalized* string. Always run
  labels through `khmer_unicode.normalize()` first (NFC), or identical-looking
  clusters will count as errors.
- **WER is approximate for Khmer.** Khmer does not put spaces between words — a
  space separates phrases — so "words" here are just whitespace-separated chunks.
  Report CER as the primary metric and treat WER as a rough secondary signal.

Pure standard library, so it runs and tests anywhere. For large corpora you can
swap in the optional `python-Levenshtein` package for speed, but the result is
identical.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

try:  # optional fast path; not required
    from khmer_unicode import normalize as _normalize
except Exception:  # pragma: no cover - fallback if imported oddly
    import unicodedata

    def _normalize(text: str, collapse_spaces: bool = True) -> str:
        text = unicodedata.normalize("NFC", text)
        return " ".join(text.split()) if collapse_spaces else text


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance between two sequences (of chars or word tokens)."""
    # classic dynamic-programming table, kept to two rows for memory
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la

    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(
                prev[j] + 1,        # deletion
                cur[j - 1] + 1,     # insertion
                prev[j - 1] + cost, # substitution / match
            )
        prev = cur
    return prev[lb]


def cer(prediction: str, truth: str, normalize: bool = True) -> float:
    """
    Character Error Rate between a single prediction and truth.

    If truth is empty, returns 0.0 when prediction is also empty, else 1.0.
    """
    if normalize:
        prediction = _normalize(prediction)
        truth = _normalize(truth)
    if len(truth) == 0:
        return 0.0 if len(prediction) == 0 else 1.0
    return edit_distance(list(prediction), list(truth)) / len(truth)


def wer(prediction: str, truth: str, normalize: bool = True) -> float:
    """
    Word Error Rate (whitespace-tokenized). Approximate for Khmer — see module docstring.
    """
    if normalize:
        prediction = _normalize(prediction)
        truth = _normalize(truth)
    tp, tt = prediction.split(), truth.split()
    if len(tt) == 0:
        return 0.0 if len(tp) == 0 else 1.0
    return edit_distance(tp, tt) / len(tt)


def corpus_cer(pairs: Iterable[Tuple[str, str]], normalize: bool = True) -> float:
    """
    Micro-averaged CER over many (prediction, truth) pairs:
    total edits divided by total reference characters. This is the standard way to
    report CER for a whole test set (long lines count more than short ones).
    """
    total_edits = 0
    total_chars = 0
    for pred, truth in pairs:
        if normalize:
            pred = _normalize(pred)
            truth = _normalize(truth)
        total_edits += edit_distance(list(pred), list(truth))
        total_chars += len(truth)
    if total_chars == 0:
        return 0.0
    return total_edits / total_chars


# --- self-test --------------------------------------------------------------

if __name__ == "__main__":
    # Latin sanity checks (easy to reason about)
    assert edit_distance("kitten", "sitting") == 3
    assert cer("HELL0", "HELLO", normalize=False) == 1 / 5
    assert cer("", "", normalize=False) == 0.0
    assert cer("abc", "", normalize=False) == 1.0
    assert wer("the cat sat", "the dog sat", normalize=False) == 1 / 3

    # Khmer: two encodings that normalize to the same NFC form must score 0 CER
    import unicodedata
    a = "ខ្មែរ"
    b = unicodedata.normalize("NFD", a)  # decomposed form of the same text
    assert cer(b, a) == 0.0, "normalization should make these identical"

    # micro-average
    micro = corpus_cer([("HELLO", "HELLO"), ("WORLT", "WORLD")], normalize=False)
    assert abs(micro - (1 / 10)) < 1e-9, micro

    print("OK: metrics self-test passed")
