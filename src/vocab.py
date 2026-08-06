"""
vocab.py — character vocabulary and CTC decoding for the CRNN baseline.

A CRNN+CTC model predicts, for each horizontal slice of the image, one symbol from
a fixed alphabet plus a special "blank". This file:
  - builds the alphabet (character <-> integer index) from the training labels,
  - encodes a label string to indices and back,
  - implements greedy CTC decoding (collapse repeats, drop blanks).

Index 0 is reserved for the CTC **blank**. Real characters get indices 1..N.

Pure standard library, so the logic is unit-tested here without torch.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Iterable, List

BLANK_INDEX = 0
BLANK_TOKEN = "<blank>"


class Vocab:
    def __init__(self, chars: List[str]):
        # chars: the alphabet in index order, NOT including blank.
        self.chars = list(chars)
        self.itos = [BLANK_TOKEN] + self.chars           # index -> symbol
        self.stoi = {c: i + 1 for i, c in enumerate(self.chars)}  # char -> index (1..N)

    def __len__(self) -> int:
        return len(self.itos)  # includes blank

    @property
    def num_classes(self) -> int:
        return len(self.itos)

    # --- build ---
    @classmethod
    def build(cls, labels: Iterable[str], min_freq: int = 1) -> "Vocab":
        """Build a vocabulary from label strings (each already NFC-normalized)."""
        counter = Counter()
        for label in labels:
            counter.update(label)
        chars = sorted(c for c, n in counter.items() if n >= min_freq)
        return cls(chars)

    @classmethod
    def full_khmer(cls) -> "Vocab":
        """
        A fixed alphabet covering the whole Khmer block + space. Use this shared
        vocab so a model pretrained on synthetic data can be fine-tuned on real
        handwriting without the output layer size changing.
        """
        cps = list(range(0x1780, 0x17A3))     # consonants
        cps += list(range(0x17A3, 0x17B6))    # independent vowels
        cps += list(range(0x17B6, 0x17D2))    # dependent vowels + signs
        cps += [0x17D2]                        # coeng
        cps += list(range(0x17D4, 0x17DD))    # punctuation/symbols
        cps += list(range(0x17E0, 0x17EA))    # digits
        chars = [chr(c) for c in cps] + [" "]
        return cls(sorted(set(chars)))

    # --- encode / decode ---
    def encode(self, text: str) -> List[int]:
        """Text -> list of class indices (skips characters not in the vocab)."""
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, indices: Iterable[int]) -> str:
        """List of class indices -> text (blank/OOB indices are skipped)."""
        out = []
        for i in indices:
            if i == BLANK_INDEX:
                continue
            if 0 <= i < len(self.itos):
                out.append(self.itos[i])
        return "".join(out)

    # --- persistence ---
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chars": self.chars}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["chars"])


def ctc_greedy_decode(frame_indices: Iterable[int], blank: int = BLANK_INDEX) -> List[int]:
    """
    Collapse a per-frame argmax sequence into class indices, CTC-style:
    remove consecutive duplicates, then remove blanks.

    Example: [b, a, a, b, b, b, a]  ->  [a, a]  (with b = blank)
    """
    out: List[int] = []
    prev = object()  # sentinel that won't equal any int
    for idx in frame_indices:
        if idx != prev:
            if idx != blank:
                out.append(idx)
            prev = idx
    return out


# --- self-test --------------------------------------------------------------

if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    labels = ["ខ្មែរ", "សួស្តី", "ខ្មែរ"]
    v = Vocab.build(labels)
    print("alphabet size (incl blank):", len(v))

    # round-trip encode/decode
    for text in labels:
        enc = v.encode(text)
        assert v.decode(enc) == text, (text, enc, v.decode(enc))

    # CTC collapse: blank=0, "a a - a" (1,1,0,1) -> [1,1]
    assert ctc_greedy_decode([1, 1, 0, 1]) == [1, 1]
    assert ctc_greedy_decode([0, 2, 2, 0, 0, 3]) == [2, 3]
    assert ctc_greedy_decode([0, 0, 0]) == []

    # full pipeline: frames -> collapse -> decode text
    frames = []
    for i in v.encode("ខ្មែរ"):
        frames += [i, i, BLANK_INDEX]  # duplicate + blank between chars
    assert v.decode(ctc_greedy_decode(frames)) == "ខ្មែរ"

    # save/load
    import tempfile, os
    p = os.path.join(tempfile.gettempdir(), "khmer_vocab_test.json")
    v.save(p)
    v2 = Vocab.load(p)
    assert v2.itos == v.itos
    print("OK: vocab + ctc_greedy_decode self-test passed")
