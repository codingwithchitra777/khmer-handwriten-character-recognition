"""
dataset.py — turn a Hugging Face Khmer dataset into CRNN training tensors.

Each line image is converted to grayscale, resized to a fixed HEIGHT (32) while
keeping its aspect ratio, and turned into a [1, 32, W] tensor. Each label is
NFC-normalized and encoded to class indices with the Vocab.

`collate_fn` pads the variable-width images in a batch to a common width and packs
the CTC targets. Torch is imported here, so this trains on Colab (or any machine
with the requirements installed).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from crnn import IMG_HEIGHT
from vocab import Vocab

try:
    from khmer_unicode import normalize as normalize_label
except Exception:  # pragma: no cover
    import unicodedata

    def normalize_label(text: str) -> str:
        return " ".join(unicodedata.normalize("NFC", text).split())


def image_to_tensor(img, height: int = IMG_HEIGHT, max_width: int = 800) -> torch.Tensor:
    """PIL image -> [1, height, W] float tensor in [-1, 1], aspect-ratio preserved."""
    img = img.convert("L")  # grayscale
    w, h = img.size
    new_w = max(1, min(max_width, round(w * height / max(h, 1))))
    img = img.resize((new_w, height))
    arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W]
    arr = (arr - 0.5) / 0.5                           # normalize to [-1, 1]
    return torch.from_numpy(arr).unsqueeze(0)         # [1, H, W]


class KhmerLineDataset(Dataset):
    def __init__(self, hf_ds, vocab: Vocab, image_col: str, text_col: str,
                 height: int = IMG_HEIGHT, max_width: int = 800):
        self.ds = hf_ds
        self.vocab = vocab
        self.image_col = image_col
        self.text_col = text_col
        self.height = height
        self.max_width = max_width

    def __len__(self) -> int:
        return self.ds.num_rows

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        row = self.ds[i]
        label = normalize_label(str(row[self.text_col]))
        image = image_to_tensor(row[self.image_col], self.height, self.max_width)
        target = torch.tensor(self.vocab.encode(label), dtype=torch.long)
        return image, target, label


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, str]]):
    """
    Pad images to the batch's max width and pack CTC targets.

    Returns:
      images:        [B, 1, H, Wmax]
      targets:       [sum(target_lengths)]  (concatenated, as CTCLoss expects)
      target_lengths:[B]
      labels:        list[str]  (ground-truth text, for CER evaluation)
    """
    images, targets, labels = zip(*batch)
    h = images[0].shape[1]
    max_w = max(im.shape[2] for im in images)
    padded = torch.full((len(images), 1, h, max_w), -1.0, dtype=torch.float32)  # pad = white(-1)
    for i, im in enumerate(images):
        padded[i, :, :, : im.shape[2]] = im
    target_lengths = torch.tensor([t.numel() for t in targets], dtype=torch.long)
    flat_targets = torch.cat(targets) if len(targets) else torch.zeros(0, dtype=torch.long)
    return padded, flat_targets, target_lengths, list(labels)
