# Dataset: EMNIST

## What is EMNIST?

**EMNIST** ("Extended MNIST") is a large dataset of handwritten characters —
digits **and** letters — derived from the same source as the famous MNIST digit
dataset. Each image is **28×28 grayscale**.

It comes in several *splits*. We use **Balanced**:

| Split | Classes | Notes |
|-------|---------|-------|
| ByClass | 62 | 0–9, A–Z, a–z; very imbalanced |
| **Balanced** | **47** | Merges look-alike cases (e.g. C/c); ~equal counts — **we use this** |
| Letters | 26 | Letters only |
| Digits / MNIST | 10 | Digits only |

**Why Balanced?** Roughly equal samples per class and merged ambiguous cases
(you can't tell handwritten `O` from `o`), so accuracy numbers are honest and
training is stable — ideal for a first project.

## The 47 classes (in index order)

```
0 1 2 3 4 5 6 7 8 9          (digits, indices 0–9)
A B C D E F G H I J K L M
N O P Q R S T U V W X Y Z    (uppercase, indices 10–35)
a b d e f g h n q r t        (lowercase that differ from uppercase, 36–46)
```

This exact string lives in `src/data.py` as `EMNIST_BALANCED_CLASSES`, and
`label_to_char(i)` maps a model output back to a character.

## ⚠️ The orientation quirk (don't skip this)

The EMNIST images that `torchvision` returns are **stored transposed** — display
one directly and it looks rotated 90° and mirrored. If you train on them as-is,
your model learns *sideways* characters and then fails on your upright photos.

**Fix:** a single transpose (swap rows and columns), done in `_deskew_emnist()`
inside `src/data.py`:

```python
def _deskew_emnist(img):
    return img.transpose(Image.TRANSPOSE)  # makes characters upright
```

This is a classic EMNIST "gotcha" and is worth a short paragraph in your thesis
(shows you understand your data).

## How we load it

`src/data.py` handles everything:

- Downloads EMNIST on first run into `data/`.
- Applies the orientation fix + normalization.
- Adds light augmentation (small rotations/shifts) **only** to the training set.
- Splits the official training set into **train / validation**, keeps the
  official **test** set untouched for the final number.

```python
from data import get_dataloaders
train_loader, val_loader, test_loader = get_dataloaders(batch_size=128)
```

## Licensing / citation

EMNIST is publicly released for research. Cite the EMNIST paper (Cohen et al.,
2017, *"EMNIST: an extension of MNIST to handwritten letters"*) in your thesis.
