"""
data.py — Loading EMNIST and preparing it for training.

EMNIST ("Extended MNIST") is like MNIST but with letters AND digits.
We use the **Balanced** split: 47 classes, roughly equal number of samples each.

------------------------------------------------------------------------------
THE ORIENTATION QUIRK (important, read this!)
------------------------------------------------------------------------------
The EMNIST images that torchvision gives us are stored *transposed*: if you
display one directly it looks rotated 90 degrees and mirrored. Our real-world
photos will be upright, so we must make EMNIST upright too — otherwise the model
learns "sideways" characters and fails on real input.

The fix is a single transpose (swap rows and columns). We do it in `_deskew_emnist`.
This is one of the classic "gotchas" of using EMNIST and is worth a paragraph in
your thesis.
"""

from __future__ import annotations

from PIL import Image
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# Class labels for EMNIST "balanced" (47 classes, in this exact index order).
#   indices 0-9   -> digits 0..9
#   indices 10-35 -> uppercase A..Z
#   indices 36-46 -> a subset of lowercase letters that look different from
#                    their uppercase form: a b d e f g h n q r t
# ---------------------------------------------------------------------------
EMNIST_BALANCED_CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
NUM_CLASSES = len(EMNIST_BALANCED_CLASSES)  # 47


def label_to_char(label: int) -> str:
    """Turn a model output index (0..46) into the character it represents."""
    return EMNIST_BALANCED_CLASSES[label]


def _deskew_emnist(img: Image.Image) -> Image.Image:
    """Correct the EMNIST orientation so characters are upright.

    Image.TRANSPOSE flips across the top-left/bottom-right diagonal, which
    undoes EMNIST's rotate+mirror storage format.
    """
    return img.transpose(Image.TRANSPOSE)


# EMNIST pixel statistics (used to normalize inputs to ~zero mean / unit std).
EMNIST_MEAN = (0.1751,)
EMNIST_STD = (0.3332,)


def build_transform(train: bool = False, fix_orientation: bool = True):
    """Build the preprocessing applied to every 28x28 image.

    Set ``fix_orientation=True`` for raw EMNIST PIL images (they need the
    transpose). For character crops coming from our OCR pipeline — which are
    already upright — pass ``fix_orientation=False``.

    ``train=True`` adds light random augmentation so the model generalizes
    better to messy real handwriting.
    """
    steps = []
    if fix_orientation:
        steps.append(transforms.Lambda(_deskew_emnist))

    if train:
        # Small rotations/shifts mimic the natural variation in handwriting.
        steps.append(
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1))
        )

    steps += [
        transforms.ToTensor(),                      # [0,1] float tensor, shape (1,28,28)
        transforms.Normalize(EMNIST_MEAN, EMNIST_STD),
    ]
    return transforms.Compose(steps)


def get_dataloaders(
    data_dir: str = "data",
    batch_size: int = 128,
    val_fraction: float = 0.1,
    num_workers: int = 0,
    seed: int = 42,
):
    """Return (train_loader, val_loader, test_loader) for EMNIST balanced.

    On first run this downloads EMNIST into ``data_dir`` (~500 MB).
    """
    train_tf = build_transform(train=True)
    eval_tf = build_transform(train=False)

    # Full official training set (we carve a validation slice out of it).
    full_train = datasets.EMNIST(
        root=data_dir, split="balanced", train=True, download=True, transform=train_tf
    )
    test_set = datasets.EMNIST(
        root=data_dir, split="balanced", train=False, download=True, transform=eval_tf
    )

    # Reproducible train/val split.
    val_size = int(len(full_train) * val_fraction)
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(
        full_train, [train_size, val_size], generator=generator
    )
    # The validation slice should NOT use random augmentation. We can't easily
    # swap the transform on a Subset, so we point it at an un-augmented copy.
    val_set.dataset = datasets.EMNIST(
        root=data_dir, split="balanced", train=True, download=False, transform=eval_tf
    )

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Quick smoke test: print dataset sizes and one batch shape.
    tr, va, te = get_dataloaders(batch_size=64)
    xb, yb = next(iter(tr))
    print(f"classes: {NUM_CLASSES}")
    print(f"train batches: {len(tr)}, val: {len(va)}, test: {len(te)}")
    print(f"batch x shape: {tuple(xb.shape)}, y shape: {tuple(yb.shape)}")
    print("first labels ->", [label_to_char(int(i)) for i in yb[:10]])
