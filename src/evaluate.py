"""
evaluate.py — Measure how good the model / pipeline is.

Two kinds of evaluation:
  1) evaluate_emnist()  -> accuracy + confusion matrix on the clean EMNIST test set
  2) character_error_rate() -> CER between a predicted string and the truth
     (used to score the end-to-end pipeline on your real photos)

Run directly to evaluate a trained checkpoint on EMNIST:
    python src/evaluate.py --ckpt models/cnn_emnist.pt
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from data import get_dataloaders, EMNIST_BALANCED_CLASSES
from model import build_model


# ---------------------------------------------------------------------------
# Loading a saved checkpoint
# ---------------------------------------------------------------------------
def load_checkpoint(ckpt_path: str, device=None):
    """Rebuild a model from a checkpoint saved by train.py."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(ckpt.get("model_name", "cnn"))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    classes = ckpt.get("classes", EMNIST_BALANCED_CLASSES)
    return model, classes, device


# ---------------------------------------------------------------------------
# Character Error Rate (edit distance normalized by reference length)
# ---------------------------------------------------------------------------
def _levenshtein(a: str, b: str) -> int:
    """Minimum single-character edits (insert/delete/substitute) to turn a into b."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def character_error_rate(prediction: str, truth: str) -> float:
    """CER = edit_distance(prediction, truth) / len(truth). 0.0 == perfect."""
    if len(truth) == 0:
        return 0.0 if len(prediction) == 0 else 1.0
    return _levenshtein(prediction, truth) / len(truth)


# ---------------------------------------------------------------------------
# EMNIST test-set evaluation + confusion matrix figure
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_emnist(ckpt_path: str, data_dir: str = "data", save_dir: str = "results"):
    from sklearn.metrics import confusion_matrix, classification_report

    model, classes, device = load_checkpoint(ckpt_path)
    _, _, test_loader = get_dataloaders(data_dir=data_dir)

    all_preds, all_true = [], []
    for x, y in test_loader:
        x = x.to(device)
        preds = model(x).argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_true.append(y.numpy())
    all_preds = np.concatenate(all_preds)
    all_true = np.concatenate(all_true)

    acc = (all_preds == all_true).mean()
    print(f"EMNIST test accuracy: {acc:.4f}")
    print(classification_report(all_true, all_preds, target_names=list(classes), digits=3))

    _save_confusion_matrix(all_true, all_preds, classes, save_dir)
    return acc


def _save_confusion_matrix(y_true, y_pred, classes, save_dir):
    import matplotlib
    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(list(classes), fontsize=7)
    ax.set_yticklabels(list(classes), fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("EMNIST confusion matrix")
    out = os.path.join(save_dir, "confusion_matrix.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="models/cnn_emnist.pt")
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()
    evaluate_emnist(args.ckpt, data_dir=args.data_dir)
