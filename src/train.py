"""
train.py — Train the character recognizer on EMNIST.

Usage:
    python src/train.py --epochs 10 --model cnn
    python src/train.py --epochs 15 --model vit   # optional comparison

Saves the best checkpoint (by validation accuracy) to models/<model>_emnist.pt.
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn
from tqdm import tqdm

from data import get_dataloaders, NUM_CLASSES, EMNIST_BALANCED_CLASSES
from model import build_model


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> int:
    """Number of correct predictions in a batch."""
    return (logits.argmax(dim=1) == targets).sum().item()


@torch.no_grad()
def evaluate_loader(model, loader, device) -> float:
    """Return accuracy (0..1) over an entire DataLoader."""
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += _accuracy(model(x), y)
        total += y.size(0)
    return correct / max(total, 1)


def train(args) -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir, batch_size=args.batch_size
    )

    model = build_model(args.model).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"{args.model}_emnist.pt")

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = correct = total = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            correct += _accuracy(logits, y)
            total += y.size(0)
            pbar.set_postfix(loss=running_loss / total, acc=correct / total)

        scheduler.step()
        val_acc = evaluate_loader(model, val_loader, device)
        print(f"  -> val accuracy: {val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save(
                {
                    "model_name": args.model,
                    "state_dict": model.state_dict(),
                    "classes": EMNIST_BALANCED_CLASSES,
                    "num_classes": NUM_CLASSES,
                    "val_acc": val_acc,
                },
                ckpt_path,
            )
            print(f"  -> saved new best checkpoint to {ckpt_path}")

    test_acc = evaluate_loader(model, test_loader, device)
    print(f"\nBest val accuracy: {best_val:.4f}")
    print(f"Final TEST accuracy: {test_acc:.4f}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train EMNIST character recognizer")
    p.add_argument("--model", default="cnn", choices=["cnn", "vit"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="models")
    return p


if __name__ == "__main__":
    train(build_argparser().parse_args())
