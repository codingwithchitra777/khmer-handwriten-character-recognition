"""
train_crnn.py — train the CRNN (CTC) baseline on a Khmer dataset.

This produces your FIRST Character Error Rate number — the point of the baseline.
Run it on a GPU (Google Colab). It:
  1. loads a registered dataset (see data.py),
  2. builds the character vocabulary from the training labels,
  3. trains the CRNN with CTC loss,
  4. evaluates greedy-decoded CER on a validation split,
  5. saves the best checkpoint and the vocabulary.

Usage (from the repo root):
    python src/train_crnn.py --dataset soyvitou-handwritten --epochs 20

Tip: add --max-samples 500 for a quick smoke run before a full train.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import data as kdata
from crnn import IMG_HEIGHT, build_crnn
from dataset import KhmerLineDataset, collate_fn
from metrics import corpus_cer
from vocab import Vocab, ctc_greedy_decode


def _pick_split(ds, split):
    """Return a single split from a possibly-DatasetDict object."""
    if hasattr(ds, "features"):  # already a single Dataset
        return ds
    keys = list(ds.keys())
    chosen = split if split in keys else ("train" if "train" in keys else keys[0])
    print(f"  available splits: {keys} -> using '{chosen}'")
    return ds[chosen]


@torch.no_grad()
def evaluate(model, loader, vocab, device) -> float:
    """Greedy-decode the whole loader and return micro-averaged CER."""
    model.eval()
    pairs = []
    for images, _targets, _tlens, labels in loader:
        images = images.to(device)
        logits = model(images)              # [T, B, C]
        preds = logits.argmax(2).permute(1, 0)  # [B, T]
        for row, truth in zip(preds.tolist(), labels):
            pairs.append((vocab.decode(ctc_greedy_decode(row)), truth))
    return corpus_cer(pairs)


def main() -> None:
    p = argparse.ArgumentParser(description="Train CRNN/CTC baseline on Khmer")
    p.add_argument("--dataset", default="soyvitou-handwritten")
    p.add_argument("--split", default=None)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--max-samples", type=int, default=0, help="cap dataset size for a quick run (0 = all)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--out-dir", default="models")
    p.add_argument("--out-name", default="crnn_khmer", help="checkpoint base name")
    p.add_argument("--vocab", default=None, help="path to an existing vocab json (for fine-tuning)")
    p.add_argument("--vocab-preset", choices=["data", "khmer"], default="data",
                   help="'data' = build from labels; 'khmer' = full Khmer block (shared vocab)")
    p.add_argument("--init-from", default=None, help="checkpoint .pt to load weights from (pretrain -> fine-tune)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- load + split ---
    if args.dataset.startswith("local:"):
        directory = args.dataset[len("local:"):]
        spec = kdata.DatasetSpec(hf_id=directory, kind="synthetic")
        ds = kdata.load_local(directory)
        print(f"  local dataset: {directory}")
    else:
        spec = kdata.DATASETS[args.dataset]
        ds = _pick_split(kdata.load(args.dataset, split=args.split), args.split)
    if args.max_samples and args.max_samples < ds.num_rows:
        ds = ds.select(range(args.max_samples))
    image_col, text_col = kdata._detect_columns(ds, spec)
    print(f"  columns -> image: '{image_col}', text: '{text_col}'; rows: {ds.num_rows}")

    split = ds.train_test_split(test_size=args.val_frac, seed=42)
    train_ds, val_ds = split["train"], split["test"]

    # --- vocabulary ---
    # For pretrain -> fine-tune, use a SHARED vocab so the output layer matches:
    #   pretrain with  --vocab-preset khmer   (and it is saved),
    #   fine-tune with --vocab <that json>    (and --init-from <pretrain ckpt>).
    if args.vocab:
        vocab = Vocab.load(args.vocab)
        print(f"  loaded vocab from {args.vocab}")
    elif args.vocab_preset == "khmer":
        vocab = Vocab.full_khmer()
        print("  using full Khmer-block vocab (shared, for pretrain/fine-tune)")
    else:
        from dataset import normalize_label
        train_labels = [normalize_label(str(t)) for t in train_ds[text_col]]
        vocab = Vocab.build(train_labels)
    print(f"  vocabulary size (incl. blank): {vocab.num_classes}")

    train_loader = DataLoader(
        KhmerLineDataset(train_ds, vocab, image_col, text_col, IMG_HEIGHT),
        batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
        num_workers=args.num_workers)
    val_loader = DataLoader(
        KhmerLineDataset(val_ds, vocab, image_col, text_col, IMG_HEIGHT),
        batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
        num_workers=args.num_workers)

    # --- model / loss / optim ---
    model = build_crnn(vocab.num_classes).to(device)
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device)
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"  initialized weights from {args.init_from} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")
        if unexpected:
            print("  NOTE: output layer size differs — use a shared --vocab to reuse it fully.")
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"{args.out_name}.pt")
    vocab_path = os.path.join(args.out_dir, f"{args.out_name}_vocab.json")
    vocab.save(vocab_path)

    best_cer = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for images, targets, target_lengths, _labels in pbar:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)                       # [T, B, C]
            T, B, _ = logits.shape
            input_lengths = torch.full((B,), T, dtype=torch.long)
            loss = criterion(logits, targets, input_lengths, target_lengths)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # CTC can spike
            optimizer.step()

            running += loss.item()
            pbar.set_postfix(loss=running / (pbar.n + 1))

        val_cer = evaluate(model, val_loader, vocab, device)
        print(f"  -> val CER: {val_cer:.4f}")
        if val_cer < best_cer:
            best_cer = val_cer
            torch.save({"state_dict": model.state_dict(),
                        "chars": vocab.chars,
                        "img_height": IMG_HEIGHT,
                        "val_cer": val_cer}, ckpt_path)
            print(f"  -> saved best checkpoint (CER {val_cer:.4f}) to {ckpt_path}")

    print(f"\nBest val CER: {best_cer:.4f}")
    print("Log this number in EXPERIMENTS.md.")


if __name__ == "__main__":
    main()
