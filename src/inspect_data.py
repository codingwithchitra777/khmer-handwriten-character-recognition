"""
inspect_data.py — download a Khmer dataset and LOOK at it.

Before training anything, understand your data. This tool:
  1. downloads a registered dataset (first run caches it under data/hf/),
  2. prints its size, splits, and detected columns,
  3. shows a few normalized label examples,
  4. aggregates Khmer character-category statistics (how many coeng clusters, etc.),
  5. saves a few sample images to results/ so you can eyeball the handwriting.

Usage (from the repo root):
    python src/inspect_data.py --dataset soyvitou-handwritten --n 8
    python src/inspect_data.py --list

Requires `pip install -r requirements.txt` (needs the `datasets` package).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

# Windows terminals default to cp1252 and cannot print Khmer — force UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import data as kdata
import khmer_unicode as ku


def cmd_list() -> None:
    print("Registered datasets:")
    for short, spec in kdata.DATASETS.items():
        print(f"  {short:22s} [{spec.kind}]  {spec.hf_id}")
        print(f"  {'':22s} {spec.note}")


def cmd_inspect(name: str, split: str | None, n: int, out_dir: str) -> None:
    spec = kdata.DATASETS[name]
    print(f"Loading '{name}'  ({spec.hf_id}, kind={spec.kind}) ...")
    if spec.kind != "handwritten":
        print("  NOTE: this is NOT handwritten data — use it for pretraining only,")
        print("        never to report a handwritten-accuracy number.")

    ds = kdata.load(name, split=split)

    # Some datasets return a DatasetDict (multiple splits); pick one to inspect.
    if hasattr(ds, "keys") and not hasattr(ds, "features"):
        first = list(ds.keys())[0]
        print(f"  splits: {list(ds.keys())} — inspecting '{first}'")
        ds = ds[first]

    print(f"  rows: {ds.num_rows}")
    print(f"  features: {list(ds.features)}")

    os.makedirs(out_dir, exist_ok=True)
    agg = Counter()
    n_norm_changed = 0
    shown = 0

    for img, label in kdata.iter_pairs(ds, spec):
        if shown < n:
            raw_ok = ku.is_normalized(label)  # label is already normalized here
            print(f"  [{shown}] ({len(label)} cp) {label!r}")
            # save the image if it looks like a PIL image
            try:
                path = os.path.join(out_dir, f"{name}_sample_{shown:02d}.png")
                img.save(path)
            except Exception:
                pass
            shown += 1
        stats = ku.describe(label)
        for k, v in stats.items():
            agg[k] += v
        if shown >= n and n > 0 and shown >= min(n, ds.num_rows):
            # keep aggregating stats over the whole set only if it's small
            if ds.num_rows > 5000:
                break

    print("\nAggregate character stats (over inspected rows):")
    for k in ("code_points", "clusters", "consonant", "coeng", "dependent_vowel",
              "independent_vowel", "sign", "digit", "khmer_punct", "space", "other"):
        if agg.get(k):
            print(f"  {k:18s}: {agg[k]}")
    if agg.get("coeng"):
        print(f"\n  -> ~{agg['coeng']} coeng subscripts seen — the stacking your model must handle.")
    print(f"\nSaved up to {n} sample image(s) to {out_dir}/")


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect a Khmer OCR dataset")
    p.add_argument("--dataset", default="soyvitou-handwritten")
    p.add_argument("--split", default=None, help="e.g. train / test (default: auto)")
    p.add_argument("--n", type=int, default=8, help="number of samples to show/save")
    p.add_argument("--out-dir", default="results/data_samples")
    p.add_argument("--list", action="store_true", help="list datasets and exit")
    args = p.parse_args()

    if args.list:
        cmd_list()
        return
    cmd_inspect(args.dataset, args.split, args.n, args.out_dir)


if __name__ == "__main__":
    main()
