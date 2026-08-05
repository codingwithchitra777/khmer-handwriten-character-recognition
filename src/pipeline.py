"""
pipeline.py — The end-to-end OCR system: image file -> recognized text.

Steps:  preprocess -> segment -> recognize each crop with the CNN -> join text.

Usage:
    python src/pipeline.py --image data/real/sample_01.jpg
    python src/pipeline.py --image data/real/sample_01.jpg --ckpt models/cnn_emnist.pt
"""

from __future__ import annotations

import argparse
import os
from typing import List

import cv2
import numpy as np
import torch
from PIL import Image

from data import build_transform
from evaluate import load_checkpoint
from preprocess import preprocess_image
from segment import segment_characters, draw_boxes, CharBox


# Transform for pipeline crops: they are ALREADY upright, so DON'T re-orient.
_CROP_TRANSFORM = build_transform(train=False, fix_orientation=False)


@torch.no_grad()
def recognize_crops(model, classes, device, chars: List[CharBox]) -> List[str]:
    """Classify each 28x28 crop and return the predicted characters."""
    if not chars:
        return []
    batch = torch.stack([
        _CROP_TRANSFORM(Image.fromarray(c.image)) for c in chars
    ]).to(device)
    preds = model(batch).argmax(dim=1).cpu().numpy()
    return [classes[int(p)] for p in preds]


def image_to_text(
    image_path: str,
    ckpt_path: str = "models/cnn_emnist.pt",
    save_debug: bool = True,
    debug_dir: str = "results",
) -> str:
    """Run the whole pipeline on one image and return the recognized string."""
    model, classes, device = load_checkpoint(ckpt_path)

    binary = preprocess_image(image_path)
    chars, space_after = segment_characters(binary)
    predicted = recognize_crops(model, classes, device, chars)

    # Reconstruct the text, inserting spaces where segmentation found gaps.
    out = []
    for ch, space in zip(predicted, space_after):
        out.append(ch)
        if space:
            out.append(" ")
    text = "".join(out).strip()

    if save_debug:
        os.makedirs(debug_dir, exist_ok=True)
        vis = draw_boxes(binary, chars)
        base = os.path.splitext(os.path.basename(image_path))[0]
        out_path = os.path.join(debug_dir, f"{base}_debug.png")
        cv2.imwrite(out_path, vis)
        print(f"Saved debug visualization -> {out_path}")

    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="OCR: image -> text")
    ap.add_argument("--image", required=True)
    ap.add_argument("--ckpt", default="models/cnn_emnist.pt")
    args = ap.parse_args()

    result = image_to_text(args.image, ckpt_path=args.ckpt)
    print("\nRecognized text:")
    print(result)
