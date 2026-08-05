"""
segment.py — Split a cleaned image into individual character crops.

Input:  a binary image (white ink on black background) from preprocess.py
Output: character crops in reading order, plus their bounding boxes and
        detected word spaces (so we can put spaces back into the text).

Approach (classic, beginner-friendly):
  * find connected components (each blob of ink = one character)
  * throw away tiny specks and huge blobs (noise / borders)
  * group boxes into lines by their vertical position
  * within each line, sort left-to-right and detect big gaps as spaces
  * normalize every crop to a 28x28 EMNIST-style image

SCOPE: this assumes characters are *separated* (not cursive). That is an
intentional limitation of the thesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass
class CharBox:
    """One detected character: its pixel box and its normalized 28x28 crop."""
    x: int
    y: int
    w: int
    h: int
    image: np.ndarray  # 28x28 uint8, white on black (EMNIST-style)


def find_char_boxes(
    binary: np.ndarray,
    min_area: int = 20,
    max_area_frac: float = 0.5,
) -> List[tuple]:
    """Return raw (x, y, w, h) boxes for plausible characters.

    ``min_area`` drops specks; ``max_area_frac`` drops blobs bigger than that
    fraction of the whole image (usually the page border).
    """
    num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    img_area = binary.shape[0] * binary.shape[1]
    boxes = []
    for i in range(1, num):  # 0 is the background
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        if w * h > max_area_frac * img_area:
            continue
        boxes.append((x, y, w, h))
    return boxes


def _group_into_lines(boxes: List[tuple]) -> List[List[tuple]]:
    """Group boxes into text lines by vertical overlap, top line first."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[1])  # by top y
    median_h = np.median([b[3] for b in boxes])
    lines: List[List[tuple]] = []
    for b in boxes:
        cy = b[1] + b[3] / 2
        placed = False
        for line in lines:
            ly = np.mean([bb[1] + bb[3] / 2 for bb in line])
            if abs(cy - ly) < 0.6 * median_h:
                line.append(b)
                placed = True
                break
        if not placed:
            lines.append([b])
    return lines


def normalize_crop(binary: np.ndarray, box: tuple, out_size: int = 28) -> np.ndarray:
    """Turn one character's bounding box into an EMNIST-style 28x28 image.

    Mimics MNIST preprocessing: fit the glyph in a 20x20 area, then center it by
    its center of mass inside a 28x28 black canvas.
    """
    x, y, w, h = box
    crop = binary[y:y + h, x:x + w]

    # Scale the longest side to 20 px, preserving aspect ratio.
    scale = 20.0 / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Paste into the middle of a 28x28 canvas.
    canvas = np.zeros((out_size, out_size), dtype=np.uint8)
    ox, oy = (out_size - new_w) // 2, (out_size - new_h) // 2
    canvas[oy:oy + new_h, ox:ox + new_w] = crop

    # Shift so the center of mass sits at the image center (like MNIST).
    m = cv2.moments(canvas)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        shift_x = int(round(out_size / 2 - cx))
        shift_y = int(round(out_size / 2 - cy))
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, M, (out_size, out_size), borderValue=0)
    return canvas


def segment_characters(binary: np.ndarray) -> tuple[List[CharBox], List[bool]]:
    """Full segmentation.

    Returns:
        chars      : list of CharBox in reading order
        space_after: list[bool] parallel to chars; True means a word-space
                     follows this character (used to reconstruct text)
    """
    raw_boxes = find_char_boxes(binary)
    lines = _group_into_lines(raw_boxes)

    chars: List[CharBox] = []
    space_after: List[bool] = []

    for li, line in enumerate(lines):
        line = sorted(line, key=lambda b: b[0])  # left to right
        widths = [b[2] for b in line]
        median_w = np.median(widths) if widths else 0

        for i, box in enumerate(line):
            chars.append(
                CharBox(*box[:2], box[2], box[3], normalize_crop(binary, box))
            )
            # Decide if a space follows: large horizontal gap to the next box.
            is_space = False
            if i + 1 < len(line):
                gap = line[i + 1][0] - (box[0] + box[2])
                is_space = gap > 0.6 * median_w
            elif li + 1 < len(lines):
                is_space = True  # line break behaves like a space
            space_after.append(is_space)

    return chars, space_after


def draw_boxes(binary: np.ndarray, chars: List[CharBox]) -> np.ndarray:
    """Return a BGR debug image with a green rectangle around each character."""
    vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    for c in chars:
        cv2.rectangle(vis, (c.x, c.y), (c.x + c.w, c.y + c.h), (0, 255, 0), 1)
    return vis


if __name__ == "__main__":
    import argparse
    from preprocess import preprocess_image

    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="results/segmented.png")
    args = ap.parse_args()

    binary = preprocess_image(args.image)
    chars, spaces = segment_characters(binary)
    print(f"Detected {len(chars)} characters, {sum(spaces)} spaces")
    cv2.imwrite(args.out, draw_boxes(binary, chars))
    print(f"Saved segmentation preview -> {args.out}")
