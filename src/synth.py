"""
synth.py — generate synthetic Khmer text-line images for pretraining.

The handwritten data is tiny (~4.2k lines), which is why the CRNN baseline stalls
at ~0.68 CER. The low-resource fix is to **pretrain on lots of synthetic Khmer
text**, then fine-tune on the real handwriting. This file makes the synthetic data:

  1. generate random but structurally-valid Khmer text (base consonant, optional
     `coeng` + subscript consonant, optional vowel/sign — so stacking is covered),
  2. render each line to an image with a real Khmer font + light augmentation,
  3. write images + a labels.jsonl file under data/synthetic/.

IMPORTANT — correct Khmer rendering needs a complex-text shaping engine. Pillow must
be built with **raqm** (libraqm/HarfBuzz), or `coeng` will not stack and the images
will be wrong. On Google Colab:

    !apt-get -qq install -y libraqm0 fonts-khmeros
    # Pillow on Colab already has raqm; verify with:  PIL.features.check('raqm')

The text-generation logic uses only the standard library, so it is unit-tested here
without any fonts.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

try:
    from khmer_unicode import normalize as normalize_label
except Exception:  # pragma: no cover
    import unicodedata

    def normalize_label(text: str) -> str:
        return " ".join(unicodedata.normalize("NFC", text).split())

# --- Khmer building blocks --------------------------------------------------
COENG = "\u17D2"
CONSONANTS = [chr(c) for c in range(0x1780, 0x17A3)]      # ក .. អ
DEP_VOWELS = [chr(c) for c in range(0x17B6, 0x17C6)]      # dependent vowel signs
SIGNS = [chr(c) for c in (0x17C6, 0x17CB, 0x17CD, 0x17D0)]  # a few common signs
DIGITS = [chr(c) for c in range(0x17E0, 0x17EA)]          # ០ .. ៩


def random_cluster(rng: random.Random) -> str:
    """One orthographic syllable: base (+ optional coeng+consonant) (+ optional vowel/sign)."""
    out = rng.choice(CONSONANTS)
    if rng.random() < 0.30:                    # subscript consonant (the stacking case)
        out += COENG + rng.choice(CONSONANTS)
    if rng.random() < 0.75:                    # dependent vowel
        out += rng.choice(DEP_VOWELS)
    if rng.random() < 0.12:                    # diacritic sign
        out += rng.choice(SIGNS)
    return out


def random_word(rng: random.Random, min_cl: int = 1, max_cl: int = 5) -> str:
    n = rng.randint(min_cl, max_cl)
    return "".join(random_cluster(rng) for _ in range(n))


def random_line(rng: random.Random, min_words: int = 1, max_words: int = 6) -> str:
    """A line of space-separated Khmer words (occasionally with a number)."""
    n = rng.randint(min_words, max_words)
    words = [random_word(rng) for _ in range(n)]
    if rng.random() < 0.15:
        words.insert(rng.randint(0, len(words)),
                     "".join(rng.choice(DIGITS) for _ in range(rng.randint(1, 4))))
    return normalize_label(" ".join(words))


# --- rendering (Colab; needs Pillow+raqm and a Khmer font) ------------------

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/khmeros/KhmerOS.ttf",
    "/usr/share/fonts/truetype/khmeros/KhmerOSsys.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansKhmer-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansKhmer-Regular.ttf",
    "C:/Windows/Fonts/KhmerUI.ttf",
]


def find_khmer_font(explicit: str | None = None) -> str:
    if explicit:
        if not os.path.exists(explicit):
            raise FileNotFoundError(explicit)
        return explicit
    import glob
    for pat in _FONT_CANDIDATES:
        for hit in glob.glob(pat):
            return hit
    # last resort: search common font dirs
    for root in ("/usr/share/fonts", "C:/Windows/Fonts"):
        for hit in glob.glob(os.path.join(root, "**", "*hmer*"), recursive=True):
            return hit
    raise FileNotFoundError(
        "No Khmer font found. On Colab: apt-get install -y fonts-khmeros, "
        "or pass --font <path to a Khmer .ttf>."
    )


def _raqm_layout():
    from PIL import ImageFont
    # constant name differs across Pillow versions
    return getattr(getattr(ImageFont, "Layout", ImageFont), "RAQM",
                   getattr(ImageFont, "LAYOUT_RAQM", 1))


def render_line(text: str, font_path: str, height: int = 64, rng: random.Random | None = None):
    """Render `text` to a grayscale PIL image with light augmentation. Needs raqm."""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter, features
    if not features.check("raqm"):
        raise RuntimeError(
            "Pillow is not built with raqm — Khmer will not shape correctly. "
            "Install libraqm (see module docstring)."
        )
    rng = rng or random.Random()
    size = rng.randint(int(height * 0.55), int(height * 0.72))
    font = ImageFont.truetype(font_path, size, layout_engine=_raqm_layout())

    # measure with padding
    tmp = ImageDraw.Draw(Image.new("L", (10, 10), 255))
    l, t, r, b = tmp.textbbox((0, 0), text, font=font)
    pad = int(height * 0.25)
    w, h = (r - l) + 2 * pad, (b - t) + 2 * pad
    img = Image.new("L", (max(w, 1), max(h, 1)), 255)
    draw = ImageDraw.Draw(img)
    ink = rng.randint(0, 60)
    draw.text((pad - l, pad - t), text, font=font, fill=ink)

    # light augmentation (keep it realistic)
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-2.5, 2.5), expand=True, fillcolor=255)
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    img = img.resize((max(1, round(img.width * height / img.height)), height))
    return img


def generate(n: int, out_dir: str, font: str | None, seed: int = 0,
             height: int = 64) -> None:
    rng = random.Random(seed)
    font_path = find_khmer_font(font)
    os.makedirs(out_dir, exist_ok=True)
    labels_path = os.path.join(out_dir, "labels.jsonl")
    print(f"Font: {font_path}")
    with open(labels_path, "w", encoding="utf-8") as lf:
        for i in range(n):
            text = random_line(rng)
            img = render_line(text, font_path, height, rng)
            fname = f"synth_{i:06d}.png"
            img.save(os.path.join(out_dir, fname))
            lf.write(json.dumps({"file": fname, "text": text}, ensure_ascii=False) + "\n")
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{n}")
    print(f"Done. Wrote {n} images + {labels_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic Khmer text-line images")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--font", default=None, help="path to a Khmer .ttf (auto-detected if omitted)")
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--self-test", action="store_true", help="test text generation only (no rendering)")
    args = p.parse_args()

    if args.self_test:
        rng = random.Random(0)
        for _ in range(5):
            print(" ", random_line(rng))
        # every generated line must be NFC and contain valid Khmer
        from khmer_unicode import is_normalized, describe
        line = random_line(rng)
        assert is_normalized(line)
        d = describe(line)
        assert d.get("consonant", 0) > 0
        print("OK: synth text-generation self-test passed")
        return

    generate(args.n, args.out, args.font, args.seed, args.height)


if __name__ == "__main__":
    main()
