"""
data.py — load Khmer OCR datasets and normalize their labels.

This wraps the Hugging Face `datasets` library so the rest of the project can ask
for a dataset by a short name and always get back (image, normalized_label) pairs.
Every label is passed through `khmer_unicode.normalize()` (NFC) so training and
evaluation use one canonical Unicode form.

Heavy dependencies (`datasets`, `Pillow`) are imported lazily, so this module can
be imported and inspected even on a machine where they are not installed yet
(e.g. before you `pip install -r requirements.txt`). Actual downloading needs them.

NOTE: the exact split names and column names of third-party datasets can change.
The registry below has sensible defaults, and the loader also AUTO-DETECTS the
image and text columns. If a dataset fails, print its `.features` and adjust.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional, Tuple

try:
    from khmer_unicode import normalize as normalize_label
except Exception:  # pragma: no cover
    import unicodedata

    def normalize_label(text: str) -> str:
        return " ".join(unicodedata.normalize("NFC", text).split())


@dataclass
class DatasetSpec:
    hf_id: str
    kind: str  # "handwritten" | "synthetic" | "printed" | "ocr"
    note: str = ""
    # optional explicit column names (leave None to auto-detect)
    image_col: Optional[str] = None
    text_col: Optional[str] = None
    text_col_candidates: tuple = field(
        default=("text", "label", "sentence", "transcription", "ground_truth", "caption")
    )


# Short-name registry. `kind` matters: only "handwritten" data may back a
# handwritten-accuracy claim; the rest are for pretraining.
DATASETS = {
    "soyvitou-handwritten": DatasetSpec(
        hf_id="SoyVitou/khmer-handwritten-dataset-4.2k",
        kind="handwritten",
        note="~4.2k real handwritten Khmer images — use for fine-tune + test.",
    ),
    "mrrtmob-lines": DatasetSpec(
        hf_id="mrrtmob/khmer_english_ocr_image_line",
        kind="synthetic",
        note="Large synthetic Khmer/English text lines — use for pretraining.",
    ),
    "metythorn-103k": DatasetSpec(
        hf_id="metythorn/ocr-khmer-dataset-103k-v1",
        kind="ocr",
        note="~103k Khmer OCR images — pretraining.",
    ),
}


def _require_datasets():
    try:
        import datasets  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "The 'datasets' package is required to download data. "
            "Install it with:  pip install -r requirements.txt"
        ) from e
    return __import__("datasets")


def _detect_columns(ds, spec: DatasetSpec) -> Tuple[str, str]:
    """Find the image column and the text/label column of a HF dataset."""
    from datasets import Image as HFImage

    features = ds.features
    image_col = spec.image_col
    text_col = spec.text_col

    if image_col is None:
        for name, feat in features.items():
            if isinstance(feat, HFImage):
                image_col = name
                break
        # fall back to a column literally named like an image
        if image_col is None:
            for name in features:
                if name.lower() in ("image", "img", "pixel_values"):
                    image_col = name
                    break

    if text_col is None:
        lowered = {name.lower(): name for name in features}
        for cand in spec.text_col_candidates:
            if cand in lowered:
                text_col = lowered[cand]
                break

    if image_col is None or text_col is None:
        raise ValueError(
            f"Could not detect columns for {spec.hf_id}. "
            f"Available features: {list(features)}. "
            f"Set image_col/text_col explicitly in the DatasetSpec."
        )
    return image_col, text_col


def load(name: str, split: Optional[str] = None, cache_dir: str = "data/hf"):
    """
    Load a registered dataset by short name. Returns the raw Hugging Face dataset
    (so you can inspect `.features`, `.num_rows`, etc.). Labels are normalized on
    access via `iter_pairs`.

    Example:
        ds = load("soyvitou-handwritten", split="train")
        for img, label in iter_pairs(ds):
            ...
    """
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Known: {list(DATASETS)}")
    datasets = _require_datasets()
    spec = DATASETS[name]
    ds = datasets.load_dataset(spec.hf_id, split=split, cache_dir=cache_dir)
    return ds


def load_local(directory: str):
    """
    Load a locally-generated dataset (e.g. from synth.py) that is a folder with a
    `labels.jsonl` file of {"file": ..., "text": ...} records. Returns a Hugging
    Face Dataset with columns `image` and `text`, so it works everywhere `load()`'s
    result does.
    """
    import json
    import os

    datasets = _require_datasets()
    labels_path = os.path.join(directory, "labels.jsonl")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"No labels.jsonl in {directory} (run synth.py first)")
    files, texts = [], []
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            files.append(os.path.join(directory, rec["file"]))
            texts.append(rec["text"])
    ds = datasets.Dataset.from_dict({"image": files, "text": texts})
    return ds.cast_column("image", datasets.Image())


def iter_pairs(ds, spec: Optional[DatasetSpec] = None) -> Iterator[Tuple[object, str]]:
    """
    Yield (PIL image, normalized_label) pairs from a loaded dataset.
    If `spec` is None, columns are auto-detected.
    """
    if spec is None:
        spec = DatasetSpec(hf_id="?", kind="?")
    image_col, text_col = _detect_columns(ds, spec)
    for row in ds:
        yield row[image_col], normalize_label(str(row[text_col]))


if __name__ == "__main__":
    # This block only lists the registry; downloading requires `datasets`.
    print("Registered Khmer datasets:")
    for short, spec in DATASETS.items():
        print(f"  {short:22s} [{spec.kind:11s}] {spec.hf_id}")
        print(f"  {'':22s} {spec.note}")
