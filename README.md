# Handwritten Khmer Text-Line Recognition

Undergraduate thesis project (RUPP). We build an OCR system that reads a line of
**handwritten Khmer** and outputs the correct Unicode text:

```
line image → preprocess → recognize (stacking-aware CNN + attention) → Unicode text
```

Khmer is an **abugida**: a base consonant combines with **subscript consonants
(`coeng`)** stacked *below* it and vowel signs attached *above, below, left, and
right*. This 2-D stacking breaks the left-to-right assumption behind most OCR
models — and is exactly what this project's custom model targets.

> **Status:** proposal stage. The full research plan — including a comparison of
> three existing models (CRNN/CTC, Seq2Seq+Attention, TrOCR) and our proposed
> **Stacking-Aware CNN–Attention** model — is in **[PROPOSAL.md](PROPOSAL.md)**
> (a Word version is in [PROPOSAL.docx](PROPOSAL.docx)).

---

## The plan in one picture

| Stage | What happens |
|-------|--------------|
| **Data** | Public Khmer OCR datasets (Hugging Face / Kaggle) + synthetic Khmer text for pretraining + a small self-collected handwritten set for testing |
| **Baselines** | Reproduce/compare 3 existing approaches: CRNN (CTC), Seq2Seq + Attention, TrOCR |
| **Our model** | A **Stacking-Aware CNN–Attention** network with zone attention (above / base / below) for `coeng` + vowels |
| **Evaluation** | Character Error Rate (CER) + Word Error Rate (WER); ablation of the stacking module; data-efficiency curve |

See [PROPOSAL.md](PROPOSAL.md) for the full rationale, literature review, and timeline.

---

## Why Khmer is hard (the research motivation)

1. **Vertical stacking (`coeng`)** — a subscript consonant sits *beneath* its base.
2. **Multi-position vowels** — vowel signs attach above/below/left/right, sometimes
   several at once, so one image "column" can encode several code points.
3. **No spaces between words** — Khmer spaces separate phrases, not words, so
   line-level recognition is more natural than word-level.
4. **Low-resource** — little labeled handwritten Khmer exists; we lean on synthetic
   pretraining + transfer learning.

---

## Repository layout

| Path | Purpose |
|------|---------|
| `PROPOSAL.md` / `PROPOSAL.docx` | The thesis proposal (Markdown + Word) |
| `references.bib` | Bibliography (Khmer OCR + general OCR/DL) |
| `EXPERIMENTS.md` | Lab notebook — log every training run here |
| `data/` | Datasets (downloaded + synthetic + self-collected); see `data/real/CONSENT.md` |
| `src/` | Model / data / training code (to be implemented) |
| `notebooks/` | Training + experiment notebooks (Colab) |
| `models/`, `results/` | Checkpoints and figures (git-ignored) |
| `requirements.txt` | Python dependencies |

---

## Datasets (starting points)

| Dataset | Type | Role |
|---------|------|------|
| SoyVitou/khmer-handwritten-dataset-4.2k (HF) | handwritten | fine-tune + test |
| mrrtmob/khmer_english_ocr_image_line (HF) | synthetic lines | pretraining |
| metythorn/ocr-khmer-dataset-103k (HF) | OCR images | pretraining |
| emhengly/khmer-text-recognition (Kaggle) | word images | pretraining |
| SleukRith Set (Valy et al., 2017) | palm-leaf chars/words/lines | real reference data |

> **Method note:** most large sets are printed/synthetic. The *handwritten* accuracy
> claim must be measured on **handwritten data only** (SoyVitou + self-collected).
> Normalise all ground truth to a canonical Khmer Unicode order (NFC) before training.

---

## Getting started (once code exists)

```bash
pip install -r requirements.txt
```

Training will run on a free Colab GPU (see `notebooks/`). This section will be
expanded as the implementation lands.
