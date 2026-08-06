# CLAUDE.md

Guidance for Claude (and any AI assistant) working in this repository. Read this
first, then follow it.

## What this project is

An undergraduate thesis (RUPP) building a **handwritten Khmer text-line OCR system**:

```
line image → preprocess → recognize (stacking-aware CNN + attention) → Unicode text
```

The full plan is in `PROPOSAL.md`: compare three existing models (CRNN/CTC,
Seq2Seq+Attention, TrOCR) and propose a custom **Stacking-Aware CNN–Attention**
model whose attention head explicitly reads Khmer's three composition zones
(above / base / below).

The author is a **beginner**. Prefer clear, well-commented, standard code and
explain the "why", not just the "what".

## Scope

**In scope:** *handwritten* Khmer, **text-line** input (one line per image),
Unicode sequence output, offline recognition.

**Out of scope (defend the boundary, don't "fix" it):** printed Khmer OCR,
full-page layout analysis, line segmentation from full pages, scene-text, and
online/stroke recognition.

> Note: this repo previously contained a Latin/EMNIST prototype. That work has been
> removed to focus fully on Khmer; it remains recoverable from git history if needed.

## Khmer script — the facts that drive the design

- **Abugida:** 33 consonants, ~24 dependent vowels, independent vowels, diacritics.
- **`coeng` (subscript consonants)** stack **vertically below** the base consonant.
- **Vowel signs** attach above, below, left, and right — sometimes several at once.
- **No inter-word spaces** — spaces separate phrases, so recognise whole **lines**.
- **Unicode ordering matters:** visually-stacked glyphs must serialise to a canonical
  code-point order (base → coeng → vowel). Always **NFC-normalise** ground truth.

## Data strategy (see PROPOSAL.md §6)

- **Pretrain** on large synthetic/printed Khmer sets (Hugging Face / Kaggle).
- **Fine-tune + evaluate** on *handwritten* data only (SoyVitou 4.2k + self-collected).
- Never report a printed/synthetic number as a handwriting result.
- Respect dataset licenses; cite, don't republish.

## Conventions

- Metrics: **CER** and **WER** on Unicode code points (edit distance ÷ reference length).
- Keep training (can use synthetic) and the handwritten test set clearly separated.
- Heavy training runs on **Google Colab (free GPU)**; local CPU is for inference/tests.
- Don't commit datasets or checkpoints (see `.gitignore`).
- Log every run in `EXPERIMENTS.md`.

## Environment

- Windows dev machine; **PowerShell** is the primary shell (Bash also available).
- Local machine may not have torch/opencv installed — training happens on Colab.
  Don't auto-install large packages without asking.
- Repo remote: `github.com/codingwithchitra777/khmer-handwriten-character-recognition`.

## When changing code

- Match the existing style; keep comments beginner-friendly.
- Sanity-check Python with `python -m py_compile <file>` where possible.
- Commit only when asked; never push without explicit confirmation.
