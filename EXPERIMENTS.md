# Experiment Log

Your lab notebook for the **Khmer** OCR thesis. Write down every training run — the
change you made, the numbers you got, and what you learned. When you write the
Results chapter, this table *is* your data. Log it right after each run.

> Metrics: **CER** (Character Error Rate) and **WER** (Word Error Rate) on Unicode
> code points. Lower is better. Always note whether the test set is **handwritten**
> or synthetic/printed — never mix them up in a claim.

## Results table

| Date | Model | Data (train / test) | Pretrained? | CER ↓ | WER ↓ | Notes |
|------|-------|---------------------|-------------|-------|-------|-------|
| 2026-08-06 | CRNN (CTC) | SoyVitou 4.2k (train / val) | No | **0.683** | — | Baseline A, from scratch, 20 epochs, Colab GPU |

## Baseline comparison (the required 3 models)

| Model | Test set (handwritten) | CER ↓ | WER ↓ | Params | Notes |
|-------|------------------------|-------|-------|--------|-------|
| CRNN (CTC) | SoyVitou val | **0.683** | — | ~8M | from scratch, no pretraining; 173-char vocab |
| Seq2Seq + Attention | — | — | — | — | |
| TrOCR (fine-tuned) | — | — | — | — | |
| **Ours (Stacking-Aware)** | — | — | — | — | |

## Ablation — does the zone attention help? (RQ2)

| Variant | CER ↓ (coeng/vowel-heavy lines) | Notes |
|---------|---------------------------------|-------|
| Ours, full (zone attention on) | — | |
| Ours, zone attention removed | — | |

## Detailed notes per run

### Run 1 — CRNN (CTC) baseline (2026-08-06)
- **Command / config:** `python src/train_crnn.py --dataset soyvitou-handwritten --epochs 20 --batch-size 32` (Colab GPU); CRNN, 173-char vocab, img height 32, from scratch (no pretraining).
- **Data:** train/val = SoyVitou 4.2k handwritten Khmer (90/10 split). **Handwritten: Yes.**
- **Result:** best val **CER = 0.683**, WER = not computed.
- **What I observed:** a from-scratch CRNN on ~3.8k handwritten lines with 173 classes
  and no pretraining lands at ~0.68 CER (about 1/3 of characters correct). Plausible
  for the setting; CTC's flat left→right reading is a poor fit for Khmer `coeng`/vowel
  stacking, and there is no synthetic pretraining yet.
- **Next thing to try:** (a) **synthetic/printed pretraining** then fine-tune (biggest
  expected win), (b) compute WER + a per-cluster error breakdown, (c) Baseline B
  (Seq2Seq+Attention), then the custom Stacking-Aware model. This 0.683 is the number to beat.

<!-- Copy the block above for each new run. -->
