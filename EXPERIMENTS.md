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
| YYYY-MM-DD | — | — | — | — | — | baseline |

## Baseline comparison (the required 3 models)

| Model | Test set (handwritten) | CER ↓ | WER ↓ | Params | Notes |
|-------|------------------------|-------|-------|--------|-------|
| CRNN (CTC) | — | — | — | — | |
| Seq2Seq + Attention | — | — | — | — | |
| TrOCR (fine-tuned) | — | — | — | — | |
| **Ours (Stacking-Aware)** | — | — | — | — | |

## Ablation — does the zone attention help? (RQ2)

| Variant | CER ↓ (coeng/vowel-heavy lines) | Notes |
|---------|---------------------------------|-------|
| Ours, full (zone attention on) | — | |
| Ours, zone attention removed | — | |

## Detailed notes per run

### Run 1 — (YYYY-MM-DD)
- **Command / config:**
- **Data:** train = …, test = … (handwritten? Y/N)
- **Result:** CER = —, WER = —
- **What I changed:**
- **What I observed:**
- **Next thing to try:**

<!-- Copy the block above for each new run. -->
