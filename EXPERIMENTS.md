# Experiment Log

Your lab notebook. **Write down every training run** — the change you made, the
number you got, and what you learned. When you write the Results chapter, this
table *is* your data. Don't trust your memory; log it here right after each run.

> Tip: copy a row from the template below for each run. Keep the checkpoint file
> if the result is good (rename it, e.g. `cnn_e15_aug.pt`).

## Results table

| Date | Model | Epochs | Batch | LR | Augment? | Val acc | Test acc | Notes |
|------|-------|--------|-------|----|----------|---------|----------|-------|
| 2026-08-05 | cnn | 10 | 128 | 1e-3 | yes | 0.9007 | **0.8910** | baseline (Colab T4) |

## Clean-vs-real (the headline result)

Fill this in once you have a trained model AND a collected test set. This gap is
your main finding — see the [Evaluation](wiki/Evaluation.md) wiki page.

| Setting | Metric | Value |
|---------|--------|-------|
| EMNIST test | accuracy | **0.8910** |
| Real photos (end-to-end) | mean CER | — (need real test set) |
| Real photos (end-to-end) | 1 − CER | — (need real test set) |

## Detailed notes per run

### Run 1 — baseline CNN (2026-08-05)
- **Command:** `python src/train.py --model cnn --epochs 10` (on Google Colab, Tesla T4 GPU)
- **Result:** val = **0.9007**, test = **0.8910**  (in the target 88–90% range ✓)
- **Setup:** SimpleCNN, batch 128, AdamW lr=1e-3, cosine schedule, EMNIST Balanced
  (47 classes), train-time augmentation on. ~45s/epoch, 10 epochs.
- **What I observed** (from the per-class report / confusion matrix): accuracy is
  high for most classes but drops on classic look-alikes —
  `q` (F1 0.615, confused with `g`/`9`), `O` (0.673, vs `0`), `f` (0.691, vs `t`),
  `g` (0.727, vs `q`). These merged/ambiguous shapes are the expected weak points
  and make a good Discussion paragraph.
- **Next thing to try:** collect the real-world test set and measure end-to-end CER
  (the clean-vs-real gap). Optional: more epochs / stronger augmentation to lift the
  weak classes; train a ViT for the comparison chapter.

<!-- Copy the block above for each new run. -->
