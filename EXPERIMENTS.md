# Experiment Log

Your lab notebook. **Write down every training run** — the change you made, the
number you got, and what you learned. When you write the Results chapter, this
table *is* your data. Don't trust your memory; log it here right after each run.

> Tip: copy a row from the template below for each run. Keep the checkpoint file
> if the result is good (rename it, e.g. `cnn_e15_aug.pt`).

## Results table

| Date | Model | Epochs | Batch | LR | Augment? | Val acc | Test acc | Notes |
|------|-------|--------|-------|----|----------|---------|----------|-------|
| YYYY-MM-DD | cnn | 10 | 128 | 1e-3 | yes | — | — | baseline |

## Clean-vs-real (the headline result)

Fill this in once you have a trained model AND a collected test set. This gap is
your main finding — see the [Evaluation](wiki/Evaluation.md) wiki page.

| Setting | Metric | Value |
|---------|--------|-------|
| EMNIST test | accuracy | — |
| Real photos (end-to-end) | mean CER | — |
| Real photos (end-to-end) | 1 − CER | — |

## Detailed notes per run

### Run 1 — baseline CNN (YYYY-MM-DD)
- **Command:** `python src/train.py --model cnn --epochs 10`
- **Result:** val = —, test = —
- **What I changed:**
- **What I observed** (from the confusion matrix, which classes were confused):
- **Next thing to try:**

<!-- Copy the block above for each new run. -->
