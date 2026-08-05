# Evaluation

How we measure success — and how to turn numbers into thesis findings.

## Two levels of evaluation

### 1. The recognizer, on clean EMNIST

```bash
python src/evaluate.py --ckpt models/cnn_emnist.pt
```

Produces:

- **Test accuracy** — the single headline number for the model alone.
- **Per-class report** (precision/recall/F1) — which characters are hardest.
- **Confusion matrix** saved to `results/confusion_matrix.png` — a grid showing
  what gets mistaken for what.

**Reading the confusion matrix:** bright cells off the diagonal are systematic
mistakes. Expect classic look-alikes: `0`↔`O`, `1`↔`I`↔`l`, `5`↔`S`, `g`↔`q`.
Discussing these shows real understanding.

### 2. The whole pipeline, on your real photos

This is where "classifier" becomes "OCR system". We score predicted text against
the ground truth with **Character Error Rate (CER)**.

## Character Error Rate (CER)

```
CER = (insertions + deletions + substitutions) / (number of characters in truth)
```

It's the **edit distance** normalized by the reference length. `0.0` is perfect;
`0.2` means about one error per five characters. Implemented in
`src/evaluate.py`:

```python
from evaluate import character_error_rate
character_error_rate("HELL0", "HELLO")   # -> 0.2
```

CER is the standard OCR metric because predictions and truth can have **different
lengths** (a plain accuracy can't handle that).

### Scoring your whole test set

Loop over `data/real/labels.csv`, run `image_to_text()` on each image, and
average the CER:

```python
import csv
from pipeline import image_to_text
from evaluate import character_error_rate

total = 0.0
rows = list(csv.DictReader(open("data/real/labels.csv")))
for r in rows:
    pred = image_to_text(f"data/real/{r['filename']}", save_debug=False)
    total += character_error_rate(pred, r["label"])
print("Mean CER:", total / len(rows))
```

## The headline result: clean vs real

Put the two worlds side by side — this table *is* your contribution:

| Setting | Metric | Typical |
|---------|--------|---------|
| EMNIST test | accuracy | ~0.88–0.90 |
| Real photos (end-to-end) | 1 − CER | usually **lower** |

The **drop** is expected and important. Explain *why* it happens by splitting the
errors:

- **Segmentation errors** — characters merged, split, or missed (check the
  `*_debug.png` boxes).
- **Recognition errors** — the crop was fine but the CNN guessed wrong.
- **Domain shift** — real ink/lighting differs from EMNIST.

## Turning results into figures

For the write-up, save: the confusion matrix, a few `*_debug.png` segmentation
examples (good and bad), and the clean-vs-real table. Store them in `results/`.
