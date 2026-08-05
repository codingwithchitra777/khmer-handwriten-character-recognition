# Data Collection (Real-World Test Set)

The model **trains** on EMNIST, but the thesis result depends on testing it on
**real photos you collect**. This is a *test set*, so you only need a few
hundred labeled characters — not thousands.

## Why collect your own?

- It proves the pipeline works on genuine, messy input (the "OCR system" claim).
- The **clean-vs-real accuracy gap** you measure is your headline finding.
- It's original data — examiners like that.

## Step 1: Design a template

Write characters **spaced apart** (the pipeline handles separated characters,
not cursive). A simple approach:

- A grid of empty boxes, one character per box, dark pen on white paper.
- Or short words with clear gaps between letters.

Spacing matters more than neatness — touching characters break segmentation.

## Step 2: Collect samples

- Ask **several people** to write (varied handwriting = a more honest test).
- Cover all the classes you care about: digits `0–9` and letters `A–Z`.
- Aim for **200–500** characters total to start.

## Step 3: Photograph / scan

- Good, even lighting; avoid shadows and glare.
- Keep the paper flat and roughly straight (the deskew step handles small tilt).
- Phone camera is fine — save as JPG/PNG.

## Step 4: Organize the files

Put images in `data/real/` and create `data/real/labels.csv`:

```csv
filename,label
sample_01.jpg,HELLO
sample_02.jpg,WORLD 2025
sample_03.jpg,ABC123
```

- `label` is the **ground-truth text** for the whole image, in reading order.
- Include spaces exactly where they appear — the pipeline predicts spaces too.

## Step 5: Score the pipeline

For each image, run the pipeline and compare to the label using **Character
Error Rate** (see [Evaluation](Evaluation.md)). A small loop over `labels.csv`
gives you the average CER — your main experimental result.

## Ethics / consent

If other people contribute handwriting, tell them it's for an academic thesis
and that only the handwriting (not their identity) is used. Don't collect names
or personal information on the sheets.
