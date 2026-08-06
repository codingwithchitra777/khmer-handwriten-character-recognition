# Data Collection & Consent (Handwritten Khmer)

The self-collected **handwritten Khmer test set** is built from photos of writing
collected from volunteers (the author and classmates). This note documents how the
data is collected and used, for academic-integrity and privacy reasons.

## Consent statement (read this to each contributor)

> "I'm collecting samples of handwritten Khmer for my undergraduate thesis on Khmer
> handwriting recognition. You'll copy some Khmer text onto a sheet, and I'll
> photograph it. Only the **handwriting** is used — I do **not** collect your name or
> any personal information, and the images are used only for this academic project.
> You can decline or stop at any time."

Get a verbal "yes" before collecting. That's sufficient for a class thesis; if your
department requires a signed form, use this text as the basis.

## Rules

- **No personal information on the sheets** — no real names, ID numbers, phone
  numbers, addresses. Write only the Khmer text prompts given for the task.
- Contributors are anonymous. If you need to track who wrote what, use a code like
  `writer_A`, `writer_B` — never a real name.
- Don't share the raw photos publicly if a contributor asks you not to.

## How to label the data

Since the scope is **text lines**, each image is one handwritten line. Put images in
this folder (`data/real/`) and record the ground truth in `labels.csv`:

```csv
filename,label
line_01.jpg,ខ្ញុំស្រឡាញ់ភាសាខ្មែរ
line_02.jpg,សូមអរគុណ
```

- `label` = the exact Khmer text in the image, as typed **Unicode**, in reading order.
- **Normalise to canonical Unicode (NFC)** so visually-stacked glyphs (`coeng` + vowels)
  store in a consistent order — otherwise CER/WER will be wrong.
- Easiest workflow: give each writer a printed Khmer sentence to copy, and keep the
  original typed sentence as the ground-truth label.

See **[PROPOSAL.md](../../PROPOSAL.md) §6** for the full data strategy.
