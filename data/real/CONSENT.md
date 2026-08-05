# Data Collection & Consent

The real-world **test set** is built from photos of handwriting collected from
volunteers (the author and classmates). This note documents how the data is
collected and used, for academic-integrity and privacy reasons.

## Consent statement (read this to each contributor)

> "I'm collecting samples of handwriting for my undergraduate thesis on
> handwritten character recognition. You'll write some letters and numbers on a
> sheet, and I'll photograph the sheet. Only the **handwriting** is used — I do
> **not** collect your name or any personal information, and the images are used
> only for this academic project. You can decline or stop at any time."

Get a verbal "yes" before collecting. That's sufficient for a class thesis; if
your department requires a signed form, use this text as the basis.

## Rules

- **No personal information on the sheets** — no real names, ID numbers, phone
  numbers, addresses. Use only letters/digits relevant to the task.
- Contributors are anonymous. If you need to track who wrote what, use a code
  like `writer_A`, `writer_B` — never a real name.
- Don't share the raw photos publicly if a contributor asks you not to.

## How to label the data

Put images in this folder (`data/real/`) and record the ground truth in
[`labels.csv`](labels.csv):

```csv
filename,label
sample_01.jpg,HELLO
sample_02.jpg,WORLD 2025
```

- `label` = the exact text in the image, in reading order, including spaces.
- Only use characters the model knows (digits `0-9`, `A-Z`, and the lowercase
  letters in the EMNIST Balanced set).

See the [Data Collection wiki page](../../wiki/Data-Collection.md) for the full
step-by-step guide.
