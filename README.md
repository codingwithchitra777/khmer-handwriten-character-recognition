# Real-World Handwritten Character Recognition (OCR Pipeline)

Undergraduate thesis project (RUPP). We build a small **OCR system** that reads a
photograph of handwritten characters and outputs text:

```
photo → preprocess → segment → recognize (CNN) → text
```

The recognizer is trained on **EMNIST** (a large, clean, labeled dataset of
handwritten letters and digits) and the *whole pipeline* is then evaluated on a
**small set of real photos we collect ourselves**. The gap between "clean test
accuracy" and "real-photo accuracy" is the main finding of the thesis.

> **Scope (on purpose):** we handle **spaced / isolated** characters (like letters
> written in separate boxes). Cursive/connected handwriting and full-page layout
> are intentionally out of scope — they are separate research problems.

---

## Quick start

1. **Install Python 3.10+**, then install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   > Tip: For training, use a free GPU on Google Colab. For running the pipeline
   > and demo, a normal laptop CPU is fine.

2. **Train the recognizer** (downloads EMNIST automatically the first time):

   ```bash
   python src/train.py --epochs 10
   ```

   This saves a checkpoint to `models/cnn_emnist.pt` and prints test accuracy.

3. **Read a photo of handwriting:**

   ```bash
   python src/pipeline.py --image data/real/sample_01.jpg
   ```

   It prints the recognized text and saves a debug image (with boxes around each
   detected character) to `results/`.

4. **Run the demo app** (upload a photo in your browser):

   ```bash
   streamlit run app/demo.py
   ```

---

## Project layout

| Path | What it does |
|------|--------------|
| `src/data.py` | Loads EMNIST, fixes its orientation quirk, builds DataLoaders |
| `src/model.py` | The CNN (and an optional small ViT for the comparison chapter) |
| `src/train.py` | Trains the recognizer and saves a checkpoint |
| `src/evaluate.py` | Accuracy, confusion matrix, and Character Error Rate (CER) |
| `src/preprocess.py` | OpenCV cleanup: grayscale, denoise, threshold, deskew |
| `src/segment.py` | Splits an image into individual character crops |
| `src/pipeline.py` | Ties it all together: image path → recognized string |
| `app/demo.py` | Streamlit "upload a photo" demo |
| `data/real/` | Your collected real-world test photos + `labels.csv` |
| `models/` | Saved model checkpoints |
| `results/` | Figures and metrics for the write-up |

---

## Collecting the real-world test set

You only need a **few hundred** labeled characters (this is a *test* set, not a
training set):

1. Print a grid/box template and write one character per box.
2. Photograph or scan the sheets.
3. Save images under `data/real/` and create `data/real/labels.csv`:

   ```csv
   filename,label
   sample_01.jpg,HELLO
   sample_02.jpg,WORLD 2025
   ```

---

## Dataset note (EMNIST)

We use **EMNIST Balanced** (47 classes: digits + upper/lowercase letters, with
visually-identical cases merged). Heads-up: EMNIST images come **transposed** —
`src/data.py` corrects them to be upright so they match real photos. See the
comments in that file.

## Status

Scaffolding stage. See the thesis plan for the full milestone timeline.
