# CLAUDE.md

Guidance for Claude (and any AI assistant) working in this repository. Read this
first, then follow it.

## What this project is

An undergraduate thesis (RUPP) building a **real-world handwritten OCR pipeline**:

```
photo → preprocess → segment → recognize (CNN) → text
```

The recognizer trains on **EMNIST Balanced** (47 classes, clean/labeled). The
*whole pipeline* is then tested on a **small self-collected set of real photos**.
The **clean-vs-real accuracy gap** (measured with Character Error Rate) is the
thesis's central finding — not a bug to hide.

The author is a **beginner** working over ~2–4 months. Prefer clear, well-commented,
standard-library-style code over clever abstractions. Explain the "why", not just
the "what".

## Scope — do not cross these lines

**In scope:** spaced / isolated printed characters (letters in separate boxes),
EMNIST-trained CNN, an optional small ViT comparison, a Streamlit demo.

**Out of scope (intentionally — defend the boundary, don't "fix" it):**
- Cursive / connected handwriting (segmentation is its own research problem).
- Full-page document layout analysis.
- **Khmer script** — this is a *planned future extension* (hence the repo name),
  NOT current work. Do not suggest renaming the repo. Current scope is Latin/EMNIST.

If a request would blow past this scope, say so and propose the bounded version.

## Repository map

| Path | Purpose |
|------|---------|
| `src/data.py` | EMNIST loading, the **orientation-quirk fix**, transforms, DataLoaders |
| `src/model.py` | `SimpleCNN` (main) + optional `TinyViT`; `build_model(name)` factory |
| `src/train.py` | Training loop; saves best-by-val checkpoint to `models/<model>_emnist.pt` |
| `src/evaluate.py` | Accuracy, confusion matrix, Character Error Rate (CER) |
| `src/preprocess.py` | OpenCV: grayscale → denoise → adaptive threshold → deskew |
| `src/segment.py` | Connected-components char segmentation + space detection + 28×28 normalize |
| `src/pipeline.py` | End-to-end: image path → recognized string (+ debug image) |
| `app/demo.py` | Streamlit upload-a-photo demo |
| `notebooks/train_colab.ipynb` | One-click GPU training on Google Colab |
| `wiki/` | Project documentation (also the thesis-writing guide) |
| `data/real/` | Collected real-world test photos + `labels.csv` |
| `models/` | Saved checkpoints (git-ignored) |
| `results/` | Figures/metrics for the write-up (git-ignored) |

## How to run things

Run from the **repository root** (scripts add `src/` to the path automatically):

```bash
pip install -r requirements.txt              # setup
python src/train.py --model cnn --epochs 10  # train -> models/cnn_emnist.pt
python src/evaluate.py --ckpt models/cnn_emnist.pt   # accuracy + confusion matrix
python src/pipeline.py --image data/real/sample_01.jpg  # read one photo
streamlit run app/demo.py                    # demo (from repo root)
```

Heavy training belongs on **Google Colab (free GPU)** via
`notebooks/train_colab.ipynb`. A laptop CPU is fine for inference and the demo.

## Conventions & gotchas (important)

- **EMNIST is stored transposed.** `src/data.py` transposes it upright so training
  matches real photos. Never remove this. Symptom if broken: val accuracy stuck
  near random (~2% = 1/47).
- **Pipeline crops are already upright** — `pipeline.py` builds its transform with
  `fix_orientation=False`. Don't double-apply the transpose.
- **Binarization = white ink on black background** (`THRESH_BINARY_INV`). Segmentation
  and the model assume this. Keep it consistent end-to-end.
- **The class set is fixed at 47** (`EMNIST_BALANCED_CLASSES`). It does NOT include
  most punctuation or all lowercase letters — don't promise characters it can't know.
- **Checkpoint format** is a dict: `{model_name, state_dict, classes, num_classes,
  val_acc}`. Keep this shape; `evaluate.py`/`pipeline.py` rely on it.
- Character Error Rate = edit distance ÷ length of ground truth. It's the OCR metric
  because prediction and truth can differ in length.

## Environment notes

- Windows dev machine; **PowerShell** is the primary shell. Git line-ending warnings
  (LF→CRLF) are harmless.
- Local machine does **not** have torch/opencv installed — that's expected; training
  happens on Colab. Don't auto-install large packages without asking.
- Repo remote: `github.com/codingwithchitra777/khmer-handwriten-character-recognition`.

## When changing code

- Keep comments beginner-friendly and match the existing style.
- After edits, sanity-check with `python -m py_compile <file>` (no deps needed).
- Don't commit datasets or `.pt` checkpoints (already in `.gitignore`).
- Commit only when asked; never push without explicit confirmation.
