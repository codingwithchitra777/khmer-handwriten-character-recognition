# Architecture

How a photograph becomes text. Each stage is a separate file in `src/` so you
can understand, test, and write about them one at a time.

## The pipeline

```
                 ┌───────────────┐
  photo.jpg ───► │ preprocess.py │  grayscale → denoise → threshold → deskew
                 └───────┬───────┘
                         │  binary image (white ink on black)
                         ▼
                 ┌───────────────┐
                 │  segment.py   │  find character blobs → sort → normalize 28×28
                 └───────┬───────┘
                         │  list of 28×28 character crops (+ where spaces go)
                         ▼
                 ┌───────────────┐
                 │   model.py    │  CNN predicts a class for each crop
                 └───────┬───────┘
                         │  list of characters
                         ▼
                 ┌───────────────┐
                 │  pipeline.py  │  join characters + spaces → final text
                 └───────────────┘
```

## Files and responsibilities

| File | Stage | Key idea |
|------|-------|----------|
| `data.py` | (training) | Loads EMNIST, fixes orientation, makes DataLoaders |
| `model.py` | recognize | `SimpleCNN` (main), `TinyViT` (optional comparison) |
| `train.py` | (training) | Optimizes the model, saves best checkpoint |
| `evaluate.py` | measure | Accuracy, confusion matrix, Character Error Rate |
| `preprocess.py` | clean | OpenCV: turn a messy photo into a clean binary image |
| `segment.py` | split | Cut the image into individual character crops |
| `pipeline.py` | glue | Run all stages; produce the final string |
| `app/demo.py` | UI | Streamlit upload-a-photo front end |

## Two "domains" and why they differ

- **Training domain:** EMNIST — clean, centered, 28×28, white-on-black.
- **Real domain:** your photos — uneven lighting, ink thickness, slant, noise.

`preprocess.py` + `segment.py` exist to **push real photos toward the EMNIST
domain** (white-on-black, centered, 28×28) so the model sees something familiar.
How well this works — and where it breaks — is the heart of the thesis. See
[Evaluation](Evaluation.md).

## Design choices worth defending

- **Classic segmentation (connected components)** instead of a deep detector:
  simpler, explainable, enough for *spaced* characters.
- **EMNIST-matched normalization** (20×20 fit, center-of-mass shift): mirrors the
  original MNIST preprocessing so training and inference agree.
- **Modular files:** each stage is independently testable — good engineering and
  easy to describe chapter-by-chapter.
