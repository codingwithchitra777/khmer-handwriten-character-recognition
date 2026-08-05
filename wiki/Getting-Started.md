# Getting Started

A step-by-step guide from zero to a working demo. No prior deep-learning
experience assumed.

## 1. Install Python

Install **Python 3.10 or newer** from [python.org](https://www.python.org/).
Check it works:

```bash
python --version
```

## 2. (Recommended) Create a virtual environment

Keeps this project's packages separate from the rest of your system.

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
```

## 3. Install the dependencies

```bash
pip install -r requirements.txt
```

> **Training is slow on a laptop CPU.** For the training step, consider
> [Google Colab](https://colab.research.google.com/) (free GPU): upload the
> `src/` folder, `pip install -r requirements.txt`, and run the same commands.

## 4. Train the recognizer

The first run downloads EMNIST automatically (~500 MB) into `data/`.

```bash
python src/train.py --epochs 10 --model cnn
```

You should see the loss go down and accuracy go up each epoch. At the end it
prints the **test accuracy** and saves `models/cnn_emnist.pt`. Expect roughly
**88–90%** on EMNIST Balanced.

## 5. Evaluate on the clean test set

```bash
python src/evaluate.py --ckpt models/cnn_emnist.pt
```

This prints a per-class report and saves `results/confusion_matrix.png`.

## 6. Read a real photo

Put a photo of spaced handwriting in `data/real/`, then:

```bash
python src/pipeline.py --image data/real/sample_01.jpg
```

It prints the recognized text and saves a debug image (green boxes around each
detected character) in `results/`.

## 7. Launch the demo app

```bash
streamlit run app/demo.py
```

Your browser opens; upload a photo and see the result live. This is your
**thesis defense demo**.

## Quick check without training

Want to verify the plumbing before a full training run? Each module can run on
its own:

```bash
python src/data.py         # prints dataset sizes + a sample batch
python src/model.py        # prints model parameter counts + output shapes
python src/preprocess.py --image data/real/sample_01.jpg
python src/segment.py --image data/real/sample_01.jpg
```
