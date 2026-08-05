# Troubleshooting

Common problems and how to fix them.

## Installation

**`pip install -r requirements.txt` fails on `torch`.**
Install PyTorch using the selector at
[pytorch.org/get-started](https://pytorch.org/get-started/locally/) for your OS /
CUDA version, then re-run the rest.

**`cv2` import error / "DLL load failed" on Windows.**
`pip install opencv-python`. If it still fails, try
`pip install opencv-python-headless` (no GUI dependencies — fine for this project).

## Training

**Training is extremely slow.**
You're on CPU. Use Google Colab (free GPU): `Runtime → Change runtime type → GPU`.
`train.py` auto-detects the GPU.

**First run stalls at "Downloading".**
EMNIST is ~500 MB; the first download takes a while. It's cached in `data/`
afterward. If it fails midway, delete `data/EMNIST/` and retry.

**Validation accuracy is stuck near random (~2%).**
Almost always the **orientation quirk** — make sure the EMNIST transpose fix in
`data.py` is applied (it is by default). Random ≈ 1/47.

**Train accuracy ≫ validation accuracy (overfitting).**
Increase dropout in `model.py`, add more augmentation in `data.py`, or train
fewer epochs.

## Pipeline / real photos

**`FileNotFoundError: Could not read image`.**
Wrong path, or an unsupported/corrupt file. Use a real `.jpg`/`.png` and a
correct relative path from the project root.

**"Checkpoint not found: models/cnn_emnist.pt".**
Train first: `python src/train.py`. The demo needs a trained model.

**Segmentation finds too many / too few boxes.**
Inspect `results/<name>_debug.png`. Then tune in `segment.py`:
- Too many tiny boxes → raise `min_area` in `find_char_boxes`.
- Characters merged into one box → they're touching; write them more spaced.
- Whole page detected as one box → lower `max_area_frac`.

**Recognition is poor even though boxes look right.**
- Check contrast in `results/preprocessed.png`; tune `blockSize`/`C` in
  `binarize()` (`preprocess.py`).
- Make sure ink is **dark on light paper** (we invert to white-on-black).
- Remember EMNIST only knows the 47 balanced classes — punctuation, symbols, and
  some lowercase letters aren't in the label set.

**Spaces are wrong in the output.**
Space detection uses the gap between characters. Adjust the `0.6 * median_w`
threshold in `segment_characters()` (`segment.py`).

## Streamlit demo

**`streamlit: command not found`.**
`pip install streamlit`, and run from the **project root**:
`streamlit run app/demo.py`.

**`ModuleNotFoundError: preprocess` (or similar) in the demo.**
Run it from the project root so `app/demo.py` can find `../src`. It adds `src/`
to the path automatically, but only relative to the project layout.
