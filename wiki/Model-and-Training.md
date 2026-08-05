# Model & Training

## The models (`src/model.py`)

### SimpleCNN — the main model

A small **Convolutional Neural Network**. CNNs are the natural choice for images:
they learn small visual patterns (edges, curves, loops) and combine them.

```
1×28×28
  → [Conv 32 + Conv 32 + Pool] → 32×14×14
  → [Conv 64 + Conv 64 + Pool] → 64×7×7
  → Flatten → Dropout → Linear 256 → Linear 47
```

Each conv block uses **BatchNorm** (stabilizes training) and **ReLU**
(non-linearity). **Dropout** in the classifier reduces overfitting. Expect
~**88–90%** test accuracy on EMNIST Balanced.

### TinyViT — optional, for the comparison chapter

A minimal **Vision Transformer**: it cuts the image into 7×7 patches, treats them
like a sequence of "tokens", and uses self-attention. It satisfies the
"Transformer" technique from the original topic and gives you a **CNN vs
Transformer** chapter. Ignore it until your CNN works end-to-end.

Pick a model by name:

```python
from model import build_model
net = build_model("cnn")   # or "vit"
```

## How training works (`src/train.py`)

Training = repeatedly showing the model examples and nudging its weights to make
fewer mistakes.

1. **Forward pass:** model predicts classes for a batch.
2. **Loss:** `CrossEntropyLoss` measures how wrong the predictions are.
3. **Backward pass:** `loss.backward()` computes gradients.
4. **Update:** `AdamW` optimizer adjusts the weights.
5. Repeat for all batches = **one epoch**; repeat for several epochs.

Extras already wired in:

- **Cosine learning-rate schedule** — smoothly lowers the step size over time.
- **Validation after each epoch** — we save the checkpoint with the best
  *validation* accuracy (not training accuracy), which avoids overfitting.
- **Device auto-select** — uses CUDA/MPS GPU if available, else CPU.

### Commands

```bash
python src/train.py --epochs 10 --model cnn        # main model
python src/train.py --epochs 15 --model vit        # optional comparison
python src/train.py --epochs 10 --batch-size 256 --lr 1e-3
```

### What a checkpoint contains

`train.py` saves a dictionary to `models/<model>_emnist.pt`:

```python
{ "model_name", "state_dict", "classes", "num_classes", "val_acc" }
```

`evaluate.load_checkpoint()` uses this to rebuild the exact model later — no
guessing required.

## Tips for better accuracy

- Train a few more epochs (10 → 15–20) if val accuracy is still rising.
- Keep the training augmentation modest — too much makes learning harder.
- If the model overfits (train acc ≫ val acc), increase dropout or augmentation.
- Look at the [confusion matrix](Evaluation.md) to see *which* characters get
  confused (e.g. `I`/`l`/`1`) — that's great thesis material.
