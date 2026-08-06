"""
crnn.py — CRNN (CNN + BiLSTM + CTC) baseline for Khmer text-line recognition.

This is Baseline A from the proposal: the standard image-to-sequence OCR network
(Shi, Bai & Yao, 2017). A CNN turns a line image into a horizontal sequence of
feature vectors, a BiLSTM adds left-to-right context, and a linear layer predicts
a class (or CTC blank) per horizontal step.

Input:  grayscale line image, fixed HEIGHT = 32, variable width, shape [B, 1, 32, W].
Output: log-probabilities [T, B, num_classes] ready for torch.nn.CTCLoss,
        where T ≈ W/4 is the number of horizontal steps.

We deliberately keep this simple and faithful to the original paper — it is the
baseline the custom Stacking-Aware model must beat, not the final model.
"""

from __future__ import annotations

import torch
import torch.nn as nn

IMG_HEIGHT = 32  # all line images are resized to this height


class CRNN(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 1, rnn_hidden: int = 256):
        super().__init__()
        # CNN feature extractor (VGG-style), configured so a 32-px-tall input
        # collapses to height 1 while keeping horizontal resolution (~W/4).
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),                                   # 32x W -> 16 x W/2
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),                                   # -> 8 x W/4
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)),                 # -> 4 x W/4
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)),                 # -> 2 x W/4
            nn.Conv2d(512, 512, 2, 1, 0), nn.BatchNorm2d(512), nn.ReLU(True),  # -> 1 x (W/4-1)
        )
        # Two-layer bidirectional LSTM over the width sequence.
        self.rnn = nn.LSTM(512, rnn_hidden, num_layers=2,
                           bidirectional=True, batch_first=False)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, 32, W]
        feat = self.cnn(x)                 # [B, 512, 1, T]
        b, c, h, w = feat.size()
        assert h == 1, f"expected feature height 1, got {h} (input must be 32px tall)"
        feat = feat.squeeze(2)             # [B, 512, T]
        feat = feat.permute(2, 0, 1)       # [T, B, 512]  (time-major for RNN/CTC)
        rnn_out, _ = self.rnn(feat)        # [T, B, 2*hidden]
        logits = self.fc(rnn_out)          # [T, B, num_classes]
        return logits.log_softmax(2)       # CTCLoss expects log-probabilities


def build_crnn(num_classes: int) -> CRNN:
    return CRNN(num_classes=num_classes)


if __name__ == "__main__":
    # Shape smoke test (needs torch installed; run on Colab or after pip install).
    model = build_crnn(num_classes=80)
    dummy = torch.zeros(2, 1, IMG_HEIGHT, 256)  # batch of 2, width 256
    out = model(dummy)
    print("output shape [T, B, C]:", tuple(out.shape))
    assert out.shape[1] == 2 and out.shape[2] == 80
    print("OK: CRNN forward shape test passed")
