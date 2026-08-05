"""
model.py — The neural networks that recognize a single 28x28 character.

Start with ``SimpleCNN`` (the main model of the thesis). ``TinyViT`` is an
optional Vision Transformer for the "CNN vs Transformer" comparison chapter —
you can ignore it until you get there.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from data import NUM_CLASSES


class SimpleCNN(nn.Module):
    """A small but effective convolutional network for 28x28 grayscale input.

    Architecture (each Conv block: conv -> BN -> ReLU -> conv -> BN -> ReLU -> pool):
        1x28x28 -> 32x14x14 -> 64x7x7 -> flatten -> 256 -> NUM_CLASSES

    On EMNIST Balanced this typically reaches ~88-90% test accuracy.
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28 -> 14

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class TinyViT(nn.Module):
    """A minimal Vision Transformer (OPTIONAL — for the comparison chapter).

    It splits the 28x28 image into 7x7 patches, embeds them, adds a learnable
    [CLS] token, runs a few Transformer encoder layers, and classifies from the
    [CLS] token. Kept intentionally small so it trains on modest hardware.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        patch: int = 7,
        dim: int = 128,
        depth: int = 4,
        heads: int = 4,
    ):
        super().__init__()
        assert 28 % patch == 0, "patch size must divide 28"
        self.patch = patch
        n_patches = (28 // patch) ** 2
        patch_dim = patch * patch  # grayscale -> 1 channel

        self.patch_embed = nn.Linear(patch_dim, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 2,
            dropout=0.1, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def _to_patches(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,1,28,28) -> (B, n_patches, patch*patch)
        b = x.shape[0]
        p = self.patch
        x = x.unfold(2, p, p).unfold(3, p, p)          # (B,1,4,4,7,7)
        x = x.contiguous().view(b, -1, p * p)          # (B,16,49)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = self._to_patches(x)
        x = self.patch_embed(x)                         # (B, n_patches, dim)
        cls = self.cls_token.expand(b, -1, -1)          # (B,1,dim)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.encoder(x)
        x = self.norm(x[:, 0])                          # take [CLS] token
        return self.head(x)


def build_model(name: str = "cnn") -> nn.Module:
    """Factory so train.py/evaluate.py can pick a model by name."""
    name = name.lower()
    if name == "cnn":
        return SimpleCNN()
    if name == "vit":
        return TinyViT()
    raise ValueError(f"unknown model '{name}' (expected 'cnn' or 'vit')")


if __name__ == "__main__":
    for m in ("cnn", "vit"):
        net = build_model(m)
        n_params = sum(p.numel() for p in net.parameters())
        out = net(torch.randn(2, 1, 28, 28))
        print(f"{m:>4}: params={n_params:,}  output={tuple(out.shape)}")
