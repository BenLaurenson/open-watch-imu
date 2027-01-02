"""The exercise encoder: a small dilated 1D convolutional network with three outputs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .labels import NUM_CLASSES

INPUT_CHANNELS = 9
EMBEDDING_DIM = 64

# Typical spread of acceleration (g), rotation rate (rad/s) and gravity (g). Training replaces these with
# measured values. They are part of the model, so the watch passes raw Core Motion units.
DEFAULT_MEAN = (0.0,) * 9
DEFAULT_STD = (0.2,) * 3 + (1.0,) * 3 + (0.6,) * 3

# A slow push-up tilts the forearm by 10 degrees, a tenth of the spread above, and a curl by 150. So the model
# also sees each channel around its own average, magnified and then squashed. This is where squashing starts.
FINE = (0.06,) * 3 + (0.25,) * 3 + (0.1,) * 3


class EncoderOutput(NamedTuple):
    class_logits: Tensor  # [B, num_classes]
    embedding: Tensor  # [B, 64], unit length
    active_prob: Tensor  # [B, 1], 0...1


class SeparableBlock(nn.Module):
    """Dilated depthwise-separable residual block. A stride of 2 halves the length."""

    def __init__(self, inputs: int, outputs: int, dilation: int, stride: int = 1, kernel: int = 5) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(
                inputs,
                inputs,
                kernel,
                stride,
                padding=dilation * (kernel // 2),
                dilation=dilation,
                groups=inputs,
                bias=False,
            ),
            nn.BatchNorm1d(inputs),
            nn.Conv1d(inputs, 2 * outputs, 1, bias=False),
            nn.BatchNorm1d(2 * outputs),
            nn.ReLU(),
            nn.Conv1d(2 * outputs, outputs, 1, bias=False),
            nn.BatchNorm1d(outputs),
        )
        self.shortcut: nn.Module = nn.Identity()
        if inputs != outputs or stride != 1:
            self.shortcut = nn.Sequential(nn.Conv1d(inputs, outputs, 1, stride, bias=False), nn.BatchNorm1d(outputs))

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.shortcut(x) + self.body(x))


class ExerciseEncoder(nn.Module):
    """`[B, 9, 128]` raw IMU windows to class logits, a unit embedding and the probability of lifting."""

    mean: Tensor
    std: Tensor
    fine: Tensor

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        widths: Sequence[int] = (48, 80, 112),
        dropout: float = 0.2,
        mean: Sequence[float] = DEFAULT_MEAN,
        std: Sequence[float] = DEFAULT_STD,
    ) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, INPUT_CHANNELS, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, INPUT_CHANNELS, 1))
        self.register_buffer("fine", torch.tensor(FINE, dtype=torch.float32).view(1, INPUT_CHANNELS, 1))
        a, b, c = widths
        self.stem = nn.Sequential(
            nn.Conv1d(2 * INPUT_CHANNELS, a, 7, padding=3, bias=False), nn.BatchNorm1d(a), nn.ReLU()
        )
        # The last block sees 135 input samples, just over one window.
        self.blocks = nn.Sequential(
            SeparableBlock(a, a, dilation=1),
            SeparableBlock(a, b, dilation=1, stride=2),
            SeparableBlock(b, b, dilation=2),
            SeparableBlock(b, c, dilation=1, stride=2),
            SeparableBlock(c, c, dilation=2),
            SeparableBlock(c, c, dilation=4),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * c, num_classes)
        self.projector = nn.Sequential(nn.Linear(2 * c, 128), nn.ReLU(), nn.Linear(128, EMBEDDING_DIM))
        self.activity = nn.Linear(2 * c, 1)

    def features(self, x: Tensor) -> Tensor:
        coarse = (x - self.mean) / self.std
        fine = torch.tanh((x - x.mean(dim=2, keepdim=True)) / self.fine)
        x = self.blocks(self.stem(torch.cat([coarse, fine], dim=1)))
        return torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1)

    def logits(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Class logits, embedding and the activity logit. Training uses the logit for numerical safety."""
        pooled = self.features(x)
        kept = self.dropout(pooled)
        # The epsilon has to survive 16-bit floats, where PyTorch's default rounds to zero.
        embedding = F.normalize(self.projector(pooled), dim=1, eps=1e-6)
        return self.classifier(kept), embedding, self.activity(kept)

    def forward(self, imu_window: Tensor) -> EncoderOutput:
        class_logits, embedding, activity = self.logits(imu_window)
        return EncoderOutput(class_logits, embedding, torch.sigmoid(activity))


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
