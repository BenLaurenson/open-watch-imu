"""A dilated Res2Net with channel attention that starts from the physics of a forearm.

The raw nine channels leave a small network to find out by itself that gravity and rotation belong together. Here
the stem hands it what a biomechanist would plot: jerk, acceleration along and across gravity, how fast the forearm
tilts, and how far it has tilted within the window. A strict pull-up tilts the forearm by 5 to 12 degrees, so most of
those are magnified and squashed.

Everything is ordinary arithmetic that Core ML converts to 32-bit operations on the CPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..labels import NUM_CLASSES
from ..model import DEFAULT_MEAN, DEFAULT_STD, EMBEDDING_DIM, FINE, INPUT_CHANNELS, EncoderOutput
from . import register_architecture

# Where squashing starts for the change between two samples: g, rad/s and g. Gravity turns by 0.01 g per sample when
# the forearm tilts at 0.5 rad/s.
STEP = (0.08,) * 3 + (0.25,) * 3 + (0.01,) * 3
INVARIANTS = 7
PHYSICS_CHANNELS = 3 * INPUT_CHANNELS + INVARIANTS


class AuxiliaryOutput(NamedTuple):
    fixed_hand_logit: Tensor  # [B, 1], push-ups, pull-ups and dips against everything else
    tilt: Tensor  # [B, 1], how far the forearm tilts within the window, on the scale the training script chooses


class PhysicsStem(nn.Module):
    """`[B, 9, T]` raw motion to `[B, 34, T]` physical quantities. Has no weights."""

    mean: Tensor
    std: Tensor
    fine: Tensor
    step: Tensor

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        super().__init__()
        for name, values in (("mean", mean), ("std", std), ("fine", FINE), ("step", STEP)):
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32).view(1, INPUT_CHANNELS, 1))

    def forward(self, x: Tensor) -> Tensor:
        average = x.mean(dim=2, keepdim=True)
        coarse = (x - self.mean) / self.std
        fine = torch.tanh((x - average) / self.fine)
        change = x[:, :, 1:] - x[:, :, :-1]
        change = torch.tanh(torch.cat([change[:, :, :1], change], dim=2) / self.step)

        a, w, g = x[:, 0:3], x[:, 3:6], x[:, 6:9]
        vertical = (a * g).sum(dim=1, keepdim=True)
        across = a - vertical * g
        tangential = torch.sqrt((across * across).sum(dim=1, keepdim=True) + 1e-6)
        spin = torch.sqrt((w * w).sum(dim=1, keepdim=True) + 1e-6)
        # In the watch's frame gravity changes at -w x g, so this is the tilt of the forearm without its roll about
        # the vertical, and free of the noise that differences would add.
        wx, wy, wz = w[:, 0:1], w[:, 1:2], w[:, 2:3]
        gx, gy, gz = g[:, 0:1], g[:, 1:2], g[:, 2:3]
        tilting = torch.cat([wy * gz - wz * gy, wz * gx - wx * gz, wx * gy - wy * gx], dim=1)
        away = g - average[:, 6:9]
        displaced = torch.sqrt((away * away).sum(dim=1, keepdim=True) + 1e-6)
        return torch.cat(
            [
                coarse,
                fine,
                change,
                torch.tanh(vertical / 0.3),
                torch.tanh(tangential / 0.3),
                torch.tanh(spin / 2.0),
                torch.tanh(tilting / 0.5),
                torch.tanh(displaced / 0.15),
            ],
            dim=1,
        )


class MultiScaleStem(nn.Module):
    """The same signal through short, medium and long filters side by side: 60, 140 and 300 ms.

    Halves the rate to 25 Hz. Nothing a lifter does lives above that, and the blocks behind it cost half as much.
    """

    def __init__(self, inputs: int, outputs: int, kernels: Sequence[int] = (3, 7, 15)) -> None:
        super().__init__()
        widths = [outputs // len(kernels)] * len(kernels)
        widths[0] += outputs - sum(widths)
        self.branches = nn.ModuleList(
            nn.Conv1d(inputs, width, kernel, stride=2, padding=kernel // 2, bias=False)
            for width, kernel in zip(widths, kernels, strict=True)
        )
        self.norm = nn.BatchNorm1d(outputs)

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.norm(torch.cat([branch(x) for branch in self.branches], dim=1)))


class SqueezeExcite(nn.Module):
    """Turns channels up or down by what the whole window looks like."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        inner = max(16, channels // reduction)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Conv1d(channels, inner, 1), nn.ReLU(), nn.Conv1d(inner, channels, 1), nn.Sigmoid()
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gate(x)


class SERes2Block(nn.Module):
    """Widen, filter each quarter of the channels at its own scale, narrow, weigh the channels, add the input.

    The quarters form a chain: the first passes through, and each later one also sees the result of the one before.
    One block therefore covers four lengths at once, up to three times the reach of a single filter.
    """

    def __init__(
        self, inputs: int, outputs: int, dilation: int, halve: bool = False, kernel: int = 5, scales: int = 4,
        expansion: int = 2, drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.scales, self.drop_path = scales, drop_path
        self.part = expansion * outputs // scales
        hidden = self.part * scales
        self.pool: nn.Module = nn.AvgPool1d(2) if halve else nn.Identity()
        self.widen = nn.Sequential(nn.Conv1d(inputs, hidden, 1, bias=False), nn.BatchNorm1d(hidden), nn.ReLU())
        self.filters = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(
                    self.part, self.part, kernel, padding=dilation * (kernel // 2), dilation=dilation,
                    groups=self.part, bias=False,
                ),
                nn.BatchNorm1d(self.part),
            )
            for _ in range(scales - 1)
        )
        self.narrow = nn.Sequential(nn.ReLU(), nn.Conv1d(hidden, outputs, 1, bias=False), nn.BatchNorm1d(outputs))
        self.attend = SqueezeExcite(outputs)
        self.shortcut: nn.Module = nn.Identity()
        if inputs != outputs:
            self.shortcut = nn.Sequential(nn.Conv1d(inputs, outputs, 1, bias=False), nn.BatchNorm1d(outputs))

    def forward(self, x: Tensor) -> Tensor:
        x = self.pool(x)
        wide = self.widen(x)
        size = self.part
        parts = [wide[:, 0:size]]
        previous = None
        for i, convolve in enumerate(self.filters, 1):
            piece = wide[:, i * size : (i + 1) * size]
            previous = convolve(piece if previous is None else piece + previous)
            parts.append(previous)
        y = self.attend(self.narrow(torch.cat(parts, dim=1)))
        if self.training and self.drop_path > 0:
            keep = (torch.rand(len(y), 1, 1, device=y.device) >= self.drop_path).to(y.dtype)
            y = y * keep / (1 - self.drop_path)
        return F.relu(self.shortcut(x) + y)


class AttentiveStatisticsPooling(nn.Module):
    """Weighted mean and spread over time. Each channel learns which moments of a rep to look at."""

    def __init__(self, channels: int, inner: int = 64) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Conv1d(channels, inner, 1), nn.Tanh(), nn.Conv1d(inner, channels, 1))

    def forward(self, h: Tensor) -> Tensor:
        weight = torch.softmax(self.score(h), dim=2)
        mean = (weight * h).sum(dim=2, keepdim=True)
        away = h - mean
        spread = torch.sqrt(torch.clamp((weight * away * away).sum(dim=2, keepdim=True), min=1e-5))
        return torch.cat([mean, spread], dim=1).flatten(1)


@register_architecture("physics_se_res2tcn")
class PhysicsSERes2TCN(nn.Module):
    """`[B, 9, 128]` raw IMU windows to class logits, a unit embedding and the probability of lifting."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        widths: Sequence[int] = (96, 128, 176),
        pooled: int = 256,
        dropout: float = 0.25,
        drop_path: float = 0.05,
        mean: Sequence[float] = DEFAULT_MEAN,
        std: Sequence[float] = DEFAULT_STD,
    ) -> None:
        super().__init__()
        a, b, c = widths
        self.physics = PhysicsStem(mean, std)
        self.stem = MultiScaleStem(PHYSICS_CHANNELS, a)
        self.early = nn.Sequential(
            SERes2Block(a, a, dilation=1, drop_path=drop_path),
            SERes2Block(a, b, dilation=2, drop_path=drop_path),
        )
        self.late = nn.ModuleList(
            [
                SERes2Block(b, c, dilation=1, halve=True, drop_path=drop_path),
                SERes2Block(c, c, dilation=2, drop_path=drop_path),
                SERes2Block(c, c, dilation=4, drop_path=drop_path),
            ]
        )
        # Every depth has its say, because some lifts show in the details and others in the whole arc.
        self.merge = nn.Sequential(nn.Conv1d(3 * c, pooled, 1, bias=False), nn.BatchNorm1d(pooled), nn.ReLU())
        self.pool = AttentiveStatisticsPooling(pooled)
        self.pool_norm = nn.BatchNorm1d(2 * pooled)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * pooled, num_classes)
        self.projector = nn.Sequential(nn.Linear(2 * pooled, 128), nn.ReLU(), nn.Linear(128, EMBEDDING_DIM))
        self.activity = nn.Sequential(nn.Linear(2 * pooled, 64), nn.ReLU(), nn.Linear(64, 1))
        # Used in training only. Core ML export traces `forward`, which never touches them.
        self.fixed_hand = nn.Linear(2 * pooled, 1)
        self.tilt = nn.Linear(2 * pooled, 1)

    def features(self, x: Tensor, keep: Tensor | None = None) -> Tensor:
        """`[B, 2 * pooled]`. `keep` is `[B, 1, T]`, zero where training hides a stretch of time (SpecAugment)."""
        h = self.physics(x)
        if keep is not None:
            h = h * keep  # zero is the average of every channel, or close to it
        h = self.early(self.stem(h))
        depths = []
        for block in self.late:
            h = block(h)
            depths.append(h)
        return self.pool_norm(self.pool(self.merge(torch.cat(depths, dim=1))))

    def _heads(self, pooled: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        kept = self.dropout(pooled)
        embedding = F.normalize(self.projector(pooled), dim=1, eps=1e-6)
        return self.classifier(kept), embedding, self.activity(kept)

    def logits(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Class logits, embedding and the activity logit. Training uses the logit for numerical safety."""
        return self._heads(self.features(x))

    def forward_with_aux(
        self, x: Tensor, keep: Tensor | None = None
    ) -> tuple[tuple[Tensor, Tensor, Tensor], AuxiliaryOutput]:
        """`logits` plus the two training-only heads."""
        pooled = self.features(x, keep)
        return self._heads(pooled), AuxiliaryOutput(self.fixed_hand(pooled), self.tilt(pooled))

    def forward(self, imu_window: Tensor) -> EncoderOutput:
        class_logits, embedding, activity = self.logits(imu_window)
        return EncoderOutput(class_logits, embedding, torch.sigmoid(activity))
