"""Two specialists that look at the same window at different magnifications, and a summary of its rhythm.

A curl turns the forearm by 150 degrees at 4 rad/s. A strict pull-up tilts it by 6 at 0.15 rad/s, hardly more than a
body that sways on a bar. One set of filters has to choose which of the two it resolves. Here the micro branch sees
the window magnified and squashed, the macro branch sees it in ordinary units, and the rhythm branch gets numbers
that filters find hard to compute: how large the motion is, along which axis, and at which lag it repeats. A gate
decides how much each of them counts.

Everything is derived from the raw `[B, 9, 128]` window inside `forward`, with operations that Core ML runs exactly.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..labels import NUM_CLASSES
from ..model import DEFAULT_MEAN, DEFAULT_STD, EMBEDDING_DIM, FINE, INPUT_CHANNELS, EncoderOutput
from . import register_architecture

SAMPLE_RATE = 50.0
WINDOW = 128
# Samples at 25 Hz, which is 0.32 to 2 s.
LAGS = (8, 10, 13, 16, 19, 22, 25, 29, 34, 39, 44, 50)
SEGMENTS = 8

# Below this spread (g, rad/s, g) a channel holds little but sensor noise, so its rhythm is not worth normalising.
NOISE_FLOOR = (0.01,) * 3 + (0.02,) * 3 + (0.004,) * 3
MICRO_CHANNELS = 18
MACRO_CHANNELS = 28


def _around_mean(x: Tensor) -> Tensor:
    return x - x.mean(dim=2, keepdim=True)


def _cross(a: Tensor, b: Tensor) -> Tensor:
    """Cross product over channels. `torch.cross` has no Core ML counterpart."""
    ax, ay, az = a[:, 0:1], a[:, 1:2], a[:, 2:3]
    bx, by, bz = b[:, 0:1], b[:, 1:2], b[:, 2:3]
    return torch.cat([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], dim=1)


def _slope(x: Tensor, reach: int = 3) -> Tensor:
    """Rate of change per second over `2 * reach` samples, which keeps sensor noise from drowning slow motion."""
    padded = F.pad(x, (reach, reach), mode="replicate")
    return (padded[:, :, 2 * reach :] - padded[:, :, : -2 * reach]) * (SAMPLE_RATE / (2 * reach))


class SqueezeExcite(nn.Module):
    """Scales each channel by what the whole window looks like."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.down = nn.Conv1d(channels, channels // reduction, 1)
        self.up = nn.Conv1d(channels // reduction, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(self.up(F.relu(self.down(x.mean(dim=2, keepdim=True)))))


class Block(nn.Module):
    """Dilated depthwise-separable residual block with channel attention. A stride of 2 halves the length."""

    def __init__(
        self,
        inputs: int,
        outputs: int,
        kernel: int,
        dilation: int = 1,
        stride: int = 1,
        expand: int = 2,
        squeeze: bool = True,
    ) -> None:
        super().__init__()
        hidden = expand * outputs
        self.body = nn.Sequential(
            nn.Conv1d(
                inputs, inputs, kernel, stride,
                padding=dilation * (kernel // 2), dilation=dilation, groups=inputs, bias=False,
            ),
            nn.BatchNorm1d(inputs),
            nn.Conv1d(inputs, hidden, 1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, outputs, 1, bias=False),
            nn.BatchNorm1d(outputs),
        )
        self.attention = SqueezeExcite(outputs) if squeeze else nn.Identity()
        self.shortcut: nn.Module = nn.Identity()
        if inputs != outputs or stride != 1:
            self.shortcut = nn.Sequential(nn.Conv1d(inputs, outputs, 1, stride, bias=False), nn.BatchNorm1d(outputs))

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.shortcut(x) + self.attention(self.body(x)))


class AttentivePool(nn.Module):
    """Mean and spread over the moments that matter, and the plain maximum. `[B, C, T]` to `[B, outputs]`."""

    def __init__(self, channels: int, outputs: int, shared: bool = False) -> None:
        """`shared` weighs the moments once for all channels, which is quicker."""
        super().__init__()
        self.score: nn.Module = nn.Conv1d(channels, 1, 1)
        if not shared:
            self.score = nn.Sequential(
                nn.Conv1d(channels, channels // 4, 1), nn.Tanh(), nn.Conv1d(channels // 4, channels, 1)
            )
        self.project = nn.Sequential(nn.Linear(3 * channels, outputs, bias=False), nn.BatchNorm1d(outputs), nn.ReLU())

    def forward(self, x: Tensor) -> Tensor:
        weight = torch.softmax(self.score(x), dim=2)
        mean = (weight * x).sum(dim=2)
        away = x - mean[:, :, None]
        spread = torch.sqrt((weight * away * away).sum(dim=2) + 1e-4)
        return self.project(torch.cat([mean, spread, x.amax(dim=2)], dim=1))


class RhythmSummary(nn.Module):
    """How large the motion is, which way it goes, and at which lag it repeats, from the raw window."""

    floor: Tensor
    COUNT = 3 * 9 + 1 + 9 * len(LAGS) + 2 * 9 + 9 * SEGMENTS + 1

    def __init__(self, outputs: int, hidden: int = 160, dropout: float = 0.1) -> None:
        super().__init__()
        self.register_buffer("floor", torch.tensor(NOISE_FLOOR, dtype=torch.float32).view(1, INPUT_CHANNELS, 1))
        self.normalise = nn.BatchNorm1d(self.COUNT)
        self.mlp = nn.Sequential(
            nn.Linear(self.COUNT, hidden, bias=False), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, outputs, bias=False), nn.BatchNorm1d(outputs), nn.ReLU(),
        )

    def describe(self, x: Tensor) -> Tensor:
        """`[B, COUNT]` numbers with a physical meaning."""
        centre = x.mean(dim=2)
        smooth = F.avg_pool1d(x, 2, 2)  # 25 Hz
        away = _around_mean(smooth) / self.floor
        power = (away * away).mean(dim=2)
        parts = [centre]
        parts.append(0.5 * torch.log(power + 0.1))
        span = smooth.amax(dim=2) - smooth.amin(dim=2)
        parts.append(torch.log(span + 0.01))
        # For small angles the span of gravity in g is the tilt in radians.
        tilt = span[:, 6:9]
        parts.append(torch.log((tilt * tilt).sum(dim=1, keepdim=True) + 1e-4))

        # Energy of acceleration, rotation and tilt, so that a channel's rhythm counts by its part in the motion.
        grouped = power.view(-1, 3, 3)
        energy = grouped.sum(dim=2, keepdim=True) + 1.0
        level = energy.expand(-1, 3, 3).reshape(-1, INPUT_CHANNELS)
        length = WINDOW // 2
        for lag in LAGS:
            product = (away[:, :, : length - lag] * away[:, :, lag:]).mean(dim=2)
            parts.append(product / level)

        # Which way it moves: share of each axis, and how pairs of axes go together.
        parts.append(power / level)
        x1, x2, x3 = away[:, 0::3], away[:, 1::3], away[:, 2::3]
        pairs = torch.cat([(x1 * x2).mean(dim=2), (x2 * x3).mean(dim=2), (x1 * x3).mean(dim=2)], dim=1)
        parts.append(pairs / torch.cat([energy[:, :, 0]] * 3, dim=1))

        # The course of the window in a few steps, relative to its own size. A slow rep shows as half a wave.
        steps = F.avg_pool1d(away, length // SEGMENTS, length // SEGMENTS)
        parts.append((steps / torch.sqrt(level)[:, :, None]).reshape(-1, INPUT_CHANNELS * SEGMENTS))
        # Part of the rotation that is slow. Shaking and typing are quick.
        slow = (steps[:, 3:6] * steps[:, 3:6]).mean(dim=2).sum(dim=1, keepdim=True)
        parts.append(slow / energy[:, 1])
        return torch.cat(parts, dim=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(self.normalise(self.describe(x)))


@register_architecture("dual_branch_tcn")
class DualBranchTCN(nn.Module):
    """`[B, 9, 128]` raw IMU windows to class logits, a unit embedding and the probability of lifting."""

    mean: Tensor
    std: Tensor
    fine: Tensor

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        micro: int = 96,
        macro: Sequence[int] = (56, 96, 144),
        branch: int = 160,
        rhythm: int = 96,
        dropout: float = 0.25,
        lean: bool = False,
        mean: Sequence[float] = DEFAULT_MEAN,
        std: Sequence[float] = DEFAULT_STD,
    ) -> None:
        """`lean` keeps channel attention only where each branch ends, and pools with one weight per moment."""
        super().__init__()
        for name, values in (("mean", mean), ("std", std), ("fine", FINE)):
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32).view(1, INPUT_CHANNELS, 1))

        # At 25 Hz, where the last block sees the whole window. Slow motion needs no more.
        self.micro_stem = nn.Sequential(
            nn.Conv1d(MICRO_CHANNELS, micro, 7, 2, padding=3, bias=False), nn.BatchNorm1d(micro), nn.ReLU()
        )
        self.micro = nn.Sequential(
            *[Block(micro, micro, kernel=7, dilation=d, squeeze=not lean or d == 8) for d in (1, 2, 4, 8)]
        )
        self.micro_pool = AttentivePool(micro, branch, shared=lean)

        a, b, c = macro
        self.macro_stem = nn.Sequential(
            nn.Conv1d(MACRO_CHANNELS, a, 7, padding=3, bias=False), nn.BatchNorm1d(a), nn.ReLU()
        )
        self.macro = nn.Sequential(
            Block(a, a, kernel=5, squeeze=not lean),
            Block(a, b, kernel=5, stride=2, squeeze=not lean),
            Block(b, b, kernel=5, dilation=2, squeeze=not lean),
            Block(b, c, kernel=5, stride=2, squeeze=not lean),
            Block(c, c, kernel=5, dilation=2, squeeze=not lean),
            Block(c, c, kernel=5, dilation=4),
        )
        self.macro_pool = AttentivePool(c, branch, shared=lean)
        self.rhythm = RhythmSummary(rhythm)

        fused = 2 * branch + rhythm
        self.gate = nn.Sequential(nn.Linear(fused, fused // 4), nn.ReLU(), nn.Linear(fused // 4, fused))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(fused, num_classes)
        self.projector = nn.Sequential(nn.Linear(fused, 160), nn.ReLU(), nn.Linear(160, EMBEDDING_DIM))
        self.activity = nn.Sequential(nn.Linear(fused, 64), nn.ReLU(), nn.Linear(64, 1))
        # Each specialist also has to name the exercise alone while training. Otherwise the one that learns faster
        # leaves the other idle. The exported model does not contain these.
        self.alone = nn.ModuleList([nn.Linear(n, num_classes + 1) for n in (branch, branch, rhythm)])
        self.sizes = (branch, branch, rhythm)

    def views(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """What the two specialists look at: `[B, 18, 128]` and `[B, 28, 128]`."""
        accel, gyro, gravity = x[:, 0:3], x[:, 3:6], x[:, 6:9]
        detrended = _around_mean(x)
        d_accel, d_gyro, d_gravity = detrended[:, 0:3], detrended[:, 3:6], detrended[:, 6:9]
        turning = _slope(gravity)  # g per second, as good as rad/s
        micro = torch.cat(
            [
                torch.tanh(d_gravity / 0.08),
                torch.tanh(d_gravity / 0.025),
                torch.tanh(d_gyro / 0.20),
                # Rotation that moves gravity, which leaves out turning about the vertical and gyro bias along it.
                torch.tanh(_cross(gyro, gravity) / 0.20),
                torch.tanh(turning / 0.15),
                torch.tanh(d_accel / 0.05),
            ],
            dim=1,
        )
        vertical = (accel * gravity).sum(dim=1, keepdim=True)
        sideways = accel - vertical * gravity
        macro = torch.cat(
            [
                (x - self.mean) / self.std,
                torch.tanh(detrended / self.fine),
                vertical / 0.2,
                torch.sqrt((sideways * sideways).sum(dim=1, keepdim=True) + 1e-4) / 0.2,
                torch.sqrt((gyro * gyro).sum(dim=1, keepdim=True) + 1e-3) / 1.5 - 1.0,
                torch.sqrt((d_gravity * d_gravity).sum(dim=1, keepdim=True) + 1e-5) / 0.3 - 1.0,
                turning / 2.0,
                torch.tanh(_slope(gyro, 1) / 10.0),
            ],
            dim=1,
        )
        return micro, macro

    def branches(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        micro, macro = self.views(x)
        return (
            self.micro_pool(self.micro(self.micro_stem(micro))),
            self.macro_pool(self.macro(self.macro_stem(macro))),
            self.rhythm(x),
        )

    def heads(self, branches: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        joined = torch.cat(branches, dim=1)
        fused = joined * torch.sigmoid(self.gate(joined)) * 2.0
        kept = self.dropout(fused)
        # The epsilon has to survive 16-bit floats, where PyTorch's default rounds to zero.
        embedding = F.normalize(self.projector(fused), dim=1, eps=1e-6)
        return self.classifier(kept), embedding, self.activity(kept)

    def logits(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Class logits, embedding and the activity logit. Training uses the logit for numerical safety."""
        return self.heads(self.branches(x))

    def logits_with_specialists(self, x: Tensor) -> tuple[tuple[Tensor, Tensor, Tensor], list[Tensor]]:
        """Also what each branch says alone: class logits followed by an activity logit, `[B, num_classes + 1]`."""
        branches = self.branches(x)
        return self.heads(branches), [head(b) for head, b in zip(self.alone, branches, strict=True)]

    def forward(self, imu_window: Tensor) -> EncoderOutput:
        class_logits, embedding, activity = self.logits(imu_window)
        return EncoderOutput(class_logits, embedding, torch.sigmoid(activity))
