"""Physics-informed Conv-Conformer: a strided convolution stem, a few Conformer blocks and attentive pooling.

A dilated convolution has to pass the start of a rep on to its end through several layers. Here every one of the 32
tokens, 80 ms each, looks at all the others directly. That is what tells a slow rep that turns round from a sway, and
an even curl from an uneven one.

Written for Core ML on the watch's CPU: the length is fixed, attention is a plain matrix product, and normalisation in
the convolution branches is batch normalisation, which the converter folds into the weights.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..labels import NUM_CLASSES
from ..model import DEFAULT_MEAN, DEFAULT_STD, EMBEDDING_DIM, FINE, INPUT_CHANNELS, EncoderOutput
from . import register_architecture

WINDOW = 128
TOKENS = 32

# Where squashing starts for the change from one sample to the next, and for gravity at its most magnified. A strict
# pull-up may tilt the forearm by five degrees, which moves gravity by under 0.05 g to either side.
STEP = (0.05,) * 3 + (0.2,) * 3 + (0.012,) * 3
FINEST_GRAVITY = 0.03
PHYSICS_SCALE = (0.15, 0.2, 1.0, 1.0, 1.0, 1.0)
ENRICHED_CHANNELS = 3 * INPUT_CHANNELS + 3 + len(PHYSICS_SCALE)


class PhysicsFeatures(nn.Module):
    """`[B, 9, 128]` Core Motion units to `[B, 36, 128]` channels of about unit size."""

    mean: Tensor
    std: Tensor
    fine: Tensor
    step: Tensor
    physics: Tensor

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        super().__init__()
        for name, values in (("mean", mean), ("std", std), ("fine", FINE), ("step", STEP), ("physics", PHYSICS_SCALE)):
            self.register_buffer(name, torch.tensor(list(values), dtype=torch.float32).view(1, -1, 1))

    def forward(self, x: Tensor) -> Tensor:
        centred = x - x.mean(dim=2, keepdim=True)
        step = x - torch.cat([x[:, :, :1], x[:, :, :-1]], dim=2)
        accel, gyro, gravity = x[:, 0:3], x[:, 3:6], x[:, 6:9]
        # Along gravity and across it. Neither changes when the watch turns on the wrist.
        vertical = (accel * gravity).sum(dim=1, keepdim=True)
        across = accel - vertical * gravity
        across = torch.sqrt((across * across).sum(dim=1, keepdim=True) + 1e-4)
        spin = (gyro * gravity).sum(dim=1, keepdim=True)  # turning that gravity cannot see
        gx, gy, gz = gyro[:, 0:1], gyro[:, 1:2], gyro[:, 2:3]
        vx, vy, vz = gravity[:, 0:1], gravity[:, 1:2], gravity[:, 2:3]
        tipping = [gy * vz - gz * vy, gz * vx - gx * vz, gx * vy - gy * vx]
        physics = torch.cat([vertical, across, spin, *tipping], dim=1)
        return torch.cat(
            [
                (x - self.mean) / self.std,
                torch.tanh(centred / self.fine),
                torch.tanh(centred[:, 6:9] / FINEST_GRAVITY),
                torch.tanh(step / self.step),
                physics / self.physics,
            ],
            dim=1,
        )


class StridedBlock(nn.Module):
    """Depthwise-separable residual block that halves the length."""

    def __init__(self, inputs: int, outputs: int, kernel: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(inputs, inputs, kernel, 2, padding=kernel // 2, groups=inputs, bias=False),
            nn.BatchNorm1d(inputs),
            nn.Conv1d(inputs, 2 * outputs, 1, bias=False),
            nn.BatchNorm1d(2 * outputs),
            nn.SiLU(),
            nn.Conv1d(2 * outputs, outputs, 1, bias=False),
            nn.BatchNorm1d(outputs),
        )
        self.shortcut = nn.Sequential(nn.Conv1d(inputs, outputs, 1, 2, bias=False), nn.BatchNorm1d(outputs))

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.shortcut(x) + self.body(x))


class FeedForward(nn.Module):
    def __init__(self, width: int, expansion: float) -> None:
        super().__init__()
        hidden = round(width * expansion)
        self.norm = nn.LayerNorm(width)
        self.up, self.down = nn.Linear(width, hidden), nn.Linear(hidden, width)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.up(self.norm(x))))


class SelfAttention(nn.Module):
    """Multi-head attention over a fixed number of tokens, with a learned bias for every distance between two."""

    offsets: Tensor

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"{heads} heads do not divide a width of {width}")
        self.heads, self.size = heads, width // heads
        self.scale = self.size**-0.5
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.distance = nn.Parameter(torch.zeros(heads, 2 * TOKENS - 1))
        place = torch.arange(TOKENS)
        self.register_buffer("offsets", place[None] - place[:, None] + TOKENS - 1, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        mixed = self.qkv(self.norm(x)).view(-1, TOKENS, 3 * self.heads, self.size).transpose(1, 2)
        q, k, v = mixed[:, : self.heads], mixed[:, self.heads : 2 * self.heads], mixed[:, 2 * self.heads :]
        score = (q * self.scale) @ k.transpose(-2, -1) + self.distance[:, self.offsets]
        mixed = torch.softmax(score, dim=-1) @ v
        return self.out(mixed.transpose(1, 2).reshape(-1, TOKENS, self.heads * self.size))


class ConvolutionModule(nn.Module):
    """Pointwise and gated, then depthwise, then pointwise again. Works on `[B, width, 32]`."""

    def __init__(self, width: int, kernel: int) -> None:
        super().__init__()
        self.gate = nn.Conv1d(width, 2 * width, 1)
        self.body = nn.Sequential(
            nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Conv1d(width, width, 1),
        )
        self.width = width

    def forward(self, x: Tensor) -> Tensor:
        gated = self.gate(x)
        return self.body(gated[:, : self.width] * torch.sigmoid(gated[:, self.width :]))


class ConformerBlock(nn.Module):
    """Half a feed-forward step, attention, convolution and the other half step, all residual.

    Training leaves out whole branches for some windows (stochastic depth) in place of dropout inside them, which is as
    good against overfitting and several times cheaper on Apple's GPUs.
    """

    def __init__(self, width: int, heads: int, kernel: int, expansion: float, drop: float) -> None:
        super().__init__()
        self.before = FeedForward(width, expansion)
        self.attention = SelfAttention(width, heads)
        self.norm = nn.LayerNorm(width)
        self.convolution = ConvolutionModule(width, kernel)
        self.after = FeedForward(width, expansion)
        self.final = nn.LayerNorm(width)
        self.drop = drop

    def _kept(self, branch: Tensor) -> Tensor:
        if not self.training or self.drop == 0:
            return branch
        keep = 1 - self.drop
        return branch * ((torch.rand(len(branch), 1, 1, device=branch.device) < keep).to(branch.dtype) / keep)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self._kept(0.5 * self.before(x))
        x = x + self._kept(self.attention(x))
        x = x + self._kept(self.convolution(self.norm(x).transpose(1, 2)).transpose(1, 2))
        x = x + self._kept(0.5 * self.after(x))
        return self.final(x)


class AttentivePooling(nn.Module):
    """Each learned query picks its own weighted mean over time. The largest value is kept as well."""

    def __init__(self, width: int, queries: int) -> None:
        super().__init__()
        self.queries, self.width = queries, width
        self.key = nn.Linear(width, width // 2)
        self.query = nn.Linear(width // 2, queries)

    def forward(self, x: Tensor) -> Tensor:
        weight = torch.softmax(self.query(torch.tanh(self.key(x))), dim=1)  # [B, 32, queries]
        picked = (weight.transpose(1, 2) @ x).reshape(-1, self.queries * self.width)
        return torch.cat([picked, x.amax(dim=1)], dim=1)


class CosineClassifier(nn.Module):
    """Logits are cosines between the features and one direction per class, times a learned scale."""

    def __init__(self, inputs: int, classes: int, scale: float = 16.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(classes, inputs) * 0.02)
        self.log_scale = nn.Parameter(torch.tensor(scale).log())
        self.bias = nn.Parameter(torch.zeros(classes))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Logits, and the plain cosines for a margin during training."""
        cosine = F.normalize(x, dim=1, eps=1e-6) @ F.normalize(self.weight, dim=1, eps=1e-6).t()
        return cosine * self.log_scale.exp() + self.bias, cosine


@register_architecture("conv_conformer")
class ConvConformer(nn.Module):
    """`[B, 9, 128]` raw IMU windows to class logits, a unit embedding and the probability of lifting."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        stem: Sequence[int] = (64, 96),
        width: int = 128,
        blocks: int = 3,
        heads: int = 4,
        kernel: int = 7,
        expansion: float = 2.0,
        queries: int = 4,
        drop: float = 0.1,
        head_dropout: float = 0.2,
        mean: Sequence[float] = DEFAULT_MEAN,
        std: Sequence[float] = DEFAULT_STD,
    ) -> None:
        super().__init__()
        self.enrich = PhysicsFeatures(mean, std)
        a, b = stem
        self.stem = nn.Sequential(
            nn.Conv1d(ENRICHED_CHANNELS, a, 7, padding=3, bias=False),
            nn.BatchNorm1d(a),
            nn.SiLU(),
            StridedBlock(a, b, 7),
            StridedBlock(b, width, 7),
        )
        self.place = nn.Parameter(torch.randn(1, TOKENS, width) * 0.02)
        self.blocks = nn.ModuleList(ConformerBlock(width, heads, kernel, expansion, drop) for _ in range(blocks))
        self.pool = AttentivePooling(width, queries)
        pooled = (queries + 1) * width
        self.dropout = nn.Dropout(head_dropout)
        self.neck = nn.Sequential(nn.Linear(pooled, 2 * width), nn.LayerNorm(2 * width), nn.SiLU())
        self.classifier = CosineClassifier(2 * width, num_classes)
        self.projector = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, EMBEDDING_DIM))
        self.activity = nn.Sequential(nn.Linear(pooled, width // 2), nn.SiLU(), nn.Linear(width // 2, 1))

    def tokens(self, x: Tensor, blend: tuple[Tensor, Tensor] | None = None) -> Tensor:
        x = self.stem(self.enrich(x)).transpose(1, 2)
        if blend is not None:
            partner, share = blend
            x = torch.lerp(x, x[partner], share[:, None, None])
        x = x + self.place
        for block in self.blocks:
            x = block(x)
        return x

    def heads(self, x: Tensor, blend: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Class logits, embedding, activity logit and the classifier's cosines.

        `blend` is for training: which window to mix into each one after the stem, and how much of it. Mixing raw
        signals would average two directions of gravity into one that nobody's arm has.
        """
        pooled = self.dropout(self.pool(self.tokens(x, blend)))
        features = self.neck(pooled)
        class_logits, cosine = self.classifier(self.dropout(features))
        # The epsilon has to survive 16-bit floats, where PyTorch's default rounds to zero.
        embedding = F.normalize(self.projector(features), dim=1, eps=1e-6)
        return class_logits, embedding, self.activity(pooled), cosine

    def logits(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Class logits, embedding and the activity logit. Training uses the logit for numerical safety."""
        return self.heads(x)[:3]

    def forward(self, imu_window: Tensor) -> EncoderOutput:
        class_logits, embedding, activity = self.logits(imu_window)
        return EncoderOutput(class_logits, embedding, torch.sigmoid(activity))
