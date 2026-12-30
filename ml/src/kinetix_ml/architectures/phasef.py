"""Phase F: the room that the watch had left, used in two different ways.

The Phase E champion is 1.9 MB and takes 0.28 ms. The watch allows 3.5 MB and 0.45 ms here. Both networks go on from
trained weights and neither starts from nothing.

- `PhaseFRes2TCN` is the champion with wider layers and `Stance`, a few numbers about the whole window. `grown` fills
  it so that it answers exactly as before: a new channel may listen to everybody, and nobody listens to it until training
  finds it a use.
- `PhaseFConformer` puts attention behind the champion's own multi-scale front. The earlier conformers normalised every
  token by itself (LayerNorm) and pooled means and maxima alone, so how *little* an arm moved was lost before anybody
  looked, and the slow way back of a cable row passed for rest. Here the convolutions reach the pooling on their own
  way too, with their size intact, and the pooling reports the spread.

The watch still hands over `[1, 9, 128]` raw Core Motion units.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..labels import NUM_CLASSES
from ..model import DEFAULT_MEAN, DEFAULT_STD, EMBEDDING_DIM, EncoderOutput
from . import register_architecture
from .conv_conformer import TOKENS, ConformerBlock
from .phasee import Beside, LoadedArm, _smooth, _wider
from .physics_se_res2tcn import PHYSICS_CHANNELS, AttentiveStatisticsPooling, MultiScaleStem, PhysicsStem, SERes2Block

INPUTS = PHYSICS_CHANNELS + LoadedArm.CHANNELS
QUARTER = 32  # samples


class Stance(nn.Module):
    """`[B, 9, 128]` to `[B, 21]`: where the forearm points, which way it went and how hard the arm works.

    Pooling over learned channels blurs these. Whether a bench is flat or inclined is a lean of the forearm by some
    ten degrees, and a strict pull-up leaves the hang to one side and comes back, while a swaying body goes both ways.
    """

    SIZE = 21

    def forward(self, x: Tensor) -> Tensor:
        gravity, gyro = x[:, 6:9], _smooth(x[:, 3:6], 9)
        # Not `avg_pool1d`: on Apple's GPUs it reads the wrong samples from a slice of a transposed tensor, without a word.
        quarters = gravity.reshape(-1, 3, 4, QUARTER).mean(dim=3)
        first, second, third, last = quarters.unbind(2)
        mean = quarters.mean(dim=2)
        away = torch.sqrt(((gravity - mean[:, :, None]) ** 2).mean(dim=2) + 1e-6)
        rough = x[:, 0:6] - _smooth(x[:, 0:6], 9)
        effort = torch.stack([(rough[:, 0:3] ** 2).sum(dim=1).mean(dim=1), (rough[:, 3:6] ** 2).sum(dim=1).mean(dim=1)], dim=1)
        turning = (gyro * gyro).mean(dim=2)
        vertical = _smooth((x[:, 0:3] * gravity).sum(dim=1, keepdim=True), 25)
        push = torch.sqrt((vertical * vertical).mean(dim=2) + 1e-6)
        return torch.cat(
            [
                mean,
                torch.tanh((last - first) / 0.15),
                torch.tanh((second + third - first - last) / 0.15),
                torch.tanh(away / 0.15),
                torch.log(effort + 1e-5) * 0.2 + 1.2,
                torch.log(turning + 1e-4) * 0.2 + 0.8,
                torch.tanh(push / 0.05),
                torch.tanh((third - second) / 0.15),
            ],
            dim=1,
        )


class Heads(nn.Module):
    """Class logits, embedding and activity from one summary of the window. Its parts keep the champion's names."""

    def _build_heads(self, inputs: int, num_classes: int, dropout: float) -> None:
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(inputs, num_classes)
        self.projector = nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, EMBEDDING_DIM))
        self.activity = nn.Sequential(nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, 1))

    def features(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def logits(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Class logits, embedding and the activity logit. Training uses the logit for numerical safety."""
        pooled = self.features(x)
        kept = self.dropout(pooled)
        return self.classifier(kept), F.normalize(self.projector(pooled), dim=1, eps=1e-6), self.activity(kept)

    def forward(self, imu_window: Tensor) -> EncoderOutput:
        class_logits, embedding, activity = self.logits(imu_window)
        return EncoderOutput(class_logits, embedding, torch.sigmoid(activity))


class _Stood(nn.Module):
    """`Stance` and the layers that make something of it."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.stance = Stance()
        self.body = nn.Sequential(nn.Linear(Stance.SIZE, size), nn.ReLU(), nn.Linear(size, size), nn.ReLU())

    def forward(self, x: Tensor) -> Tensor:
        return self.body(self.stance(x))


def _front(widths: Sequence[int], drop_path: float, mean: Sequence[float], std: Sequence[float]) -> tuple[nn.Module, nn.Module, nn.Module]:
    a, b = widths[:2]
    stem = MultiScaleStem(PHYSICS_CHANNELS, a)
    stem.branches = nn.ModuleList(_wider(c, INPUTS) for c in stem.branches)
    early = nn.Sequential(SERes2Block(a, a, dilation=1, drop_path=drop_path), SERes2Block(a, b, dilation=2, drop_path=drop_path))
    return Beside(PhysicsStem(mean, std)), stem, early


@register_architecture("phasef_res2tcn")
class PhaseFRes2TCN(Heads):
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        widths: Sequence[int] = (120, 160, 232),
        pooled: int = 320,
        stance: int = 48,
        dropout: float = 0.25,
        drop_path: float = 0.05,
        mean: Sequence[float] = DEFAULT_MEAN,
        std: Sequence[float] = DEFAULT_STD,
    ) -> None:
        super().__init__()
        _, b, c = widths
        self.physics, self.stem, self.early = _front(widths, drop_path, mean, std)
        self.late = nn.ModuleList(
            [
                SERes2Block(b, c, dilation=1, halve=True, drop_path=drop_path),
                SERes2Block(c, c, dilation=2, drop_path=drop_path),
                SERes2Block(c, c, dilation=4, drop_path=drop_path),
            ]
        )
        self.merge = nn.Sequential(nn.Conv1d(3 * c, pooled, 1, bias=False), nn.BatchNorm1d(pooled), nn.ReLU())
        self.pool = AttentiveStatisticsPooling(pooled)
        self.pool_norm = nn.BatchNorm1d(2 * pooled)
        self.stood = _Stood(stance)
        self._build_heads(2 * pooled + stance, num_classes, dropout)

    def features(self, x: Tensor) -> Tensor:
        h, depths = self.early(self.stem(self.physics(x))), []
        for block in self.late:
            h = block(h)
            depths.append(h)
        return torch.cat([self.pool_norm(self.pool(self.merge(torch.cat(depths, dim=1)))), self.stood(x)], dim=1)


@register_architecture("phasef_conformer")
class PhaseFConformer(Heads):
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        widths: Sequence[int] = (96, 128, 176),
        width: int = 128,
        blocks: int = 4,
        heads: int = 4,
        kernel: int = 9,
        expansion: float = 2.0,
        pooled: int = 256,
        stance: int = 48,
        drop: float = 0.1,
        dropout: float = 0.2,
        drop_path: float = 0.05,
        mean: Sequence[float] = DEFAULT_MEAN,
        std: Sequence[float] = DEFAULT_STD,
    ) -> None:
        super().__init__()
        _, b, c = widths
        self.physics, self.stem, self.early = _front(widths, drop_path, mean, std)
        self.late = SERes2Block(b, c, dilation=1, halve=True, drop_path=drop_path)
        self.enter = nn.Conv1d(c, width, 1)
        self.place = nn.Parameter(torch.randn(1, TOKENS, width) * 0.02)
        self.blocks = nn.ModuleList(ConformerBlock(width, heads, kernel, expansion, drop) for _ in range(blocks))
        # What the convolutions saw goes along beside what attention made of it.
        self.merge = nn.Sequential(nn.Conv1d(c + width, pooled, 1, bias=False), nn.BatchNorm1d(pooled), nn.ReLU())
        self.pool = AttentiveStatisticsPooling(pooled)
        self.pool_norm = nn.BatchNorm1d(2 * pooled)
        self.stood = _Stood(stance)
        self._build_heads(2 * pooled + stance, num_classes, dropout)

    def features(self, x: Tensor) -> Tensor:
        local = self.late(self.early(self.stem(self.physics(x))))
        h = self.enter(local).transpose(1, 2) + self.place
        for block in self.blocks:
            h = block(h)
        merged = self.merge(torch.cat([local, h.transpose(1, 2)], dim=1))
        return torch.cat([self.pool_norm(self.pool(merged)), self.stood(x)], dim=1)


# MARK: Growing

Places = Sequence[int]


def _run(start: int, count: int) -> list[int]:
    return list(range(start, start + count))


class _Growth:
    """Copies a small network into a larger one of the same shape, layer by layer.

    For each layer it is told where the old outputs and inputs went. Old outputs get their old weights and nothing from
    new inputs. New outputs keep the random weights they were built with.
    """

    def __init__(self, new: nn.Module, old: dict[str, Tensor]) -> None:
        self.new, self.old = new.state_dict(), old
        self.taken: set[str] = set()

    def layer(self, name: str, outputs: Places, inputs: Places | None = None, source: str | None = None) -> None:
        source = source or name
        for part in ("weight", "bias"):
            if f"{source}.{part}" not in self.old:
                continue
            mine, theirs = self.new[f"{name}.{part}"], self.old[f"{source}.{part}"]
            rows = torch.as_tensor(outputs)
            if part == "bias" or inputs is None:
                mine[rows] = theirs
            else:
                whole = torch.zeros((len(rows), *mine.shape[1:]))
                whole[:, torch.as_tensor(inputs)] = theirs
                mine[rows] = whole
            self.taken.add(f"{name}.{part}")

    def norm(self, name: str, places: Places, source: str | None = None) -> None:
        source, rows = source or name, torch.as_tensor(places)
        for part in ("weight", "bias", "running_mean", "running_var"):
            self.new[f"{name}.{part}"][rows] = self.old[f"{source}.{part}"]
        self.new[f"{name}.num_batches_tracked"] = self.old[f"{source}.num_batches_tracked"]

    def same(self, name: str, source: str | None = None) -> None:
        for key, value in self.old.items():
            if key.startswith((source or name) + "."):
                self.new[name + key.removeprefix(source or name)] = value

    def block(self, name: str, block: SERes2Block, inputs: Places, outputs: Places, source: str | None = None) -> None:
        source = source or name
        part = self.old[f"{source}.filters.0.0.weight"].shape[0]
        hidden = [place for i in range(block.scales) for place in _run(i * block.part, part)]
        self.layer(f"{name}.widen.0", hidden, inputs, f"{source}.widen.0")
        self.norm(f"{name}.widen.1", hidden, f"{source}.widen.1")
        for i in range(block.scales - 1):
            self.layer(f"{name}.filters.{i}.0", _run(0, part), None, f"{source}.filters.{i}.0")
            self.norm(f"{name}.filters.{i}.1", _run(0, part), f"{source}.filters.{i}.1")
        self.layer(f"{name}.narrow.1", outputs, hidden, f"{source}.narrow.1")
        self.norm(f"{name}.narrow.2", outputs, f"{source}.narrow.2")
        inner = _run(0, self.old[f"{source}.attend.gate.1.weight"].shape[0])
        self.layer(f"{name}.attend.gate.1", inner, outputs, f"{source}.attend.gate.1")
        self.layer(f"{name}.attend.gate.3", outputs, inner, f"{source}.attend.gate.3")
        if isinstance(block.shortcut, nn.Sequential):
            self.layer(f"{name}.shortcut.0", outputs, inputs, f"{source}.shortcut.0")
            self.norm(f"{name}.shortcut.1", outputs, f"{source}.shortcut.1")

    def front(self, model: PhaseFRes2TCN | PhaseFConformer) -> tuple[list[int], list[int]]:
        """Physics, stem and the two early blocks. Returns where the channels before and after the second block are."""
        self.same("physics")
        a, wide, old_wide = [], 0, 0
        for i, branch in enumerate(model.stem.branches):
            count = self.old[f"stem.branches.{i}.weight"].shape[0]
            self.layer(f"stem.branches.{i}", _run(0, count), _run(0, INPUTS))
            a += _run(wide, count)
            wide, old_wide = wide + branch.out_channels, old_wide + count
        self.norm("stem.norm", a)
        b = _run(0, self.old["early.1.narrow.2.weight"].shape[0])
        self.block("early.0", model.early[0], a, a)
        self.block("early.1", model.early[1], a, b)
        return a, b


@torch.no_grad()
def grown(model: PhaseFRes2TCN, champion: dict[str, Tensor]) -> PhaseFRes2TCN:
    """`model` with a `phasee_res2tcn`'s weights in it, giving the same answers to the last digits."""
    g = _Growth(model, champion)
    _, b = g.front(model)
    c, wide = _run(0, champion["late.0.narrow.2.weight"].shape[0]), model.late[0].narrow[2].num_features
    g.block("late.0", model.late[0], b, c)
    g.block("late.1", model.late[1], c, c)
    g.block("late.2", model.late[2], c, c)
    pooled, old = model.merge[1].num_features, champion["merge.1.weight"].shape[0]
    g.layer("merge.0", _run(0, old), [i * wide + j for i in range(3) for j in c])
    g.norm("merge.1", _run(0, old))
    g.layer("pool.score.0", _run(0, champion["pool.score.0.weight"].shape[0]), _run(0, old))
    g.layer("pool.score.2", _run(0, old), _run(0, champion["pool.score.2.weight"].shape[1]))
    both = _run(0, old) + _run(pooled, old)
    g.norm("pool_norm", both)
    for name in ("classifier", "projector.0", "activity.0"):
        g.layer(name, _run(0, champion[f"{name}.weight"].shape[0]), both)
    g.same("projector.2")
    g.same("activity.2")
    model.load_state_dict(g.new)
    return model


@torch.no_grad()
def fronted(model: PhaseFConformer, champion: dict[str, Tensor]) -> PhaseFConformer:
    """`model` with the champion's convolutions in front of its attention, which has everything still to learn."""
    g = _Growth(model, champion)
    _, b = g.front(model)
    g.block("late", model.late, b, _run(0, champion["late.0.narrow.2.weight"].shape[0]), "late.0")
    model.load_state_dict(g.new)
    return model


__all__: Sequence[str] = ("PhaseFConformer", "PhaseFRes2TCN", "Stance", "fronted", "grown")
