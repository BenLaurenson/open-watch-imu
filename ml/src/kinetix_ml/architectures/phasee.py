"""The three network families of the hillclimb with one more look at the physics of a loaded arm.

On a real watch every loaded muscle trembles, at 4 Hz and more and by up to 0.1 g. That buries the push of a slow press
and makes a pull-up, whose hand never leaves the bar, look as if it had one. Raw acceleration along gravity, which the
three families already had, says little there. Smoothed, it tells the two apart at a glance: a hand that travels half a
metre in two seconds pushes by 0.07 g and more, one that holds on to something by next to nothing.

`LoadedArm` therefore separates push from tremor, sets the push against how far the forearm tilts, and gives the roll
of the forearm as a direction that does not jump. Its channels are laid behind the ones each family has. With `adopt`
an earlier network goes on where it was: the new inputs start with weights of zero and change nothing until trained.

The watch still hands over `[1, 9, 128]` raw Core Motion units.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import register_architecture
from .conv_conformer import ENRICHED_CHANNELS, ConvConformer
from .dual_branch_tcn import MACRO_CHANNELS, MICRO_CHANNELS, DualBranchTCN
from .physics_se_res2tcn import PHYSICS_CHANNELS, PhysicsSERes2TCN

SAMPLE_RATE = 50.0
BRIEF, LONG = 9, 25  # samples. A tremor of 5.5 Hz averages out over the first, half a second is a phase of a rep.


def _smooth(x: Tensor, width: int) -> Tensor:
    return F.avg_pool1d(F.pad(x, (width // 2, width // 2), mode="replicate"), width, 1)


def _length(x: Tensor, least: float) -> Tensor:
    """`[B, 1, T]` length of the vectors. `least` keeps the root's slope finite where there is nothing."""
    return torch.sqrt((x * x).sum(dim=1, keepdim=True) + least)


class LoadedArm(nn.Module):
    """`[B, 9, 128]` Core Motion units to `[B, 20, 128]` channels between about -1 and 1. Has no weights."""

    CHANNELS = 20

    def forward(self, x: Tensor) -> Tensor:
        accel, gyro, gravity = x[:, 0:3], x[:, 3:6], x[:, 6:9]
        vertical = (accel * gravity).sum(dim=1, keepdim=True)
        horizontal = accel - vertical * gravity
        brief = _smooth(torch.cat([vertical, horizontal, accel, gyro], dim=1), BRIEF)
        up, side = brief[:, 0:1], brief[:, 1:4]
        slow = _smooth(brief[:, 0:4], LONG)

        # What smoothing took away is tremor. Its strength changes slowly, with the effort.
        rough = x[:, 0:6] - brief[:, 4:10]
        rough = rough * rough
        tremor = torch.cat([rough[:, 0:3].sum(dim=1, keepdim=True), rough[:, 3:6].sum(dim=1, keepdim=True)], dim=1)
        # Pooling on a GPU keeps a running sum, which can end a hair below zero after a knock.
        tremor = torch.sqrt(F.relu(_smooth(tremor, LONG)) + 1e-6)

        # How fast and how far gravity moves over the face of the watch: the tilt of the forearm.
        ahead = F.pad(gravity, (3, 3), mode="replicate")
        turning = (ahead[:, :, 6:] - ahead[:, :, :-6]) * (SAMPLE_RATE / 6)
        away = gravity - gravity.mean(dim=2, keepdim=True)
        reach = _length(away, 1e-5)

        # Tilt against push. Close to 1 where the hand is held in place and the body moves, close to 0 where it travels.
        speed, push = _length(turning, 1e-4), _length(brief[:, 0:4], 1e-6)
        held = speed / (speed + 8.0 * push + 0.05)
        # And once more for the whole window, on a logarithmic scale.
        tilted = torch.log((reach * reach).mean(dim=2, keepdim=True) + 1e-4)
        pushed = torch.log((push * push).mean(dim=2, keepdim=True) + 1e-5)
        level = torch.cat([tilted * 0.25 + 1.0, pushed * 0.25 + 1.5, (tilted - pushed) * 0.25], dim=1)

        across = _length(gravity[:, 1:3], 1e-4)
        return torch.cat(
            [
                torch.tanh(up / 0.10),
                torch.tanh(slow[:, 0:1] / 0.04),
                torch.tanh(_length(side, 1e-6) / 0.10),
                torch.tanh(_length(slow[:, 1:4], 1e-6) / 0.04),
                torch.tanh(tremor[:, 0:1] / 0.08),
                torch.tanh(tremor[:, 1:2] / 0.4),
                torch.tanh(turning),
                2.0 * held - 1.0,
                away / 0.4,
                reach / 0.3 - 1.0,
                gravity[:, 1:3] / across,
                across,
                level.expand(-1, -1, x.shape[2]),
            ],
            dim=1,
        )


class Beside(nn.Module):
    """The physics a family already has, followed by `LoadedArm`."""

    def __init__(self, first: nn.Module) -> None:
        super().__init__()
        self.first, self.loaded = first, LoadedArm()

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([self.first(x), self.loaded(x)], dim=1)


def _wider(conv: nn.Conv1d, inputs: int) -> nn.Conv1d:
    """The same convolution for `inputs` channels. Weights of its own, because the count of a layer is fixed."""
    return nn.Conv1d(
        inputs, conv.out_channels, conv.kernel_size[0], conv.stride[0], padding=conv.padding[0], bias=conv.bias is not None
    )


@register_architecture("phasee_conformer")
class PhaseEConformer(ConvConformer):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.enrich = Beside(self.enrich)
        self.stem[0] = _wider(self.stem[0], ENRICHED_CHANNELS + LoadedArm.CHANNELS)


@register_architecture("phasee_res2tcn")
class PhaseERes2TCN(PhysicsSERes2TCN):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.physics = Beside(self.physics)
        self.stem.branches = nn.ModuleList(_wider(c, PHYSICS_CHANNELS + LoadedArm.CHANNELS) for c in self.stem.branches)


@register_architecture("phasee_dual_branch")
class PhaseEDualBranch(DualBranchTCN):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.loaded = LoadedArm()
        self.micro_stem[0] = _wider(self.micro_stem[0], MICRO_CHANNELS + LoadedArm.CHANNELS)
        self.macro_stem[0] = _wider(self.macro_stem[0], MACRO_CHANNELS + LoadedArm.CHANNELS)

    def views(self, x: Tensor) -> tuple[Tensor, Tensor]:
        micro, macro = super().views(x)
        loaded = self.loaded(x)
        return torch.cat([micro, loaded], dim=1), torch.cat([macro, loaded], dim=1)


SUCCESSORS = {
    "conv_conformer": "phasee_conformer",
    "physics_se_res2tcn": "phasee_res2tcn",
    "dual_branch_tcn": "phasee_dual_branch",
}
# Where the physics of the earlier networks went, and the layers that got more inputs.
_MOVED = {"phasee_conformer": ("enrich.", "enrich.first."), "phasee_res2tcn": ("physics.", "physics.first.")}
_WIDER = ("stem.0.weight", "stem.branches.", "micro_stem.0.weight", "macro_stem.0.weight")


def adopt(model: nn.Module, arch: str, state: dict[str, Tensor]) -> None:
    """Fills a Phase E network with the weights of its predecessor, so that it answers exactly the same."""
    before, after = _MOVED.get(SUCCESSORS[arch], ("", ""))
    mine, filled = model.state_dict(), {}
    for name, value in state.items():
        moved = after + name.removeprefix(before) if before and name.startswith(before) else name
        if moved.startswith(_WIDER) and value.ndim == 3 and value.shape != mine[moved].shape:
            grown = torch.zeros_like(mine[moved])
            grown[:, : value.shape[1]] = value
            value = grown
        filled[moved] = value
    model.load_state_dict(filled)


def successor(arch: str, kwargs: dict, state: dict[str, Tensor]) -> tuple[nn.Module, str]:
    """The Phase E network that goes on from this one, and its name."""
    from . import build_architecture

    model = build_architecture(SUCCESSORS[arch], **kwargs)
    adopt(model, arch, state)
    return model, SUCCESSORS[arch]


__all__: Sequence[str] = ("LoadedArm", "PhaseEConformer", "PhaseEDualBranch", "PhaseERes2TCN", "adopt", "successor")
