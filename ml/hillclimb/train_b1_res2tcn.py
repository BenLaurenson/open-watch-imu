"""Trains `physics_se_res2tcn` on the Virtual Gym, RecoFit, WISDM, RealDISP and the analytical simulator.

    uv run python hillclimb/train_b1_res2tcn.py --out first.pt --steps 6000
    uv run python hillclimb/train_b1_res2tcn.py --out second.pt --init first.pt --mine --lr 2e-3 --steps 5000 \
        --mine-most 16000 --torch-seed 2 --loss '{"rest_weight": 1.0}'
    uv run python hillclimb/train_b1_res2tcn.py --out third.pt --init second.pt --mine --lr 1.2e-3 --steps 3500 \
        --draws 3 --evaluations 7 --mine-most 16000 --torch-seed 3 --loss '{"rest_weight": 1.0}'

That is how candidates/b1_res2tcn.pt came about, by way of _v1, _v3 and _v4. The recipe improved between those runs, so
today's code trains a close relative of _v1 and _v3 and not the same weights. _v2 was a dead end.

Only training people are ever trained on, and `check_people` stops the run if that is not so. MM-Fit is never opened.
Validation people pick the step to keep. `--mine` scores the *training* windows with an earlier model and draws the ones
it gets wrong more often.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch import Tensor
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gpu_lock import mps_training_lock  # noqa: E402
from kinetix_ml.architectures import build_architecture  # noqa: E402
from kinetix_ml.datasets import (  # noqa: E402
    CONTEXT,
    HOP,
    MARGIN,
    RECOFIT_ROLL_DEG,
    WINDOW,
    AugmentConfig,
    Recording,
    WindowSet,
    augment,
    load_recofit,
    split_by_group,
)
from kinetix_ml.labels import CLASS_LABELS, ML_ROOT, NULL_INDEX, NUM_CLASSES, UNKNOWN_EXERCISE, index_of  # noqa: E402
from kinetix_ml.model import parameter_count  # noqa: E402
from kinetix_ml.real_datasets import load_all_extra_real, split_of  # noqa: E402
from kinetix_ml.synthetic_bootstrap import HOLD_SPELLS, HOLDS, NULL_ACTIVITIES, simulate_recordings  # noqa: E402
from kinetix_ml.train import default_device, load_checkpoint, save_checkpoint, supervised_contrastive_loss  # noqa: E402
from kinetix_ml.virtual_gym import load_virtual_gym_recordings  # noqa: E402

ARCH = "physics_se_res2tcn"
SEED = 0  # RecoFit's held-out people depend on it. See eval_e2e.training_leaks.
PUBLIC, VGYM = ML_ROOT / "data/public", ML_ROOT / "data/virtual_gym"

FIXED_HAND = ("push-up", "pull-up", "tricep-dip")
FIXED_HAND_INDEX = [index_of(slug) for slug in FIXED_HAND]

# MARK: Sampling

NULL_SHARE = 0.31  # of each batch
UNKNOWN_SHARE = 0.08
# On handles a push-up turns the wrist just as a dip does. The larger share wins those, and people do more push-ups.
CLASS_WEIGHT = {"push-up": 3.0, "pull-up": 2.5, "tricep-dip": 1.4}
# Within one exercise, and within null. Null leans on real people, because everyday life is where false alarms are.
LIFT_SOURCE = {"synthetic": 0.8, "vgym": 1.4, "recofit": 2.6, "realdisp": 0.8}
NULL_SOURCE = {"synthetic": 0.7, "vgym": 1.7, "recofit": 1.0, "wisdm": 1.2, "realdisp": 0.9}
# Within the null windows of either simulator. "around" is what comes before and after a set.
NULL_KIND = {
    "around": 5.0,
    "swaying-dead-hang": 4.0,
    "shifting-plank": 3.0,
    "dead-hang": 2.0,
    "dip-support-hold": 2.0,
    "plank": 1.5,
    "loaded-hold": 2.0,
    "rubbing-chalk": 2.0,
    "arm-circles": 1.5,
    "moving-dumbbells": 1.5,
}


@dataclass
class Corpus:
    """Windows with spare samples on both sides, and what is known about each."""

    x: np.ndarray  # [N, 9, CONTEXT] float32
    y: np.ndarray  # [N] class index, or UNKNOWN_EXERCISE. The exercise even where most of the window is rest.
    lifting: np.ndarray  # [N] share of the window that is lifting, 0 to 1
    group: np.ndarray
    source: np.ndarray
    kind: np.ndarray  # exercise or activity where the source says
    set_id: np.ndarray

    def __len__(self) -> int:
        return len(self.y)

    def take(self, index: np.ndarray) -> Corpus:
        return Corpus(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    @property
    def is_lift(self) -> np.ndarray:
        return self.lifting >= 0.5

    @property
    def label(self) -> np.ndarray:
        """As `build_windows` labels them."""
        return np.where(self.is_lift, self.y, NULL_INDEX)

    @staticmethod
    def concat(parts: Sequence[Corpus]) -> Corpus:
        offset, ids = 0, []
        for p in parts:
            ids.append(p.set_id + offset)
            offset += int(p.set_id.max(initial=-1)) + 1
        merged = {f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Corpus)}
        return Corpus(**merged | {"set_id": np.concatenate(ids)})


def cut(
    recordings: Sequence[Recording], kinds: Sequence[str] | None, rng: np.random.Generator, lift: int | None,
    null: int | None,
) -> Corpus:
    """Like `build_windows`, but keeps how much of each window is lifting and what the recording was."""
    rows: list[tuple[int, int]] = []
    for i, r in enumerate(recordings):
        starts = np.arange(0, len(r.channels) - WINDOW + 1, HOP)
        most = lift if r.active.any() else null
        if most is not None and len(starts) > most:
            starts = np.sort(rng.choice(starts, most, replace=False))
        rows += [(i, int(s)) for s in starts]
    x = np.empty((len(rows), 9, CONTEXT), np.float32)
    y, lifting = np.empty(len(rows), np.int64), np.empty(len(rows), np.float32)
    reach = np.arange(-MARGIN, WINDOW + MARGIN)
    for n, (i, s) in enumerate(rows):
        r = recordings[i]
        x[n] = r.channels[np.clip(s + reach, 0, len(r.channels) - 1)].T
        active = r.active[s : s + WINDOW]
        lifting[n] = active.mean()
        if active.any():
            values, counts = np.unique(r.label[s : s + WINDOW][active], return_counts=True)
            y[n] = values[counts.argmax()]
        else:
            y[n] = NULL_INDEX
    owner = np.array([i for i, _ in rows], np.int64)
    names = np.array(kinds if kinds is not None else [""] * len(recordings), dtype="<U40")
    return Corpus(
        x, y, lifting, np.array([r.group for r in recordings], dtype="<U40")[owner],
        np.array([r.source for r in recordings], dtype="<U12")[owner], names[owner], owner,
    )


def sampling_weights(data: Corpus, hardness: np.ndarray | None = None) -> np.ndarray:
    """The chance of drawing each window. Exercises, sources and kinds of rest each get their share of a batch.

    `hardness` multiplies the chance within a share, so mining changes which windows are seen and not how often a class is.
    """
    label, weights = data.label, np.zeros(len(data))
    own = np.ones(len(data)) if hardness is None else hardness

    def fill(rows: np.ndarray, share: float) -> None:
        if rows.any():
            weights[rows] += share * own[rows] / own[rows].sum()

    def fill_sources(rows: np.ndarray, share: float, by_source: dict[str, float]) -> None:
        sources = np.unique(data.source[rows])
        total = sum(by_source[s] for s in sources)
        for source in sources:
            mine, part = rows & (data.source == source), share * by_source[source] / total
            if source not in ("vgym", "synthetic") or by_source is not NULL_SOURCE:
                fill(mine, part)
                continue
            kinds = np.unique(data.kind[mine])
            every = sum(NULL_KIND.get(k, 1.0) for k in kinds)
            for kind in kinds:
                fill(mine & (data.kind == kind), part * NULL_KIND.get(kind, 1.0) / every)

    fill_sources(label == NULL_INDEX, NULL_SHARE, NULL_SOURCE)
    fill_sources(label == UNKNOWN_EXERCISE, UNKNOWN_SHARE, LIFT_SOURCE)
    named = [int(c) for c in np.unique(label) if c not in (NULL_INDEX, UNKNOWN_EXERCISE)]
    shares = {c: CLASS_WEIGHT.get(CLASS_LABELS[c], 1.0) for c in named}
    for c, share in shares.items():
        fill_sources(label == c, (1 - NULL_SHARE - UNKNOWN_SHARE) * share / sum(shares.values()), LIFT_SOURCE)
    return weights / weights.sum()


# MARK: Data


def split_people(recordings: Sequence[Recording], fractions: tuple[float, float, float]) -> list[set[str]]:
    """Who is in training, validation and test, from the very function train.py uses."""
    people = sorted({r.group for r in recordings if len(r.channels) >= WINDOW})
    n = len(people)
    one_each = WindowSet(
        np.zeros((n, 1, 1)), np.zeros(n), np.zeros(n), np.array(people), np.array(people), np.arange(n)
    )
    return [set(part.group.tolist()) for part in split_by_group(one_each, fractions, SEED)]


def vgym_recordings(split: str) -> tuple[list[Recording], list[str]]:
    """The recordings of one split and what each lifter was doing. The index lists them in the same order."""
    recordings = load_virtual_gym_recordings(VGYM, split=split)
    entries = [e for e in json.loads((VGYM / "index.json").read_text())["recordings"] if e["split"] == split]
    if [(e["group"], e["count"]) for e in entries] != [(r.group, len(r.channels)) for r in recordings]:
        raise SystemExit("The Virtual Gym's index no longer lists its recordings in the order they load")
    return recordings, ["around" if e["is_lift"] else e["name"] for e in entries]


def vgym_corpus(split: str, seed: int, per: int) -> Corpus:
    recordings, kinds = vgym_recordings(split)
    return cut(recordings, kinds, np.random.default_rng([seed, 7]), lift=per, null=per)


def synthetic_kinds(recordings: Sequence[Recording]) -> list[str]:
    """What each analytical recording is. Every lifter does their sets first and then each null activity in order."""
    program = [n for n in (*NULL_ACTIVITIES, *HOLDS) for _ in range(HOLD_SPELLS if n in HOLDS else 2)]
    names = {"dip-support": "dip-support-hold"}
    kinds, rest = [], {}
    for r in recordings:
        if r.active.any():
            kinds.append("around")
            continue
        at = rest.get(r.group, 0)
        rest[r.group] = at + 1
        kinds.append(names.get(program[at], program[at]))
    if set(rest.values()) != {len(program)}:
        raise SystemExit("The analytical simulator no longer runs through its null activities in the known order")
    return kinds


def fixed_corpus(lifters: int, cache: Path | None) -> tuple[Corpus, Corpus]:
    """Training and validation windows of every source but the Virtual Gym, whose windows are drawn anew."""
    path = cache / f"b1_fixed_v2_{lifters}.npz" if cache else None
    if path and path.exists():
        with np.load(path) as f:
            parts = [Corpus(**{k.name: f[f"{split}_{k.name}"] for k in fields(Corpus)}) for split in ("train", "val")]
        return parts[0], parts[1]
    rng = np.random.default_rng(SEED)
    train, val = [], []

    recordings = simulate_recordings(lifters, SEED)
    kinds = synthetic_kinds(recordings)
    people = split_people(recordings, (0.8, 0.1, 0.1))
    for into, who, most in ((train, people[0], 5), (val, people[1], 3)):
        mine = [i for i, r in enumerate(recordings) if r.group in who]
        into.append(cut([recordings[i] for i in mine], [kinds[i] for i in mine], rng, lift=most, null=most))
    del recordings
    print("simulated the analytical lifters", flush=True)

    recordings = load_recofit(PUBLIC / "recofit")
    people = split_people(recordings, (0.7, 0.15, 0.15))
    for into, who in ((train, people[0]), (val, people[1])):
        into.append(cut([r for r in recordings if r.group in who], None, rng, lift=40, null=8))
    del recordings
    print("cut RecoFit", flush=True)

    for into, split in ((train, "train"), (val, "val")):
        into.append(cut(load_all_extra_real(PUBLIC, split=split), None, rng, lift=12, null=12))
    print("cut WISDM and RealDISP", flush=True)
    result = Corpus.concat(train), Corpus.concat(val)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{f"{s}_{k.name}": getattr(c, k.name) for s, c in zip(("train", "val"), result) for k in fields(Corpus)})
    return result


def check_people(train: Corpus, val: Corpus) -> None:
    """Stops unless nobody who is held out is trained on."""
    if shared := set(train.group) & set(val.group):
        raise SystemExit(f"In training and validation: {sorted(shared)[:5]}")
    if "mmfit" in set(train.source) | set(val.source):
        raise SystemExit("MM-Fit is the blind test")
    real = {g for g, s in zip(train.group, train.source) if s in ("wisdm", "realdisp")}
    if wrong := [g for g in real if split_of(g) != "train"]:
        raise SystemExit(f"Not training people: {wrong[:5]}")
    # If the benchmark's validation stream holds exactly our validation people, both use the same split, and then its
    # test people are not in training either.
    stream = HERE / "streams/recofit_val.json"
    if stream.exists():
        theirs = {m["group"] for m in json.loads(stream.read_text())}
        ours = {str(g) for g, s in zip(val.group, val.source) if s == "recofit"}
        if not theirs <= ours:
            raise SystemExit("RecoFit is divided differently from the benchmark")


# MARK: Augmentation


def unit_gravity(x: Tensor) -> Tensor:
    g = x[:, 6:9]
    return torch.cat([x[:, 0:6], g / g.norm(dim=1, keepdim=True).clamp_min(1e-3)], dim=1)


def tilt_degrees(x: Tensor) -> Tensor:
    """`[B]` how far gravity moves within the window: twice its largest distance from the average."""
    g = x[:, 6:9]
    return 2 * (g - g.mean(dim=2, keepdim=True)).norm(dim=1).amax(dim=1) * 180 / math.pi


# How much smoothing a planted forearm may get, as the spread of a Gaussian in samples.
SMOOTH = (0.0, 1.0, 2.5, 5.0)


def smooth_bank(device: torch.device, reach: int = 15) -> Tensor:
    """`[4, 1, 31]` one Gaussian for each entry of SMOOTH."""
    at = torch.arange(-reach, reach + 1, device=device, dtype=torch.float32)
    filters = torch.stack([torch.exp(-0.5 * (at / max(s, 0.05)) ** 2) for s in SMOOTH])
    return (filters / filters.sum(dim=1, keepdim=True))[:, None]


def rescale_rocking(
    x: Tensor, fixed: Tensor, still: Tensor, shallowest: float = 9.0, widest: float = 7.0
) -> Tensor:
    """Makes some reps over a planted hand shallower, and some holds sway less or more.

    Over a planted hand rotation, tangential acceleration and the change in gravity are all proportional to the angle,
    so scaling them together gives what a shallower rep would have measured. Reps never go below `shallowest` degrees from
    end to end and holds never above `widest`. A hanging body sways by up to 7 degrees at the pace of a quick pull-up,
    and with reps scaled down to the same 6.5 degrees the second version still took every sway for a set.

    Scaling shrinks tremor and sensor noise as well. The first version did this to reps alone, and the model learned
    that a very quiet wrist must be lifting. So reps and holds get the same chance of being smoothed and rescaled.
    """
    b, device = len(x), x.device
    level = torch.randint(len(SMOOTH), (b,), device=device)
    quiet = F.conv1d(F.pad(x.flatten(0, 1)[:, None], (15, 15), mode="replicate"), smooth_bank(device))
    quiet = quiet.view(b, x.shape[1], len(SMOOTH), -1).gather(
        2, level[:, None, None, None].expand(-1, x.shape[1], 1, x.shape[2])
    )[:, :, 0]
    chosen = (fixed & (torch.rand(b, device=device) < 0.4)) | (still & (torch.rand(b, device=device) < 0.6))
    x = torch.where(chosen[:, None, None], quiet, x)
    tilt, share = tilt_degrees(x).clamp_min(0.05), torch.rand(b, device=device)
    shallower = torch.exp(share * torch.log((shallowest / tilt).clamp(max=1.0)))
    swaying = ((0.5 + (widest - 0.5) * share) / tilt).clamp(max=12.0)
    scale = torch.where(chosen, torch.where(fixed, shallower, swaying), 1.0)[:, None, None]
    centre = x[:, 6:9].mean(dim=2, keepdim=True)
    return unit_gravity(torch.cat([x[:, 0:6] * scale, centre + (x[:, 6:9] - centre) * scale], dim=1))


BLUR = torch.tensor([0.06, 0.24, 0.40, 0.24, 0.06])


def blur(x: Tensor, chosen: Tensor) -> Tensor:
    """Takes away what lies above 10 Hz. WISDM was sampled at 20 Hz, and smoothness must not give null away."""
    soft = F.conv1d(F.pad(x.flatten(0, 1)[:, None], (2, 2), mode="replicate"), BLUR.to(x.device)[None, None])
    return torch.where(chosen[:, None, None], soft[:, 0].view_as(x), x)


def mix(
    x: Tensor, y: Tensor, lifting: Tensor, same_class: float, boundary: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Same-class mixup, and windows that run from rest into a set or back out of it.

    Returns the windows, the share of each that is lifting, and which are untouched.
    """
    b, t, device = len(x), x.shape[2], x.device
    is_null = lifting <= 0.0
    # Neighbours after sorting by class, in random order within it, are partners of the same class.
    order = torch.argsort(y.float() + torch.rand(b, device=device) * 0.5)
    partner = torch.empty_like(order)
    partner[order] = torch.roll(order, -1)
    # Beta(0.4, 0.4) is not implemented on the GPU. This has the same shape: mostly close to one of the two.
    share = 0.5 + 0.5 * torch.rand(b, device=device).sqrt()
    alike = (y[partner] == y) & ~is_null & (lifting >= 0.99) & (lifting[partner] >= 0.99)
    alike &= torch.rand(b, device=device) < same_class
    mixed = share[:, None, None] * x + (1 - share[:, None, None]) * x[partner]

    # A crossfade of 0.2 to 0.8 s from somebody's rest, at either end.
    rows = torch.nonzero(is_null)[:, 0]
    fraction = lifting
    out = torch.where(alike[:, None, None], mixed, x)
    if len(rows):
        rest = x[rows[torch.randint(len(rows), (b,), device=device)]]
        entering = (lifting >= 0.99) & ~alike & (torch.rand(b, device=device) < boundary)
        edge = torch.rand(b, 1, device=device) * 0.85 * t
        width = 10 + 30 * torch.rand(b, 1, device=device)
        ramp = ((torch.arange(t, device=device)[None] - edge) / width + 0.5).clamp(0, 1)
        ramp = torch.where(torch.rand(b, 1, device=device) < 0.5, ramp, ramp.flip(1))
        joined = ramp[:, None] * x + (1 - ramp[:, None]) * rest
        out = torch.where(entering[:, None, None], joined, out)
        fraction = torch.where(entering, ramp.mean(dim=1), lifting)
        alike |= entering
    return torch.where(alike[:, None, None], unit_gravity(out), out), fraction, ~alike


def time_mask(b: int, t: int, chance: float, longest: int, device: torch.device) -> Tensor:
    """`[B, 1, T]` ones with a short stretch of zeros in some rows."""
    length = torch.rand(b, 1, device=device) * longest
    start = torch.rand(b, 1, device=device) * (t - length)
    at = torch.arange(t, device=device)[None]
    hidden = (at >= start) & (at < start + length) & (torch.rand(b, 1, device=device) < chance)
    return (~hidden).float()[:, None]


# MARK: Loss


@dataclass(frozen=True)
class LossConfig:
    contrastive: float = 0.3
    temperature: float = 0.1
    active: float = 1.2
    gamma_lift: float = 1.0  # focuses on lifting the model hardly believes in
    gamma_rest: float = 0.3  # low, because the watch reacts to 0.08 when the forearm rocks in rhythm
    rest_weight: float = 1.2
    fixed_hand: float = 0.2
    tilt: float = 0.2
    smoothing: float = 0.05


def soft(share: Tensor, low: float = 0.3, high: float = 0.7) -> Tensor:
    """How much a window counts as lifting, given the share of it that is. Half and half is truly undecided."""
    return ((share - low) / (high - low)).clamp(0, 1)


def decidable(y: Tensor, lifting: Tensor, tilt: Tensor, nothing: float = 5.0, enough: float = 7.5) -> Tensor:
    """How much each window counts, 0 to 1. Low for a pause in a set of push-ups, pull-ups or dips.

    With the forearm all but still, such a window is the same as one from a body that hangs and sways. The label says
    lifting for one and rest for the other, and a network taught both hedges on every sway. The detector ignores tilts
    below 5.7 degrees too (RepCounter's `smallestTilt`), and it bridges pauses by itself. These windows are left out
    and not called rest. Real people and the Virtual Gym have next to none, the analytical simulator has several percent.
    """
    planted = torch.isin(y, torch.tensor(FIXED_HAND_INDEX, device=y.device)) & (lifting > 0)
    return torch.where(planted, ((tilt - nothing) / (enough - nothing)).clamp(0, 1), 1.0)


def active_loss(logit: Tensor, target: Tensor, weight: Tensor, config: LossConfig) -> Tensor:
    """Asymmetric focal loss."""
    p = torch.sigmoid(logit)
    lift = target * (1 - p) ** config.gamma_lift * F.softplus(-logit)
    rest = (1 - target) * p**config.gamma_rest * F.softplus(logit) * config.rest_weight
    return ((lift + rest) * weight).mean()


def total_loss(outputs, auxiliary, y, share, clean, tilt, config: LossConfig) -> tuple[Tensor, dict[str, Tensor]]:
    class_logits, embedding, activity = outputs
    lifting = soft(share)
    named = y != UNKNOWN_EXERCISE
    safe = torch.where(named, y, 0)
    target = F.one_hot(safe, NUM_CLASSES).float() * lifting[:, None]
    target[:, NULL_INDEX] += 1 - lifting
    target = target * (1 - config.smoothing) + config.smoothing / NUM_CLASSES
    per_window = -(target * F.log_softmax(class_logits, dim=1)).sum(dim=1)
    counts = decidable(y, lifting, tilt)
    known = (named | (lifting == 0)).float() * counts

    # Mixed windows and those at the edge of a set are no example of any one movement.
    hard = torch.where(lifting == 0, NULL_INDEX, torch.where(clean & (lifting == 1) & (counts > 0.5), y, UNKNOWN_EXERCISE))
    fixed = torch.isin(y, torch.tensor(FIXED_HAND_INDEX, device=y.device)).float() * lifting
    parts = {
        "class": (per_window * known).sum() / known.sum().clamp_min(1),
        "contrastive": supervised_contrastive_loss(embedding, hard, config.temperature),
        "active": active_loss(activity[:, 0], lifting, counts, config),
        "fixed": F.binary_cross_entropy_with_logits(auxiliary.fixed_hand_logit[:, 0], fixed, weight=counts),
        "tilt": F.smooth_l1_loss(auxiliary.tilt[:, 0], torch.log2(1 + tilt / 5), beta=0.5),
    }
    loss = parts["class"] + config.contrastive * parts["contrastive"] + config.active * parts["active"]
    return loss + config.fixed_hand * parts["fixed"] + config.tilt * parts["tilt"], parts


# MARK: Validation


@torch.no_grad()
def outputs_of(model: torch.nn.Module, x: np.ndarray, batch: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities and activity for `[N, 9, CONTEXT]` windows."""
    model.eval()
    device = next(model.parameters()).device
    probabilities, activity = [], []
    for i in range(0, len(x), batch):
        part = torch.from_numpy(x[i : i + batch, :, MARGIN : MARGIN + WINDOW].copy()).to(device)
        out = model(part)
        probabilities.append(out.class_logits.softmax(1).cpu())
        activity.append(out.active_prob[:, 0].cpu())
    return torch.cat(probabilities).numpy(), torch.cat(activity).numpy()


def validate(model: torch.nn.Module, val: Corpus) -> dict[str, float]:
    """What the benchmark will care about, window by window and without the detector."""
    probability, activity = outputs_of(model, val.x)
    label, result = val.label, {}
    clear_rest, clear_lift = val.lifting == 0, val.lifting == 1
    for source in np.unique(val.source):
        mine = val.source == source
        lifts = mine & (label > 0)
        if lifts.any():
            truth = label[lifts]
            result[f"{source}_f1"] = float(
                f1_score(truth, probability[lifts][:, 1:].argmax(1) + 1, labels=np.unique(truth), average="macro", zero_division=0)
            )
            sets, member = np.unique(val.set_id[lifts], return_inverse=True)
            pooled = np.zeros((len(sets), NUM_CLASSES))
            np.add.at(pooled, member, probability[lifts] * activity[lifts, None])
            set_truth = np.zeros(len(sets), int)
            set_truth[member] = truth
            right = pooled[:, 1:].argmax(1) + 1 == set_truth
            result[f"{source}_top1"] = float(np.mean([right[set_truth == c].mean() for c in np.unique(set_truth)]))
            result[f"{source}_recall"] = float((activity[mine & clear_lift] >= 0.5).mean())
        result[f"{source}_alarm"] = float((activity[mine & clear_rest] >= 0.5).mean())
    ours = (val.source == "vgym") | (val.source == "recofit")
    decided = ours & (clear_rest | clear_lift)
    result["auroc"] = float(roc_auc_score(clear_lift[decided], activity[decided]))
    for kind in ("swaying-dead-hang", "shifting-plank", "dead-hang", "dip-support-hold", "loaded-hold"):
        result[f"{kind}>.18"] = float((activity[(val.kind == kind) & clear_rest] >= 0.18).mean())
    for slug in FIXED_HAND:
        rows = clear_lift & (val.y == index_of(slug)) & (val.source == "vgym")
        result[f"{slug}_recall"] = float((activity[rows] >= 0.5).mean())
    # Names, then finding sets, then leaving people alone, each worth about what the composite gives them.
    names = 0.25 * result["recofit_top1"] + 0.15 * result["recofit_f1"] + 0.35 * result["vgym_top1"]
    finds = 0.4 * result["recofit_recall"] + 0.15 * np.mean([result[f"{s}_recall"] for s in (*FIXED_HAND, "vgym")])
    alarms = np.mean([result[f"{s}_alarm"] for s in ("recofit", "wisdm", "realdisp", "vgym")])
    result["selection"] = float(names + finds - 1.0 * alarms - 0.1 * result["swaying-dead-hang>.18"])
    return result


# MARK: Hard windows


def hardness_of(model: torch.nn.Module, data: Corpus, strength: float) -> np.ndarray:
    """1 for windows the model has right, up to 1 + `strength` for the ones it is surest about and wrong."""
    probability, activity = outputs_of(model, data.x)
    label = data.label
    wrong_activity = np.where(data.lifting >= 0.7, 1 - activity, np.where(data.lifting <= 0.3, activity, 0))
    named = label > 0
    missed = np.zeros(len(data))
    missed[named] = 1 - probability[named, label[named]]
    # Rest inside a labelled set looks like the hardest window of all and is only a label that is too wide.
    paused = (data.source == "recofit") & (data.lifting >= 0.7) & (activity < 0.1)
    hard = np.maximum(np.sqrt(wrong_activity), missed)
    hard[paused] = 0
    # RecoFit's rest is full of warm-up reps that nobody labelled. Mining it taught the second version to miss lifts.
    hard[(data.source == "recofit") & (label == NULL_INDEX)] = 0
    return 1 + strength * hard


def hard_rest(model: torch.nn.Module, most: int, seed: int) -> Corpus:
    """The null windows of training people that look most like lifting, from every second of their recordings.

    RecoFit is left out, for the reason given in `hardness_of`.
    """
    found = []

    def keep(recordings: Sequence[Recording], kinds: Sequence[str] | None, name: str, quota: int) -> None:
        parts, offset = [], 0
        for i in range(0, len(recordings), 400):
            chunk = recordings[i : i + 400]
            windows = cut(chunk, kinds[i : i + 400] if kinds else None, np.random.default_rng(seed), None, None)
            _, activity = outputs_of(model, windows.x)
            rows = np.flatnonzero((windows.lifting == 0) & (activity >= 0.1))
            part = windows.take(rows)
            part.set_id = part.set_id + offset
            offset += len(chunk)
            parts.append((part, activity[rows]))
        activity = np.concatenate([a for _, a in parts])
        best = np.sort(np.argsort(-activity)[:quota])
        found.append(Corpus.concat([p for p, _ in parts]).take(best))
        print(f"  {name}: {len(activity)} null windows above 0.1, {(activity >= 0.5).sum()} above 0.5, kept {len(best)}", flush=True)

    recordings = [r for r in load_all_extra_real(PUBLIC, split="train") if not r.active.any()]
    keep(recordings, None, "WISDM and RealDISP", most // 2)
    recordings, kinds = vgym_recordings("train")
    rest = [i for i, r in enumerate(recordings) if not r.active.any()]
    keep([recordings[i] for i in rest], [kinds[i] for i in rest], "Virtual Gym", most // 2)
    return Corpus.concat(found)


# MARK: Training


class Average:
    """Exponential moving average of the weights, which is the model that gets kept."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay, self.steps = decay, 0
        self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.steps += 1
        decay = min(self.decay, (1 + self.steps) / (10 + self.steps))
        mine, theirs = [], []
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                mine.append(self.state[k])
                theirs.append(v)
            else:
                self.state[k].copy_(v)
        torch._foreach_lerp_(mine, theirs, 1 - decay)


def on_device(data: Corpus, device: str) -> dict[str, Tensor]:
    """Moves what training needs to the GPU, and lets go of the signals on this side."""
    roll = np.where(data.source == "recofit", RECOFIT_ROLL_DEG, AugmentConfig().roll_deg).astype(np.float32)
    # Holds over a planted hand, whose sway may be scaled.
    holds = np.isin(data.kind, ("swaying-dead-hang", "dead-hang", "plank", "shifting-plank", "dip-support-hold"))
    x, data.x = torch.from_numpy(data.x).to(device), data.x[:0].copy()
    return {
        "x": x,
        "y": torch.from_numpy(data.y).to(device),
        "lifting": torch.from_numpy(data.lifting).to(device),
        "roll": torch.from_numpy(roll).to(device),
        "holds": torch.from_numpy(holds & (data.lifting == 0)).to(device),
        "smooth": torch.from_numpy(data.source == "wisdm").to(device),
    }


def train(args: argparse.Namespace) -> None:
    device = args.device or default_device()
    torch.manual_seed(args.torch_seed)
    rng = np.random.default_rng([SEED, args.torch_seed])
    started = time.monotonic()
    fixed, val = fixed_corpus(args.lifters, args.cache)
    val = Corpus.concat([val, vgym_corpus("val", SEED, 5)])
    data = Corpus.concat([fixed, vgym_corpus("train", args.torch_seed, args.vgym_windows)])
    check_people(data, val)
    counts = {str(s): int((data.source == s).sum()) for s in np.unique(data.source)}
    print(f"{time.monotonic() - started:.0f} s. Training windows {counts}, {data.x.nbytes / 1e9:.2f} GB", flush=True)

    teacher = None
    if args.init:
        teacher, checkpoint = load_checkpoint(args.init)
        kwargs = checkpoint["arch_kwargs"]
    else:
        weights = sampling_weights(data)
        sample = data.x[np.sort(rng.choice(len(data), 20_000, p=weights))][:, :, MARGIN : MARGIN + WINDOW]
        kwargs = {"mean": sample.mean(axis=(0, 2)).tolist(), "std": sample.std(axis=(0, 2)).tolist()}
    model = build_architecture(ARCH, **kwargs).to(device)
    if teacher is not None and not args.scratch:
        model.load_state_dict(teacher.state_dict())
    print(f"{parameter_count(model):,} parameters on {device}", flush=True)

    config = LossConfig(**json.loads(args.loss))
    noise = AugmentConfig(gravity_noise=0.002, accel_noise=0.02, gyro_noise=0.025, roll_deg=14, tilt_deg=7)
    best, best_state, best_result = -math.inf, None, {}

    with mps_training_lock("b1-res2tcn"):
        started = time.monotonic()
        extra = None
        if args.mine:
            teacher = teacher.to(device)
            print("Looking for hard rest among the training people", flush=True)
            extra = hard_rest(teacher, args.mine_most, args.torch_seed)
            base = data
            data = Corpus.concat([base, extra])
            check_people(data, val)
            del base
        hardness = hardness_of(teacher, data, args.hardness) if args.mine else None
        weights = sampling_weights(data, hardness)
        gpu = on_device(data, device)
        cumulative = np.cumsum(weights)
        gc.collect()

        no_decay = [p for p in model.parameters() if p.ndim <= 1]
        decay = [p for p in model.parameters() if p.ndim > 1]
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr
        )
        warmup = max(1, int(args.warmup * args.steps))

        def rate(step: int) -> float:
            if step < warmup:
                return 0.05 + 0.95 * step / warmup
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
        average = Average(model, args.ema)
        judge = build_architecture(ARCH, **kwargs).to(device)
        every, refresh = max(1, args.steps // args.evaluations), max(1, args.steps // max(1, args.draws))
        for step in range(1, args.steps + 1):
            if step > 1 and step % refresh == 1 and args.draws > 1:
                # Fresh windows of the same virtual lifters, without ever holding more of them at once.
                del gpu, data
                gc.collect()
                torch.mps.empty_cache() if device == "mps" else None
                parts = [fixed, vgym_corpus("train", args.torch_seed + step, args.vgym_windows)]
                data = Corpus.concat(parts + ([extra] if extra is not None else []))
                hardness = hardness_of(teacher, data, args.hardness) if args.mine else None
                cumulative = np.cumsum(sampling_weights(data, hardness))
                gpu = on_device(data, device)
            if step % 200 == 1 or step % refresh == 1:
                picks = np.searchsorted(cumulative, rng.random((200, args.batch)) * cumulative[-1]).clip(max=len(data) - 1)
                draws = torch.from_numpy(picks).to(device)
                at = 0
            rows, at = draws[at], at + 1

            model.train()
            with torch.no_grad():
                y, lifting = gpu["y"][rows], gpu["lifting"][rows]
                fixed_hand = torch.isin(y, torch.tensor(FIXED_HAND_INDEX, device=device)) & (lifting > 0.5)
                x = rescale_rocking(gpu["x"][rows], fixed_hand, gpu["holds"][rows])
                x = blur(x, (torch.rand(len(x), device=device) < 0.2) & ~gpu["smooth"][rows])
                x = augment(x, noise, gpu["roll"][rows])
                x, share, clean = mix(x, y, lifting, args.mixup, args.boundary)
                tilt = tilt_degrees(x)
                keep = time_mask(len(x), WINDOW, args.mask, 26, x.device)
            outputs, auxiliary = model.forward_with_aux(x, keep)
            loss, parts = total_loss(outputs, auxiliary, y, share, clean, tilt, config)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            average.update(model)

            if step == 50 or step % every == 0 or step == args.steps:
                losses = " ".join(f"{name} {value.item():.3f}" for name, value in parts.items())
                if step == 50:
                    print(f"step {step} {time.monotonic() - started:.0f}s {losses}", flush=True)
                    continue
                judge.load_state_dict(average.state)
                result = validate(judge, val)
                shown = " ".join(f"{k} {v:.3f}" for k, v in result.items())
                print(f"step {step} {time.monotonic() - started:.0f}s {losses}\n    {shown}", flush=True)
                if not math.isfinite(loss.item()):
                    raise SystemExit("The loss is no longer a number")
                if result["selection"] > best:
                    best, best_result = result["selection"], result | {"step": step}
                    best_state = {k: v.detach().cpu().clone() for k, v in average.state.items()}
        del gpu, judge, average, optimizer
        model.cpu().load_state_dict(best_state)

    model.eval()
    trained_on = {
        "lifters": args.lifters, "seed": SEED, "recofit": "data/public/recofit", "vgym": "data/virtual_gym",
        "extra_real": "data/public", "mmfit": None, "watch": None,
        "script": "hillclimb/train_b1_res2tcn.py", "options": {k: str(v) for k, v in vars(args).items()},
    }
    save_checkpoint(args.out, model, trained_on, best_result, arch=ARCH, arch_kwargs=kwargs)
    print(f"Kept step {best_result['step']} with {best:.4f}. Saved {args.out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="start from this checkpoint, and mine with it")
    parser.add_argument("--scratch", action="store_true", help="use --init for mining only and start with new weights")
    parser.add_argument("--mine", action="store_true", help="draw the training windows --init gets wrong more often")
    parser.add_argument("--mine-most", type=int, default=30_000)
    parser.add_argument("--hardness", type=float, default=3.0)
    parser.add_argument("--lifters", type=int, default=300, help="simulated lifters")
    parser.add_argument("--vgym-windows", type=int, default=6, help="windows from each Virtual Gym recording at a time")
    parser.add_argument("--draws", type=int, default=4, help="how often to cut the Virtual Gym anew")
    parser.add_argument("--steps", type=int, default=7000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--warmup", type=float, default=0.08)
    parser.add_argument("--weight-decay", type=float, default=0.03)
    parser.add_argument("--ema", type=float, default=0.997)
    parser.add_argument("--mixup", type=float, default=0.15)
    parser.add_argument("--boundary", type=float, default=0.12)
    parser.add_argument("--mask", type=float, default=0.3)
    parser.add_argument("--loss", default="{}", help="changes to LossConfig as JSON")
    parser.add_argument("--evaluations", type=int, default=10)
    parser.add_argument("--torch-seed", type=int, default=0, help="weights and sampling. People always split by seed 0")
    parser.add_argument("--cache", type=Path, help="folder that keeps the cut windows between runs")
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.mine and not args.init:
        parser.error("--mine needs --init")
    train(args)


if __name__ == "__main__":
    main()
