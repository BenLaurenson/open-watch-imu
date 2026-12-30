"""Trains the Conv-Conformer on virtual lifters, RecoFit, WISDM, RealDISP and the analytical simulator.

    uv run python hillclimb/train_b2_conformer.py cache                    # once, no GPU
    uv run python hillclimb/train_b2_conformer.py train --out hillclimb/candidates/b2_conformer_v1.pt
    uv run python hillclimb/train_b2_conformer.py average A.pt B.pt --share 0.65 --out C.pt
    uv run python hillclimb/train_b2_conformer.py calibrate --checkpoint C.pt --out D.pt --activity-shift -0.3

Never reads MM-Fit or a test stream. RecoFit is divided with seed 0 by the function train.py uses, WISDM, RealDISP and
the Virtual Gym come divided already, and nothing here trains on the generators behind `strict` or `benchmark.py`.

Whole recordings stay on the GPU as 16-bit floats and every batch cuts fresh windows out of them, which takes less
memory than storing windows and never shows the same one twice.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import Tensor
from torch.nn import functional as F

from gpu_lock import mps_training_lock
from kinetix_ml.architectures import build_architecture
from kinetix_ml.datasets import (
    CONTEXT,
    MARGIN,
    RECOFIT_ROLL_DEG,
    SAMPLE_RATE,
    STANDARD_GRAVITY,
    WINDOW,
    AugmentConfig,
    Recording,
    load_recofit,
    rotate_channels,
    rotation_matrices,
    tempo_warp,
)
from kinetix_ml.labels import CLASS_LABELS, ML_ROOT, NULL_INDEX, NUM_CLASSES, UNKNOWN_EXERCISE, index_of
from kinetix_ml.model import parameter_count
from kinetix_ml.train import CLASS_WEIGHT, default_device, load_checkpoint, save_checkpoint

ARCH = "conv_conformer"
PUBLIC = ML_ROOT / "data/public"
VIRTUAL_GYM = ML_ROOT / "data/virtual_gym"
CACHE = Path("/tmp/b2-conformer")
LIFTERS, SEED = 300, 0
FRACTIONS = {"synthetic": (0.8, 0.1, 0.1), "recofit": (0.7, 0.15, 0.15)}
TRAINED_ON = {
    "lifters": LIFTERS,
    "seed": SEED,
    "recofit": "data/public/recofit",
    "mmfit": None,
    "watch": None,
    "vgym": "data/virtual_gym",
    "extra_real": "data/public",
}

# The last one is for private use only. Nothing but `train_phaseg.py` loads it.
SOURCES = ("synthetic", "vgym", "recofit", "wisdm", "realdisp", "bigthree100")
HOP = 25
JITTER = 12
MINE_EVERY = 3  # windows scored when looking for hard ones

# How often each kind of window is drawn. Within a kind, every source has its own share.
NULL_SHARE, UNKNOWN_SHARE = 0.32, 0.10
NULL_SOURCES = {"synthetic": 0.15, "vgym": 0.24, "recofit": 0.29, "wisdm": 0.20, "realdisp": 0.12}
UNKNOWN_SOURCES = {"recofit": 0.75, "realdisp": 0.25}
LIFT_SOURCES = {"synthetic": 1.0, "vgym": 1.8, "recofit": 2.2}
# Wide push-ups and dips can look the same, and people do far more push-ups, so those get the benefit of the doubt.
CLASS_SHARE = CLASS_WEIGHT | {index_of("push-up"): 4.5, index_of("pull-up"): 2.5, index_of("tricep-dip"): 1.2}

# Lifts that look alike on the wrist. The contrastive loss pushes these apart harder.
FAMILIES = (
    ("barbell-bench-press", "barbell-incline-bench-press", "dumbbell-bench-press", "dumbbell-fly",
     "barbell-overhead-press", "dumbbell-shoulder-press"),
    ("dumbbell-lateral-raise", "dumbbell-front-raise", "dumbbell-rear-delt-fly"),
    ("barbell-bicep-curl", "dumbbell-bicep-curl", "dumbbell-hammer-curl", "cable-rope-tricep-pushdown"),
    ("push-up", "tricep-dip"),
    ("barbell-bent-over-row", "dumbbell-single-arm-row", "seated-cable-row", "cable-face-pull"),
    ("pull-up", "lat-pulldown", "barbell-overhead-press", "dumbbell-shoulder-press"),
    ("dumbbell-tricep-kickback", "dumbbell-overhead-tricep-extension", "ez-bar-skull-crusher"),
    ("barbell-back-squat", "dumbbell-goblet-squat"),
    ("barbell-deadlift", "barbell-romanian-deadlift", "dumbbell-lunge", "barbell-shrug"),
)  # fmt: skip
FIXED_HAND = tuple(index_of(s) for s in ("push-up", "pull-up", "tricep-dip"))


# MARK: Recordings


@dataclass
class Bank:
    """Recordings end to end, and every window that may be cut from them."""

    signal: np.ndarray  # [T, 9] float16
    cum_active: np.ndarray  # [T + 1] samples of lifting before each sample
    start: np.ndarray  # [N] first sample of each window
    low: np.ndarray  # [N] first and last + 1 sample of its recording
    high: np.ndarray
    label: np.ndarray  # [N] what its recording lifts, NULL_INDEX if nothing
    source: np.ndarray  # [N] index into SOURCES
    recording: np.ndarray  # [N]
    group: np.ndarray  # [recordings] str

    def __len__(self) -> int:
        return len(self.start)

    @property
    def lifting(self) -> np.ndarray:
        """Share of each window that is lifting."""
        return (self.cum_active[self.start + WINDOW] - self.cum_active[self.start]) / WINDOW

    @property
    def y(self) -> np.ndarray:
        return np.where(self.lifting >= 0.5, self.label, NULL_INDEX)


def bank_of(recordings: list[Recording]) -> Bank:
    recordings = [r for r in recordings if len(r.channels) >= WINDOW]
    counts = np.array([len(r.channels) for r in recordings])
    offsets = np.concatenate([[0], np.cumsum(counts)])
    signal = np.empty((offsets[-1], 9), np.float16)
    active = np.empty(offsets[-1], bool)
    labels = np.zeros(len(recordings), np.int64)
    for i, r in enumerate(recordings):
        span = slice(offsets[i], offsets[i + 1])
        signal[span], active[span] = r.channels, r.active
        lifted = np.unique(r.label[r.active])
        if len(lifted) > 1:
            raise ValueError(f"{r.group} does several exercises in one recording")
        labels[i] = lifted[0] if len(lifted) else NULL_INDEX
    starts = [np.arange(a, b - WINDOW + 1, HOP) for a, b in zip(offsets, offsets[1:], strict=False)]
    number = np.repeat(np.arange(len(recordings)), [len(s) for s in starts])
    return Bank(
        signal,
        np.concatenate([[0], np.cumsum(active, dtype=np.int32)]).astype(np.int32),
        np.concatenate(starts),
        offsets[:-1][number],
        offsets[1:][number],
        labels[number],
        np.array([SOURCES.index(r.source) for r in recordings])[number],
        number,
        np.array([r.group for r in recordings]),
    )


def people_of(recordings: list[Recording], source: str) -> dict[str, set[str]]:
    """The people of each split, exactly as `train.build_splits` divides them."""
    from prepare_streams import split_people

    people = sorted({r.group for r in recordings if len(r.channels) >= WINDOW})
    return dict(zip(("train", "val", "test"), split_people(people, FRACTIONS[source], SEED), strict=True))


def build_cache() -> None:
    from kinetix_ml.real_datasets import load_all_extra_real
    from kinetix_ml.synthetic_bootstrap import simulate_recordings
    from kinetix_ml.virtual_gym import load_virtual_gym_recordings

    CACHE.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    parts: dict[str, list[Recording]] = {"train": [], "val": []}
    for source, recordings in (
        ("synthetic", simulate_recordings(LIFTERS, SEED)),
        ("recofit", load_recofit(PUBLIC / "recofit")),
    ):
        people = people_of(recordings, source)
        if people["train"] & (people["val"] | people["test"]):
            raise ValueError(f"{source} people are in two splits")
        for split in parts:
            parts[split] += [r for r in recordings if r.group in people[split]]
        print(f"{source}: {({k: len(v) for k, v in people.items()})} people, {time.monotonic() - began:.0f} s", flush=True)
    for split, recordings in parts.items():
        recordings += load_all_extra_real(PUBLIC, split=split)
        recordings += load_virtual_gym_recordings(VIRTUAL_GYM, split=split)
        bank = bank_of(recordings)
        np.savez(CACHE / f"{split}.npz", **vars(bank))
        kinds = {s: int((bank.source == i).sum()) for i, s in enumerate(SOURCES)}
        print(f"{split}: {len(recordings)} recordings, {len(bank.signal) / 9e4 * 0.5:.1f} h, windows {kinds}, "
              f"{time.monotonic() - began:.0f} s", flush=True)  # fmt: skip


def load_bank(split: str) -> Bank:
    path = CACHE / f"{split}.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run `train_b2_conformer.py cache` first.")
    with np.load(path) as f:
        return Bank(**{k: f[k] for k in f.files})


class Cutter:
    """Cuts windows out of a bank on the GPU."""

    def __init__(self, bank: Bank, device: str) -> None:
        self.bank, self.device = bank, device
        self.signal = torch.from_numpy(bank.signal).to(device)
        self.reach = torch.arange(CONTEXT, device=device) - MARGIN

    def __call__(self, start: np.ndarray, row: np.ndarray, context: bool = True) -> Tensor:
        """`[B, 9, 168]` around each start, or only the `[B, 9, 128]` the watch would see."""
        at = torch.from_numpy(start).to(self.device)[:, None]
        reach = self.reach if context else self.reach[MARGIN : MARGIN + WINDOW]
        low = torch.from_numpy(self.bank.low[row]).to(self.device)[:, None]
        high = torch.from_numpy(self.bank.high[row] - 1).to(self.device)[:, None]
        index = torch.minimum(torch.maximum(at + reach, low), high)
        return self.signal[index.reshape(-1)].view(len(row), -1, 9).transpose(1, 2).float()


# MARK: Drawing


def drawing_weights(bank: Bank, emphasis: np.ndarray | None = None) -> np.ndarray:
    """`emphasis` moves the draws within a class and source to its harder windows. The shares stay the same."""
    y, weights = bank.y, np.zeros(len(bank))
    emphasis = np.ones(len(bank)) if emphasis is None else emphasis

    def fill(label: int, share: float, by_source: dict[str, float]) -> None:
        rows = {s: (y == label) & (bank.source == SOURCES.index(s)) for s in by_source}
        rows = {s: r for s, r in rows.items() if r.any()}
        total = sum(by_source[s] for s in rows)
        for s, r in rows.items():
            weights[r] = share * by_source[s] / total * emphasis[r] / emphasis[r].sum()

    fill(NULL_INDEX, NULL_SHARE, NULL_SOURCES)
    fill(UNKNOWN_EXERCISE, UNKNOWN_SHARE, UNKNOWN_SOURCES)
    parts = {c: CLASS_SHARE.get(c, 1.0) for c in range(1, NUM_CLASSES)}
    for label, part in parts.items():
        fill(label, (1 - NULL_SHARE - UNKNOWN_SHARE) * part / sum(parts.values()), LIFT_SOURCES)
    return weights / weights.sum()


class Drawer:
    def __init__(self, bank: Bank, rng: np.random.Generator) -> None:
        self.bank, self.rng = bank, rng
        self.use(drawing_weights(bank))

    def use(self, weights: np.ndarray) -> None:
        self.edges = np.cumsum(weights)
        self.edges /= self.edges[-1]

    def __call__(self, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Rows, starts, classes and the share of each window that is lifting."""
        b = self.bank
        row = np.searchsorted(self.edges, self.rng.random(count), side="right").clip(0, len(b) - 1)
        start = b.start[row] + self.rng.integers(-JITTER, JITTER + 1, count)
        start = np.clip(start, b.low[row], b.high[row] - WINDOW)
        lifting = (b.cum_active[start + WINDOW] - b.cum_active[start]) / WINDOW
        return row, start, np.where(lifting >= 0.5, b.label[row], NULL_INDEX), lifting.astype(np.float32)


# MARK: Augmentation


def move_watch(x: Tensor, metres: Tensor) -> Tensor:
    """The same motion with the watch `metres` closer to the hand. The forearm is rigid, so only acceleration changes."""
    w = F.avg_pool1d(F.pad(x[:, 3:6], (2, 2), mode="replicate"), 5, 1)
    turn = (w[:, :, 2:] - w[:, :, :-2]) * (SAMPLE_RATE / 2)
    turn = torch.cat([turn[:, :, :1], turn, turn[:, :, -1:]], dim=2)
    wx, wy, wz = w.unbind(1)
    # turn x r + w x (w x r) for r along +X
    shift = torch.stack([-(wy**2 + wz**2), turn[:, 2] + wx * wy, -turn[:, 1] + wx * wz], dim=1)
    moved = x[:, 0:3] - shift * metres[:, None, None] / STANDARD_GRAVITY
    return torch.cat([moved, x[:, 3:]], dim=1)


def shrink(x: Tensor, factor: Tensor) -> Tensor:
    """The same reps with a smaller tilt, for a hand that stays put. Never below about 3.5 degrees."""
    gravity = x[:, 6:9]
    middle = gravity.mean(dim=2, keepdim=True)
    reach = (gravity.amax(dim=2) - gravity.amin(dim=2)).norm(dim=1)
    factor = torch.maximum(factor, (0.06 / reach.clamp_min(1e-3)).clamp(max=1))[:, None, None]
    gravity = middle + factor * (gravity - middle)
    gravity = gravity / gravity.norm(dim=1, keepdim=True).clamp_min(1e-3)
    return torch.cat([x[:, :6] * factor, gravity], dim=1)


def misjudge_gravity(x: Tensor, amount: Tensor) -> Tensor:
    """Another estimate of gravity for the same total acceleration.

    A fusion filter takes some of a slow acceleration for gravity. How much depends on the watch, and differs between
    Core Motion, the filter in `split_gravity` and the simulators.
    """
    slow = F.avg_pool1d(F.pad(x[:, 0:3], (25, 25), mode="replicate"), 51, 1)
    total = x[:, 0:3] + x[:, 6:9]
    gravity = x[:, 6:9] + amount[:, None, None] * slow
    gravity = gravity / gravity.norm(dim=1, keepdim=True).clamp_min(1e-3)
    return torch.cat([total - gravity, x[:, 3:6], gravity], dim=1)


def hide_time(x: Tensor, chance: float, longest: int = 40) -> Tensor:
    """Freezes a stretch: no acceleration, no rotation, and gravity as it was when the stretch began."""
    b, device = len(x), x.device
    length = (torch.rand(b, device=device) * (longest - 8) + 8) * (torch.rand(b, device=device) < chance)
    first = (torch.rand(b, device=device) * (WINDOW - length)).long()
    place = torch.arange(WINDOW, device=device)[None]
    hidden = ((place >= first[:, None]) & (place < first[:, None] + length[:, None]))[:, None]
    held = x[:, 6:9].gather(2, first[:, None, None].expand(-1, 3, 1))
    return torch.cat([x[:, :6] * ~hidden, torch.where(hidden, held, x[:, 6:9])], dim=1)


def mix(x: Tensor, y: Tensor, within: float, background: float) -> Tensor:
    """Blends some windows with another one of the same class, and lays some daily motion faintly over some lifts."""
    b, device = len(x), x.device
    order = torch.argsort(y.float() * 10 + torch.rand(b, device=device))
    follower = order.roll(-1)
    partner = torch.empty_like(order)
    partner[order] = torch.where(y[follower] == y[order], follower, order)
    share = 0.35 * torch.rand(b, device=device) * (torch.rand(b, device=device) < within)
    share = (share * (y > NULL_INDEX))[:, None, None]
    x = (1 - share) * x + share * x[partner]
    gravity = x[:, 6:9]
    x = torch.cat([x[:, :6], gravity / gravity.norm(dim=1, keepdim=True).clamp_min(1e-3)], dim=1)

    # Any other window will do as a background, once scaled down to a wobble.
    other = x[torch.randperm(b, device=device), :6]
    quiet = 0.2 * torch.rand(b, device=device) * (torch.rand(b, device=device) < background) * (y > NULL_INDEX)
    return torch.cat([x[:, :6] + quiet[:, None, None] * other, x[:, 6:9]], dim=1)


def alter(x: Tensor, y: Tensor, roll_deg: Tensor, args: argparse.Namespace) -> Tensor:
    """`[B, 9, 168]` recorded to `[B, 9, 128]` as somebody else's watch might have seen it."""
    config = AugmentConfig()
    b, device = len(x), x.device

    def uniform(low: float, high: float) -> Tensor:
        return torch.rand(b, device=device) * (high - low) + low

    x = tempo_warp(x, uniform(args.slowest, 1.28))
    tilt = torch.where(roll_deg > config.roll_deg, args.recofit_tilt, args.tilt)
    fixed = torch.zeros(b, dtype=torch.bool, device=device)
    for label in FIXED_HAND:
        fixed |= y == label
    x = torch.where((fixed & (uniform(0, 1) < args.shrink))[:, None, None], shrink(x, uniform(args.smallest, 1)), x)
    x = move_watch(x, torch.randn(b, device=device).clamp(-2, 2) * args.move)
    x = misjudge_gravity(x, uniform(-0.25, 0.5) * (uniform(0, 1) < args.misjudge))
    spread = torch.stack([roll_deg, *[tilt] * 2], dim=1)
    x = rotate_channels(x, rotation_matrices(torch.randn(b, 3, device=device) * spread * math.pi / 180))
    ones = torch.ones(b, device=device)
    size = [uniform(*config.amplitude)] * 3 + [uniform(*config.amplitude)] * 3 + [ones] * 3
    x = x * torch.stack(size, 1)[:, :, None]
    x = hide_time(mix(x, y, args.mix, args.background), args.hide)
    sigma = [config.accel_noise] * 3 + [config.gyro_noise] * 3 + [config.gravity_noise] * 3
    noise = torch.randn_like(x) * torch.tensor(sigma, device=device)[None, :, None] * torch.rand(b, 1, 1, device=device)
    bias = torch.zeros(b, 9, 1, device=device)
    bias[:, 3:6] = torch.randn(b, 3, 1, device=device) * config.gyro_bias
    return x + noise + bias


# MARK: Loss


def likeness(device: str, weight: float) -> Tensor:
    """`[classes, classes]` weights of negative pairs."""
    table = torch.ones(NUM_CLASSES, NUM_CLASSES)
    for family in FAMILIES:
        members = [index_of(s) for s in family]
        for a in members:
            for b in members:
                if a != b:
                    table[a, b] = weight
    return table.to(device)


def contrastive(embedding: Tensor, y: Tensor, table: Tensor, temperature: float) -> Tensor:
    """Supervised contrastive loss in which lifts of one family count more as negatives. Null only pushes."""
    known = (y != UNKNOWN_EXERCISE).float()
    labels = y.clamp_min(0)
    itself = torch.eye(len(y), device=y.device)
    usable = known[None] * (1 - itself)
    similarity = embedding @ embedding.T / temperature + (table[labels][:, labels] * usable).clamp_min(1e-12).log()
    log_probability = similarity - similarity.logsumexp(dim=1, keepdim=True)
    positive = (labels[:, None] == labels[None]).float() * usable * ((y > NULL_INDEX).float())[:, None]
    count = positive.sum(dim=1)
    per_anchor = -(log_probability * positive).sum(dim=1) / count.clamp_min(1)
    return per_anchor.sum() / (count > 0).sum().clamp_min(1)


def losses(model, teachers, x: Tensor, y: Tensor, lifting: Tensor, table: Tensor, args) -> dict[str, Tensor]:
    # Half in and half out of a set, a window has no clear answer.
    clear = 0.25 + 0.75 * ((lifting <= 0.3) | (lifting >= 0.7)).float()
    unknown = y == UNKNOWN_EXERCISE
    known = (~unknown).float()
    labels = y.clamp_min(0)
    truth = F.one_hot(labels, NUM_CLASSES).float()
    target = ((lifting - 0.3) / 0.4).clamp(0, 1)
    weight, settled = clear * known, y
    # The first models never learned a name for these and called half of them null, so they are no guide here.
    trust = torch.where(unknown, 0.0, args.trust)
    if teachers and args.match:
        # On its own training windows a teacher is certain, and certainty teaches little. On blends of two windows that
        # nobody ever recorded it has to weigh one against the other, and there its opinion is the only truth.
        partner = torch.randperm(len(x), device=x.device)
        matched = (torch.rand(len(x), device=x.device) < args.match) & ~unknown & ~unknown[partner]
        share = (0.5 * torch.rand(len(x), device=x.device) * matched)[:, None, None]
        x = torch.lerp(x, x[partner], share)
        x = torch.cat([x[:, :6], x[:, 6:9] / x[:, 6:9].norm(dim=1, keepdim=True).clamp_min(1e-3)], dim=1)
        trust = torch.where(matched, 1.0, trust)
        weight = torch.where(matched, 1.0, weight)
        settled = torch.where(matched, UNKNOWN_EXERCISE, settled)
    if teachers:
        # What the earlier models agree on for this very window, together with its label.
        with torch.no_grad():
            seen = [t(x) for t in teachers]
            named = torch.stack([o.class_logits.softmax(dim=1) for o in seen]).mean(dim=0)
            believed = torch.stack([o.active_prob[:, 0] for o in seen]).mean(dim=0)
        truth = torch.lerp(truth, named, trust[:, None])
        target = torch.lerp(target, believed, trust)
    blend = None
    if args.blend:
        share = 0.5 * torch.rand(len(x), device=x.device) * (torch.rand(len(x), device=x.device) < args.blend)
        partner = torch.randperm(len(x), device=x.device)
        blend = (partner, share)
        truth = torch.lerp(truth, truth[partner], share[:, None])
        target = torch.lerp(target, target[partner], share)
        weight = torch.lerp(weight, weight[partner], share)
        settled = torch.where(share > 0.1, UNKNOWN_EXERCISE, settled)
    class_logits, embedding, activity, _ = model.heads(x, blend)
    truth = truth * (1 - args.smoothing) + args.smoothing / NUM_CLASSES
    margin = truth * (args.margin * model.classifier.log_scale.exp())
    entropy = -(truth * (class_logits - margin).log_softmax(dim=1)).sum(dim=1)
    # Exercise without a class of its own has no right name, but "null" is a wrong one. The detector only reports a
    # short or uneven set when the model is sure that it is not null.
    nameless = -torch.log1p(-class_logits.softmax(dim=1)[:, NULL_INDEX].clamp(max=1 - 1e-4)) * clear * unknown
    binary = F.binary_cross_entropy_with_logits(activity[:, 0], target, reduction="none")
    miss = (torch.sigmoid(activity[:, 0]) - target).abs().detach()
    focal = (0.5 + miss) ** args.focal * torch.where(target < 0.5, args.null_weight, 1.0)
    return {
        "class": (entropy * weight).sum() / weight.sum(),
        "nameless": nameless.sum() / unknown.sum().clamp_min(1),
        "contrastive": contrastive(embedding.float(), settled, table, args.temperature),
        "active": (binary * focal).mean(),
    }


# MARK: Validation


@torch.no_grad()
def predict(model, cutter: Cutter, rows: np.ndarray, batch: int = 4096) -> dict[str, np.ndarray]:
    was_training = model.training
    model.eval()
    logits, active = [], []
    for i in range(0, len(rows), batch):
        r = rows[i : i + batch]
        out = model(cutter(cutter.bank.start[r], r, context=False))
        logits.append(out.class_logits.softmax(dim=1).cpu())
        active.append(out.active_prob[:, 0].cpu())
    model.train(was_training)
    return {"probability": torch.cat(logits).numpy(), "active": torch.cat(active).numpy()}


def pick_validation(bank: Bank, rng: np.random.Generator) -> np.ndarray:
    """All of the real people, a third of the virtual lifters."""
    synthetic = np.isin(bank.source, [SOURCES.index("synthetic"), SOURCES.index("vgym")])
    groups = np.unique(bank.group)
    kept = set(rng.choice([g for g in groups if g.startswith("vgym")], 20, replace=False).tolist())
    kept |= set([g for g in groups if g.startswith("synthetic")][:10])
    chosen = np.array([g in kept for g in bank.group])[bank.recording]
    return np.flatnonzero(~synthetic | chosen)


def judge(bank: Bank, rows: np.ndarray, found: dict[str, np.ndarray]) -> dict[str, float]:
    """Stand-ins for what the end-to-end run measures, by source."""
    y, source, recording = bank.y[rows], bank.source[rows], bank.recording[rows]
    active, probability = found["active"], found["probability"]
    result = {}
    # Two active windows in a row open a set on the watch.
    neighbours = recording[1:] == recording[:-1]
    opens = (active[1:] >= 0.5) & (active[:-1] >= 0.5) & neighbours
    opens = np.concatenate([[False], opens])
    fresh = opens & ~np.concatenate([[False], opens[:-1]])
    for i, name in enumerate(SOURCES):
        mine = source == i
        null = mine & (y == NULL_INDEX)
        result[f"{name}_null_active"] = float((active[null] >= 0.5).mean())
        result[f"{name}_opens_per_hour"] = float(fresh[null].sum() / (null.sum() * HOP / SAMPLE_RATE / 3600))
        lifts = mine & (y > NULL_INDEX)
        if not lifts.any():
            continue
        result[f"{name}_window_top1"] = float((probability[lifts].argmax(axis=1) == y[lifts]).mean())
        weight = probability[lifts] * active[lifts, None]
        weight[:, NULL_INDEX] = 0
        sets, member = np.unique(recording[lifts], return_inverse=True)
        pooled = np.zeros((len(sets), NUM_CLASSES))
        np.add.at(pooled, member, weight)
        truth = np.zeros(len(sets), int)
        truth[member] = y[lifts]
        right = pooled.argmax(axis=1) == truth
        result[f"{name}_set_top1"] = float(np.mean([right[truth == c].mean() for c in np.unique(truth)]))
        opened = np.zeros(len(sets), bool)
        np.logical_or.at(opened, member, opens[lifts])
        result[f"{name}_opened"] = float(np.mean([opened[truth == c].mean() for c in np.unique(truth)]))
        if name == "vgym":
            result["_vgym_classes"] = {CLASS_LABELS[c]: float(right[truth == c].mean()) for c in np.unique(truth)}
        if name == "recofit":
            result["_recofit_classes"] = {CLASS_LABELS[c]: float(right[truth == c].mean()) for c in np.unique(truth)}
    # Counts of sets jump by whole percents, so the checkpoint is picked by how likely the model finds the truth.
    mine = (source == SOURCES.index("recofit")) & ((bank.lifting[rows] < 0.05) | (bank.lifting[rows] > 0.95))
    lifts = mine & (y > NULL_INDEX)
    named = probability[lifts] * (np.arange(NUM_CLASSES) != NULL_INDEX)
    own = (named[np.arange(len(named)), y[lifts]] / named.sum(axis=1)).clip(1e-4)
    result["recofit_likelihood"] = float(np.mean([np.log(own[y[lifts] == c]).mean() for c in np.unique(y[lifts])]))
    result["recofit_auroc"] = float(roc_auc_score(y[mine] != NULL_INDEX, active[mine]))
    other = (y == UNKNOWN_EXERCISE) & mine
    result["recofit_unknown_active"] = float((active[other] >= 0.5).mean())
    result["recofit_unknown_null"] = float(probability[other, NULL_INDEX].mean())
    result["score"] = float(
        0.4 * math.exp(result["recofit_likelihood"]) + 0.3 * (10 * result["recofit_auroc"] - 9)
        + 0.3 * result["vgym_window_top1"]
    )  # fmt: skip
    return result


# MARK: Training


class Average:
    """Exponential moving average of the weights."""

    EVERY = 5  # steps, because copying costs as much as a tenth of a step

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.model, self.decay, self.steps = copy.deepcopy(model).eval(), decay, 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.steps += 1
        if self.steps % self.EVERY:
            return
        decay = min(self.decay, (1 + self.steps) / (10 + self.steps)) ** self.EVERY
        mine, theirs = self.model.state_dict(), model.state_dict()
        moving = [k for k, v in mine.items() if v.dtype.is_floating_point]
        torch._foreach_lerp_([mine[k] for k in moving], [theirs[k] for k in moving], 1 - decay)
        for k in mine.keys() - set(moving):
            mine[k].copy_(theirs[k])


def hardness(model, cutter: Cutter, rng: np.random.Generator, strength: float) -> np.ndarray:
    """Scores the training windows and returns how much more often to draw the ones the model gets wrong."""
    bank, rows = cutter.bank, np.arange(1, len(cutter.bank), MINE_EVERY)
    y, sources = bank.y[rows], bank.source[rows]
    found = predict(model, cutter, rows)
    labels = np.where(y == UNKNOWN_EXERCISE, 0, y)
    right = found["probability"][np.arange(len(rows)), labels]
    inactive = np.where(y == NULL_INDEX, found["active"], 1 - found["active"])
    wrong = np.where(y == UNKNOWN_EXERCISE, inactive, np.maximum(1 - right, inactive))
    # A window on the edge of a set is unclear, not hard, and labels are sometimes wrong, so there is a ceiling.
    lifting = bank.lifting[rows]
    wrong[(lifting > 0.05) & (lifting < 0.95)] = 0.3
    for i, name in enumerate(SOURCES):
        mine = sources == i
        null, lifts = mine & (y == NULL_INDEX), mine & (y > NULL_INDEX)
        text = f"  {name}: null windows taken for lifting {100 * (found['active'][null] >= 0.5).mean():.2f}%"
        if lifts.any():
            text += f", lifts misnamed {100 * (found['probability'][lifts].argmax(axis=1) != y[lifts]).mean():.1f}%"
        print(text, flush=True)
    # Neighbouring windows share four fifths of their samples, so they are about as hard.
    nearest = (np.arange(len(bank)) // MINE_EVERY).clip(max=len(rows) - 1)
    return 1 + strength * np.minimum(wrong, 0.9)[nearest]


def train(args: argparse.Namespace) -> None:
    device = default_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    bank, val_bank = load_bank("train"), load_bank("val")
    if set(bank.group) & set(val_bank.group):
        raise SystemExit("Somebody is in both training and validation")
    val_rows = pick_validation(val_bank, np.random.default_rng(1))
    kwargs = json.loads(args.arch)
    with mps_training_lock("b2-conformer"):
        cutter, val_cutter = Cutter(bank, device), Cutter(val_bank, device)
        drawer = Drawer(bank, rng)
        if args.init:
            model, checkpoint = load_checkpoint(args.init)
            kwargs = checkpoint["arch_kwargs"]
        else:
            row, start, *_ = drawer(20_000)
            sample = cutter(start, row, context=False)
            kwargs |= {
                "mean": [round(v, 5) for v in sample.mean(dim=(0, 2)).tolist()],
                "std": [round(v, 5) for v in sample.std(dim=(0, 2)).tolist()],
            }
            model = build_architecture(ARCH, **kwargs)
        model = model.to(device).train()
        for block in model.blocks:
            block.drop = args.drop
        average = Average(model, args.ema)
        teachers = [load_checkpoint(p)[0].to(device).eval().requires_grad_(False) for p in args.teachers]
        table = likeness(device, args.family_weight)
        plain = [p for p in model.parameters() if p.ndim < 2]
        decayed = [p for p in model.parameters() if p.ndim >= 2]
        groups = [{"params": decayed, "weight_decay": args.decay}, {"params": plain, "weight_decay": 0.0}]
        optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.98), fused=True)
        warmup = max(1, int(args.warmup * args.steps))

        def rate(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(args.steps - warmup, 1)))

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
        print(f"{parameter_count(model):,} parameters on {device}, {len(bank):,} training windows", flush=True)
        mine_at = {max(1, int(f * args.steps)) for f in args.mine}
        every, began, best = math.ceil(args.steps / args.evaluations), time.monotonic(), -1.0
        best_state, best_result, history = None, {}, []
        for step in range(1, args.steps + 1):
            row, start, y, lifting = drawer(args.batch)
            x = cutter(start, row)
            y, lifting = torch.from_numpy(y).to(device), torch.from_numpy(lifting).to(device)
            roll = np.where(bank.source[row] == SOURCES.index("recofit"), RECOFIT_ROLL_DEG, AugmentConfig().roll_deg)
            x = alter(x, y, torch.from_numpy(roll.astype(np.float32)).to(device), args)
            parts = losses(model, teachers, x, y, lifting, table, args)
            loss = parts["class"] + args.nameless * parts["nameless"] + args.contrastive * parts["contrastive"] + args.activity * parts["active"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            schedule.step()
            average.update(model)
            if step == 100:
                print(f"{(time.monotonic() - began) * 10:.0f} ms a step", flush=True)
            if step in mine_at:
                print(f"step {step}: mining, {time.monotonic() - began:.0f} s", flush=True)
                drawer.use(drawing_weights(bank, hardness(average.model, cutter, rng, args.hard)))
            if step % every == 0 or step == args.steps:
                result = judge(val_bank, val_rows, predict(average.model, val_cutter, val_rows))
                history.append({"step": step} | result)
                text = " ".join(f"{k} {v.item():.3f}" for k, v in parts.items())
                r = result
                print(
                    f"step {step:5d} {time.monotonic() - began:4.0f}s {text} | score {r['score']:.4f} "
                    f"likelihood {r['recofit_likelihood']:.4f} auroc {r['recofit_auroc']:.4f} "
                    f"unknown active {r['recofit_unknown_active']:.3f} null {r['recofit_unknown_null']:.3f} | "
                    f"top1 vgym {r['vgym_set_top1']:.3f} recofit {r['recofit_set_top1']:.3f} syn {r['synthetic_set_top1']:.3f} | "
                    f"opened vgym {r['vgym_opened']:.3f} recofit {r['recofit_opened']:.3f} syn {r['synthetic_opened']:.3f} | "
                    "opens/h " + " ".join(f"{s} {r[f'{s}_opens_per_hour']:.0f}" for s in SOURCES),
                    flush=True,
                )
                if r["score"] > best:
                    best, best_result = r["score"], {"step": step} | r
                    best_state = {k: v.detach().cpu().clone() for k, v in average.model.state_dict().items()}
        last = average.model.cpu()
        del cutter, val_cutter, model
    settings = json.loads(json.dumps({k: v for k, v in vars(args).items() if k != "run"}, default=str))
    validation = {"settings": settings, "history": history}
    save_checkpoint(args.out.with_stem(args.out.stem + "_last"), last, TRAINED_ON, validation, arch=ARCH, arch_kwargs=kwargs)
    last.load_state_dict(best_state)
    save_checkpoint(args.out, last, TRAINED_ON, validation | {"best": best_result}, arch=ARCH, arch_kwargs=kwargs)
    print(f"Saved {args.out}, from step {best_result['step']}")
    for name in ("_vgym_classes", "_recofit_classes"):
        worst = sorted(best_result[name].items(), key=lambda kv: kv[1])[:12]
        print(name, ", ".join(f"{k} {v:.2f}" for k, v in worst))


# MARK: Calibration


def calibrate(args: argparse.Namespace) -> None:
    """Moves the activity threshold and sharpens or softens the class probabilities, inside the weights."""
    model, checkpoint = load_checkpoint(args.checkpoint)
    with torch.no_grad():
        model.activity[-1].weight *= args.activity_scale
        model.activity[-1].bias *= args.activity_scale
        model.activity[-1].bias += args.activity_shift
        model.classifier.log_scale += math.log(args.sharpen)
        model.classifier.bias *= args.sharpen
        model.classifier.bias[NULL_INDEX] += args.null_shift
        for slug, shift in json.loads(args.class_shift).items():
            model.classifier.bias[index_of(slug)] += shift
    change = {
        k: getattr(args, k) for k in ("activity_shift", "activity_scale", "sharpen", "null_shift", "class_shift")
    }
    validation = checkpoint["validation"] | {"calibration": change | {"from": str(args.checkpoint)}}
    save_checkpoint(args.out, model, checkpoint["data"], validation, arch=ARCH, arch_kwargs=checkpoint["arch_kwargs"])
    print(f"Saved {args.out}: {change}")


def average(args: argparse.Namespace) -> None:
    """The mean of two checkpoints. Only for one that was trained further from the other: strangers do not average."""
    model, checkpoint = load_checkpoint(args.first)
    second = load_checkpoint(args.second)[0].state_dict()
    model.load_state_dict(
        {k: torch.lerp(v, second[k], args.share) if v.is_floating_point() else v for k, v in model.state_dict().items()}
    )
    validation = {"average_of": [str(args.first), str(args.second)], "share_of_second": args.share}
    save_checkpoint(args.out, model, checkpoint["data"], validation, arch=ARCH, arch_kwargs=checkpoint["arch_kwargs"])
    print(f"Saved {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("cache").set_defaults(run=lambda _: build_cache())
    t = commands.add_parser("train")
    t.set_defaults(run=train)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--init", type=Path, help="go on from this checkpoint")
    t.add_argument("--arch", default="{}", help="JSON arguments of the architecture")
    t.add_argument("--steps", type=int, default=7000)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--decay", type=float, default=0.05)
    t.add_argument("--warmup", type=float, default=0.06)
    t.add_argument("--ema", type=float, default=0.999)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--evaluations", type=int, default=5)
    t.add_argument("--contrastive", type=float, default=0.3)
    t.add_argument("--temperature", type=float, default=0.1)
    t.add_argument("--family-weight", type=float, default=2.0)
    t.add_argument("--nameless", type=float, default=0.3)
    t.add_argument("--activity", type=float, default=1.5)
    t.add_argument("--null-weight", type=float, default=1.0)
    t.add_argument("--focal", type=float, default=1.0)
    t.add_argument("--margin", type=float, default=0.08)
    t.add_argument("--smoothing", type=float, default=0.04)
    t.add_argument("--slowest", type=float, default=0.68)
    t.add_argument("--shrink", type=float, default=0.3)
    t.add_argument("--smallest", type=float, default=0.35, help="least share of its tilt that a rep may keep")
    t.add_argument("--tilt", type=float, default=7.0)
    t.add_argument("--recofit-tilt", type=float, default=10.0)
    t.add_argument("--blend", type=float, default=0.3, help="share of windows mixed with another after the stem")
    t.add_argument("--teachers", type=Path, nargs="*", default=[], help="checkpoints whose mean opinion to learn from")
    t.add_argument("--trust", type=float, default=0.5, help="weight of the teachers against the labels")
    t.add_argument("--match", type=float, default=0.0, help="share of windows blended for the teachers to judge alone")
    t.add_argument("--misjudge", type=float, default=0.5)
    t.add_argument("--drop", type=float, default=0.1)
    t.add_argument("--move", type=float, default=0.02)
    t.add_argument("--mix", type=float, default=0.15)
    t.add_argument("--background", type=float, default=0.15)
    t.add_argument("--hide", type=float, default=0.25)
    t.add_argument("--mine", type=float, nargs="*", default=[0.4, 0.65], help="when to look for hard windows")
    t.add_argument("--hard", type=float, default=4.0)
    c = commands.add_parser("calibrate")
    c.set_defaults(run=calibrate)
    c.add_argument("--checkpoint", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--activity-shift", type=float, default=0.0)
    c.add_argument("--activity-scale", type=float, default=1.0)
    c.add_argument("--sharpen", type=float, default=1.0)
    c.add_argument("--null-shift", type=float, default=0.0)
    c.add_argument("--class-shift", default="{}", help="JSON of exercise ids and what to add to their logits")
    a = commands.add_parser("average")
    a.set_defaults(run=average)
    a.add_argument("first", type=Path)
    a.add_argument("second", type=Path)
    a.add_argument("--share", type=float, default=0.5, help="weight of the second")
    a.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
