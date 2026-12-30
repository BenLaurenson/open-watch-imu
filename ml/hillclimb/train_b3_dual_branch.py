"""Trains the dual-branch network on the Virtual Gym, RecoFit, WISDM, RealDISP and the analytical simulator.

    uv run python hillclimb/train_b3_dual_branch.py prepare
    uv run python hillclimb/train_b3_dual_branch.py train --steps 6000 \\
        --mine hillclimb/candidates/b3_dual_branch_v1.pt --out hillclimb/candidates/b3_dual_branch_v2.pt
    uv run python hillclimb/train_b3_dual_branch.py train --steps 3500 --lr 1.5e-3 \\
        --init hillclimb/candidates/b3_dual_branch_v4.pt --mine hillclimb/candidates/b3_dual_branch_v4.pt ...

The candidate, v5, was trained from scratch as v2 and then fine-tuned three times, each time on what the last one got
wrong. The recipe below is v5's. Earlier rounds sampled and augmented differently, so running it from the start gives
a similar network and not the same one.

Only training people are ever trained on or mined, and only validation people are looked at. MM-Fit is not read, and
neither is any test split. RecoFit and the simulator are divided by `split_by_group` with seed 0, as in train.py.

Whole recordings are kept on the GPU and windows are cut out of them at random, so every window of the 400 hours can
come up, and none is stored twice.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from gpu_lock import mps_training_lock
from sklearn.metrics import f1_score, roc_auc_score
from torch import Tensor
from torch.nn import functional as F

from kinetix_ml.architectures import build_architecture
from kinetix_ml.datasets import (
    CONTEXT,
    MARGIN,
    RECOFIT_ROLL_DEG,
    SAMPLE_RATE,
    WINDOW,
    AugmentConfig,
    Recording,
    WindowSet,
    augment,
    load_recofit,
    split_by_group,
)
from kinetix_ml.labels import CLASS_LABELS, ML_ROOT, NULL_INDEX, NUM_CLASSES, UNKNOWN_EXERCISE, index_of
from kinetix_ml.train import default_device, load_checkpoint, save_checkpoint

ARCH = "dual_branch_tcn"
SEED = 0  # Divides RecoFit and the simulator. Any other seed would put held-out people into training.
LIFTERS = 300
PUBLIC, GYM = ML_ROOT / "data/public", ML_ROOT / "data/virtual_gym"
CACHE = Path("/tmp/kinetix-b3")
HOP = 6  # samples between the windows that can be drawn
SOURCES = ("synthetic", "vgym", "recofit", "wisdm", "realdisp")
# 740,000 weights, and a quarter quicker than the first round's defaults.
LEAN = {"lean": True, "micro": 80, "macro": (48, 88, 128), "branch": 144}

# MARK: Data


def split_recordings(recordings: list[Recording], fractions: tuple[float, float, float]) -> list[list[Recording]]:
    """Train, validation and test people, from the very function train.py uses."""
    people = sorted({r.group for r in recordings if len(r.channels) >= WINDOW})
    n = len(people)
    one_each = WindowSet(np.zeros((n, 1, 1)), np.zeros(n), np.zeros(n), np.array(people), np.array(people), np.arange(n))
    parts = [set(p.group.tolist()) for p in split_by_group(one_each, fractions, SEED)]
    return [[r for r in recordings if r.group in part] for part in parts]


def moves(channels: np.ndarray, at: np.ndarray, lifting: np.ndarray) -> np.ndarray:
    """False for windows labelled as lifting in which the arm hardly moves, compared with the rest of the set.

    RecoFit's labels run from picking up the weight to putting it down. A pause at either end teaches the model
    that holding still is lifting, which is just what a plank or a hang looks like.
    """
    motion = channels[:, 0:6] * np.array([5.0] * 3 + [1.0] * 3)  # 0.2 g counts like 1 rad/s
    total = np.concatenate([np.zeros((1, 6)), np.cumsum(motion, axis=0, dtype=np.float64)])
    squares = np.concatenate([[0.0], np.cumsum((motion.astype(np.float64) ** 2).sum(axis=1))])
    mean = (total[at + WINDOW] - total[at]) / WINDOW
    spread = np.sqrt(np.maximum((squares[at + WINDOW] - squares[at]) / WINDOW - (mean**2).sum(axis=1), 0))
    typical = np.median(spread[lifting]) if lifting.any() else 0.0
    return ~lifting | (spread >= 0.4 * typical)


def tilt_of(r: Recording) -> float:
    """Degrees that the forearm rocks along its main direction during a set."""
    if r.active.sum() < WINDOW:
        return 0.0
    gravity = r.channels[r.active, 6:9].astype(np.float64)
    away = gravity - gravity.mean(axis=0)
    main = np.linalg.eigh(away.T @ away)[1][:, -1]
    low, high = np.quantile(away @ main, (0.02, 0.98))
    return float(np.degrees(high - low))


# How far augmented and shallow sets still tilt the forearm. The gym's strictest sets start at 5.5 degrees, and so
# does the detector's rep counter. Bodies that sway on a bar reach 6, so there a set has to stand out a little more.
SMALLEST_REP = 5.5
SMALLEST_PULL_UP = 6.5


@dataclass
class Store:
    """Recordings end to end, each with `MARGIN` samples of padding on both sides, and every window in them."""

    signal: np.ndarray  # [T, 9] float32
    start: np.ndarray  # [N] first of the CONTEXT samples of each window
    y: np.ndarray  # [N] class index, or UNKNOWN_EXERCISE
    active: np.ndarray  # [N] share of the window that is lifting
    source: np.ndarray  # [N] index into SOURCES
    recording: np.ndarray  # [N]
    trusted: np.ndarray  # [N] bool, false where the label cannot be right
    hold: np.ndarray  # [N] bool, in the middle of a plank, a hang or another hold
    tilt: np.ndarray  # [N] degrees between the ends of a rep, over the whole set. Zero without a set.
    kind: np.ndarray  # [N] index into `kinds`
    group: np.ndarray  # [recordings] str
    kinds: np.ndarray  # str, what somebody did, such as "vgym/pull-up/chin-up"

    @classmethod
    def build(
        cls, recordings: list[Recording], names: list[str], hop: int, holds: list[tuple[float, float] | None] | None = None
    ) -> Store:
        """`names` says what each recording shows, and `holds` when a hold in it begins and ends, in seconds."""
        kinds, kind_of = np.unique(np.array(names), return_inverse=True)
        signal, starts, y, active, source, owner, trusted, hold, tilt, kind = ([] for _ in range(10))
        offset = 0
        for number, r in enumerate(recordings):
            n = len(r.channels)
            if n < WINDOW:
                continue
            signal.append(np.pad(r.channels, ((MARGIN, MARGIN), (0, 0)), mode="edge").astype(np.float32))
            at = np.arange(0, n - WINDOW + 1, hop)
            lifted = np.concatenate([[0], np.cumsum(r.active)])
            share = (lifted[at + WINDOW] - lifted[at]) / WINDOW
            label = int(r.label[r.active][0]) if r.active.any() else NULL_INDEX
            starts.append(offset + at)
            active.append(share)
            # Little lifting in the window is null. In between nobody could say, so the class loss skips it.
            y.append(np.where(share >= 0.5, label, np.where(share <= 0.2, NULL_INDEX, UNKNOWN_EXERCISE)))
            source.append(np.full(len(at), SOURCES.index(r.source)))
            owner.append(np.full(len(at), number))
            trusted.append(np.ones(len(at), bool) if r.source == "vgym" else moves(r.channels, at, share >= 0.5))
            begin, end = (holds[number] if holds else None) or (np.inf, -np.inf)
            middle = (at + WINDOW / 2) / SAMPLE_RATE
            hold.append((middle >= begin) & (middle <= end))
            tilt.append(np.full(len(at), tilt_of(r)))
            kind.append(np.full(len(at), kind_of[number]))
            offset += n + 2 * MARGIN
        joined = [np.concatenate(p) for p in (signal, starts, y, active, source, owner, trusted, hold, tilt, kind)]
        types = (np.float32, np.int64, np.int64, np.float32, np.int8, np.int32, bool, bool, np.float32, np.int32)
        columns = [p.astype(t) for p, t in zip(joined, types, strict=True)]
        return cls(*columns, np.array([r.group for r in recordings]), kinds)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, value in vars(self).items():
            np.save(folder / f"{name}.npy", value)

    @classmethod
    def load(cls, folder: Path) -> Store:
        return cls(**{name: np.load(folder / f"{name}.npy") for name in cls.__dataclass_fields__})

    def __len__(self) -> int:
        return len(self.y)

    def merged(self, other: Store) -> Store:
        offsets = {"start": len(self.signal), "recording": len(self.group), "kind": len(self.kinds)}
        return Store(
            **{
                name: np.concatenate([mine, getattr(other, name) + np.asarray(offsets[name], mine.dtype)])
                if name in offsets
                else np.concatenate([mine, getattr(other, name)])
                for name, mine in vars(self).items()
            }
        )


def simulate() -> tuple[list[Recording], dict[int, str]]:
    """The analytical simulator's lifters, as train.py makes them, and the holds among their recordings by id."""
    from kinetix_ml.synthetic_bootstrap import HOLD_SPELLS, HOLDS, simulate_recordings

    recordings = simulate_recordings(LIFTERS, SEED)
    names = [name for name in HOLDS for _ in range(HOLD_SPELLS)]  # the last ones of every lifter
    per_lifter = len(recordings) // LIFTERS
    assert len({r.group for r in recordings[-per_lifter:]}) == 1
    held = {}
    for lifter in range(LIFTERS):
        mine = recordings[(lifter + 1) * per_lifter - len(names) : (lifter + 1) * per_lifter]
        assert not any(r.active.any() for r in mine)
        held |= {id(r): name for r, name in zip(mine, names, strict=True)}
    return recordings, held


def simulate_supported_extremes(count: int, seed: int) -> tuple[list[Recording], list[str], list]:
    """The two things that look most alike on a planted hand, from the arm model of the analytical simulator.

    Holds that never settle: a body that keeps swinging on the bar, or weight that keeps shifting over the hands.
    And strict sets that hardly bend the elbow. The size of the motion overlaps, so what is left to tell them apart
    is which way the forearm goes and whether it follows a rep. All of it is for training only.
    """
    from kinetix_ml import synthetic_bootstrap as sim

    recordings, names, holds = [], [], []
    slugs = list(sim.SUPPORTED_LIFTS)
    for number, child in enumerate(np.random.SeedSequence([seed, 77]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter, slug = sim.Lifter.random(rng), slugs[number % len(slugs)]
        lift, group = sim.SUPPORTED_LIFTS[slug], f"synthetic-extreme-{number}"
        if number % 5 < 2:
            channels, active = sim.simulate_supported_set(slug, lifter, rng, depth=(0.12, 0.5))
            label = np.where(active, index_of(slug), NULL_INDEX)
            recording = Recording(channels, label, active, group, "synthetic")
            if tilt_of(recording) < (SMALLEST_PULL_UP if slug == "pull-up" else SMALLEST_REP):
                continue
            recordings.append(recording)
            names.append(f"synthetic/{slug}/shallow")
            holds.append(None)
            continue
        n = int(rng.uniform(14, 26) * SAMPLE_RATE)
        t = np.arange(n) / SAMPLE_RATE
        level = rng.uniform(0, 0.12) if rng.random() < 0.7 else rng.uniform(0.2, 1)
        bend = np.clip(level + sim.smooth_noise(rng, n, rng.uniform(0, 0.02), 2.5, 1)[:, 0], 0, 1)
        # Hanging bodies swing at the pace of a pendulum. Over the hands weight shifts at any pace, but less far.
        degrees = sim.log_uniform(rng, (0.3, 3.2) if lift.pulls else (0.3, 1.8))
        beat = np.zeros(n)
        for share in (1.0, rng.uniform(0, 0.6), rng.uniform(0, 0.3)):
            period = rng.uniform(1.7, 3.6) if lift.pulls else sim.log_uniform(rng, (1.2, 8))
            beat += share * np.sin(2 * np.pi * t / period + rng.uniform(0, 2 * np.pi))
        if lift.pulls:
            axis = np.array([rng.normal(0, 0.3), 1, rng.normal(0, 0.25)])
        else:
            turn = rng.uniform(0, 2 * np.pi)
            axis = np.array([np.cos(turn), np.sin(turn), rng.normal(0, 0.3)])
        swing = np.deg2rad(degrees) * beat[:, None] * axis / np.linalg.norm(axis)
        effort = np.linspace(rng.uniform(0.6, 1), rng.uniform(0.9, 2), n)
        wrist, position, extra = sim.supported_arm(sim._pick_grip(lift, rng), lifter, bend, effort, swing, rng)
        channels = sim.imu_from_motion(wrist * lifter.strap, position, rng, extra)
        recordings.append(Recording.uniform(channels, NULL_INDEX, False, group, "synthetic"))
        names.append(f"synthetic/unsettled-{slug}-hold")
        holds.append((0.0, np.inf))
    return recordings, names, holds


def load_split(split: str, recofit: list[list[Recording]], simulated: list[list[Recording]], held: dict[int, str]):
    """Every recording of one split, what it shows, and when a hold in it begins and ends."""
    from kinetix_ml.real_datasets import load_all_extra_real
    from kinetix_ml.virtual_gym import load_virtual_gym_recordings

    if split not in ("train", "val"):
        raise ValueError("the test people stay unseen")
    part = ("train", "val").index(split)
    recordings = load_virtual_gym_recordings(GYM, split=split)
    index = [e for e in json.loads((GYM / "index.json").read_text())["recordings"] if e["split"] == split]
    assert [e["group"] for e in index] == [r.group for r in recordings]
    names = [f"vgym/{e['name']}/{e['variant']}" if e["is_lift"] else f"vgym/{e['name']}" for e in index]
    holds = [(e["start"], e["stop"]) if not e["is_lift"] and e["stop"] > e["start"] > 0 else None for e in index]
    for others in (recofit[part], simulated[part], load_all_extra_real(PUBLIC, split=split)):
        for r in others:
            label = int(r.label[r.active][0]) if r.active.any() else NULL_INDEX
            what = held.get(id(r)) or ("unknown" if label == UNKNOWN_EXERCISE else CLASS_LABELS[label])
            recordings.append(r)
            names.append(f"{r.source}/{what}")
            holds.append((0.0, np.inf) if id(r) in held else None)
    if split == "train":
        extremes = simulate_supported_extremes(4000, SEED)
        for mine, more in zip((recordings, names, holds), extremes, strict=True):
            mine.extend(more)
    return recordings, names, holds


def prepare(cache: Path) -> None:
    recofit = split_recordings(load_recofit(PUBLIC / "recofit"), (0.7, 0.15, 0.15))
    # The benchmark's own list of RecoFit validation people shows that this is the same division.
    manifest = json.loads((Path(__file__).parent / "streams/recofit_val.json").read_text())
    train_people, val_people, _ = ({r.group for r in part} for part in recofit)
    if {m["group"] for m in manifest} != val_people or train_people & val_people:
        raise SystemExit("RecoFit is divided differently than in the benchmark")
    simulated, held = simulate()
    simulated = split_recordings(simulated, (0.8, 0.1, 0.1))
    seen = {}
    for split, hop in (("train", HOP), ("val", 25)):
        recordings, names, holds = load_split(split, recofit, simulated, held)
        store = Store.build(recordings, names, hop, holds)
        store.save(cache / split)
        seen[split] = set(store.group.tolist())
        count = {s: int((store.source == i).sum()) for i, s in enumerate(SOURCES)}
        print(f"{split}: {len(store.signal) / 180_000:.1f} h, windows {count}, {len(seen[split])} people", flush=True)
        print(f"  {store.hold.sum():,} windows of holds, {(~store.trusted).sum():,} that are not trusted")
    assert not seen["train"] & seen["val"]


# MARK: Sampling

NULL_SHARE, UNKNOWN_SHARE = 0.32, 0.09
# Some push-ups and dips look the same on the wrist. People do far more push-ups, so those win.
CLASS_WEIGHT = {"push-up": 4.0, "pull-up": 2.4, "tricep-dip": 1.2}
# Real people count more than their few hours would.
LIFT_SOURCES = {"synthetic": 1.0, "vgym": 1.6, "recofit": 3.0}
# RecoFit's forearms lean back in an overhead press and stay upright on the bench. The gym's lean the other way.
REAL_FIRST = {"barbell-bench-press": {"synthetic": 1.0, "vgym": 0.8, "recofit": 4.0}}
REAL_FIRST["barbell-overhead-press"] = REAL_FIRST["barbell-bench-press"]
NULL_SOURCES = {"synthetic": 1.6, "vgym": 1.8, "recofit": 2.4, "wisdm": 1.8, "realdisp": 0.8}
UNKNOWN_SOURCES = {"recofit": 3.0, "realdisp": 1.0}
HARD = "hard/"  # kinds that `mine` found by replaying training people through the detector
# Of the rest from their source: this much for every minute of them, and never more than the second number. A few
# pieces shown all the time would be learnt by heart.
HARD_SHARE = 0.01, 0.2
# Of the rest from each simulator: the middle of holds, arriving and leaving around sets, and everything else.
# Arriving and leaving fills most hours but teaches little.
# A body that sways on the bar is common and looks like a set to the detector, but fills few of those hours.
SWAYING = {
    "vgym/swaying-dead-hang": 4.0, "synthetic/unsettled-pull-up-hold": 4.0,
    "vgym/shifting-plank": 2.0, "synthetic/unsettled-push-up-hold": 2.0,
}
SITUATIONS = {"vgym": (0.45, 0.2, 0.35), "synthetic": (0.65, 0.1, 0.25)}


def sampling_weights(store: Store, emphasis: np.ndarray | None = None) -> np.ndarray:
    """How often each window is drawn. Exercises count alike, and sources by the tables above.

    Args:
        emphasis: Factor for each window from mining. It moves weight inside an exercise and source, and gives an
            exercise that is hard on the whole more weight as well.
    """
    emphasis = np.ones(len(store)) if emphasis is None else emphasis
    emphasis = emphasis * np.array([SWAYING.get(k, 1.0) for k in store.kinds])[store.kind]
    weights = np.zeros(len(store))
    lifts = [int(c) for c in np.unique(store.y) if c > 0]
    shares = {c: CLASS_WEIGHT.get(CLASS_LABELS[c], 1.0) for c in lifts}
    difficulty = {c: float(np.sqrt(emphasis[store.y == c].mean())) for c in lifts}
    total = sum(shares[c] * difficulty[c] for c in lifts)
    around_set = np.array([k.split("/")[1] in CLASS_LABELS[1:] for k in store.kinds])[store.kind]
    is_hard = np.char.startswith(store.kinds, HARD)[store.kind]
    for label in (*lifts, NULL_INDEX, UNKNOWN_EXERCISE):
        mine = (store.y == label) & store.trusted
        if label == NULL_INDEX:
            share, table = NULL_SHARE, NULL_SOURCES
        elif label == UNKNOWN_EXERCISE:
            share, table = UNKNOWN_SHARE, UNKNOWN_SOURCES
        else:
            share = (1 - NULL_SHARE - UNKNOWN_SHARE) * shares[label] * difficulty[label] / total
            table = REAL_FIRST.get(CLASS_LABELS[label], LIFT_SOURCES)
        present = [s for s in table if (mine & (store.source == SOURCES.index(s))).any()]
        for source in present:
            rows = mine & (store.source == SOURCES.index(source))
            inside = emphasis[rows].copy()
            if label == NULL_INDEX and source in SITUATIONS:
                parts = [store.hold[rows], around_set[rows], ~store.hold[rows] & ~around_set[rows]]
                for part, portion in zip(parts, SITUATIONS[source], strict=True):
                    inside[part] *= portion / max(inside[part].sum(), 1e-9)
            if is_hard[rows].any():
                hard = is_hard[rows]
                portion = min(HARD_SHARE[0] * hard.sum() * HOP / SAMPLE_RATE / 60, HARD_SHARE[1])
                inside[hard] *= portion / inside[hard].sum()
                inside[~hard] *= (1 - portion) / inside[~hard].sum()
            weights[rows] = share * table[source] / sum(table[s] for s in present) * inside / inside.sum()
    return weights / weights.sum()


# MARK: Augmentation

SUPPORTED = [index_of(slug) for slug in ("push-up", "pull-up", "tricep-dip")]
# Played backwards these are a different movement: a weight that is dropped, or thrown by the hips.
ONE_WAY = [index_of(slug) for slug in ("kettlebell-swing", "barbell-deadlift")]


def shrink_supported(x: Tensor, tilt: Tensor, y: Tensor, hold: Tensor, share: float = 0.3) -> Tensor:
    """Makes sets with the hand in place shallower, and holds steadier or shakier.

    A hand that stays put turns every reading into a function of the forearm's tilt. For small angles tilt, rotation
    and acceleration shrink together, so this is the same set done with less depth.

    Args:
        tilt: `[B]` degrees between the ends of a rep in the whole set. Never shrunk below the smallest rep.
    """
    b, device = len(x), x.device
    supported = torch.isin(y, torch.tensor(SUPPORTED, device=device))
    least = torch.where(y == index_of("pull-up"), SMALLEST_PULL_UP, SMALLEST_REP)
    smallest = least / tilt.maximum(least)
    # Evenly spread over the logarithm.
    smaller = torch.exp(torch.log(smallest) * torch.rand(b, device=device))
    other = 0.4 + 0.9 * torch.rand(b, device=device)
    scale = torch.where(supported, smaller, torch.where(hold, other, torch.ones_like(other)))
    scale = torch.where(torch.rand(b, device=device) < share, scale, torch.ones_like(scale))
    centre = x.mean(dim=2, keepdim=True)
    x = centre + (x - centre) * scale[:, None, None]
    gravity = x[:, 6:9]
    return torch.cat([x[:, :6], gravity / gravity.norm(dim=1, keepdim=True).clamp_min(1e-3)], dim=1)


def unsteady(x: Tensor, share: float = 0.4, most: float = 0.9) -> Tensor:
    """Lets the arm waver by up to `most` degrees, on every exercise and on none. A waver is no rep.

    The watch turns by a small angle r(t), so vectors change by -r x v and the gyro sees the rate of r.
    """
    b, _, n = x.shape
    t = torch.arange(n, device=x.device) / SAMPLE_RATE
    pace = 0.25 * torch.exp(torch.rand(b, 3, 3, 1, device=x.device) * 2.5)  # 0.25 to 3 Hz
    phase = 2 * torch.pi * (pace * t + torch.rand(b, 3, 3, 1, device=x.device))
    size = torch.deg2rad(most * torch.rand(b, 1, 1, 1, device=x.device) ** 2) * torch.rand(b, 3, 3, 1, device=x.device)
    size = size * (torch.rand(b, 1, 1, 1, device=x.device) < share)
    angle = (size * torch.sin(phase)).sum(dim=2)
    rate = (size * 2 * torch.pi * pace * torch.cos(phase)).sum(dim=2)
    accel, gyro, gravity = x[:, 0:3], x[:, 3:6], x[:, 6:9]
    accel = accel - torch.linalg.cross(angle, accel, dim=1)
    gravity = gravity - torch.linalg.cross(angle, gravity, dim=1)
    gravity = gravity / gravity.norm(dim=1, keepdim=True).clamp_min(1e-3)
    return torch.cat([accel, gyro - torch.linalg.cross(angle, gyro, dim=1) + rate, gravity], dim=1)


def play_backwards(x: Tensor, y: Tensor, share: float = 0.2) -> Tensor:
    """Acceleration and gravity read the same backwards, and rotation changes its sign."""
    chosen = (torch.rand(len(x), device=x.device) < share) & ~torch.isin(y, torch.tensor(ONE_WAY, device=x.device))
    sign = torch.tensor([1.0] * 3 + [-1.0] * 3 + [1.0] * 3, device=x.device)[None, :, None]
    return torch.where(chosen[:, None, None], x.flip(2) * sign, x)


def blur(x: Tensor, share: float = 0.35) -> Tensor:
    """Takes away quick motion, as a slower sensor would. WISDM's was, and all of WISDM is null: without this the
    model could tell everyday life by its missing vibration."""
    reach = 6
    offsets = torch.arange(-reach, reach + 1, device=x.device)
    sigma = 0.6 + 2.0 * torch.rand(len(x), 1, device=x.device)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum(dim=1, keepdim=True)
    padded = F.pad(x, (reach, reach), mode="replicate").unfold(2, 2 * reach + 1, 1)
    smooth = torch.einsum("bctk,bk->bct", padded, kernel)
    return torch.where(torch.rand(len(x), 1, 1, device=x.device) < share, smooth, x)


def bridge_gaps(x: Tensor, share: float = 0.3, longest: int = 22) -> Tensor:
    """SpecAugment's time mask. The gap is bridged with a straight line, so that it has no edges to recognise."""
    b, _, n = x.shape
    length = torch.randint(4, longest, (b,), device=x.device)
    begin = (torch.rand(b, device=x.device) * (n - 2 - length)).long() + 1
    end = begin + length
    t = torch.arange(n, device=x.device)[None]
    inside = (t >= begin[:, None]) & (t < end[:, None]) & (torch.rand(b, 1, device=x.device) < share)
    first = x.gather(2, (begin - 1)[:, None, None].expand(b, x.shape[1], 1))
    last = x.gather(2, end.clamp_max(n - 1)[:, None, None].expand(b, x.shape[1], 1))
    way = ((t - begin[:, None] + 1) / (length[:, None] + 1)).clamp(0, 1)[:, None]
    return torch.where(inside[:, None], first + (last - first) * way, x)


def blend(x: Tensor, y: Tensor, active: Tensor, planted: Tensor, share: float = 0.25) -> Tensor:
    """Mixup between windows of one class, null included, so labels stay whole. Gravity keeps its length.

    Not for `planted` hands: two pull-ups out of step nearly cancel out, and what is left looks like a sway.
    """
    order = torch.argsort(y * 4 + torch.rand(len(y), device=x.device))
    partner = torch.empty_like(order)
    partner[order] = order.roll(1)
    amount = 0.35 * torch.rand(len(x), device=x.device)
    fits = (y == y[partner]) & (y != UNKNOWN_EXERCISE) & ((active - active[partner]).abs() < 0.1)
    fits = fits & ~planted & ~planted[partner]
    amount = amount * (fits & (torch.rand(len(x), device=x.device) < share))
    mixed = x + (x[partner] - x) * amount[:, None, None]
    gravity = mixed[:, 6:9]
    return torch.cat([mixed[:, :6], gravity / gravity.norm(dim=1, keepdim=True).clamp_min(1e-3)], dim=1)


# MARK: Loss

# Exercises that the wrist hardly tells apart. Their windows push each other away harder.
FAMILIES = (
    ("barbell-bench-press", "barbell-incline-bench-press", "dumbbell-bench-press", "dumbbell-shoulder-press",
     "barbell-overhead-press", "lat-pulldown"),
    ("push-up", "tricep-dip", "barbell-shrug", "barbell-romanian-deadlift"),
    ("barbell-bent-over-row", "dumbbell-single-arm-row", "seated-cable-row", "cable-face-pull"),
    ("dumbbell-lateral-raise", "dumbbell-front-raise", "dumbbell-rear-delt-fly", "dumbbell-fly"),
    ("barbell-bicep-curl", "dumbbell-bicep-curl", "dumbbell-hammer-curl", "cable-rope-tricep-pushdown"),
    ("ez-bar-skull-crusher", "dumbbell-overhead-tricep-extension", "dumbbell-tricep-kickback"),
    ("barbell-back-squat", "dumbbell-goblet-squat", "dumbbell-lunge", "barbell-deadlift"),
    ("pull-up", "null", "push-up", "tricep-dip"),
)


def hardness(extra: float = 1.0) -> Tensor:
    """`[classes, classes]` weight of a pair of different exercises in the contrastive loss."""
    weight = torch.ones(NUM_CLASSES, NUM_CLASSES)
    for family in FAMILIES:
        members = [index_of(slug) for slug in family]
        for a in members:
            for b in members:
                if a != b:
                    weight[a, b] = 1 + extra
    return weight


def contrastive_loss(embedding: Tensor, y: Tensor, pairs: Tensor, temperature: float = 0.1) -> Tensor:
    """Supervised contrastive loss in which look-alikes count more. Null windows only push."""
    known = y != UNKNOWN_EXERCISE
    # Boolean indexing would make the GPU wait for the CPU, so rows are masked out instead.
    label = torch.where(known, y, torch.zeros_like(y))
    itself = torch.eye(len(y), dtype=torch.bool, device=y.device)
    usable = known[None] & ~itself
    similarity = embedding @ embedding.T / temperature
    weighted = (similarity + torch.log(pairs[label][:, label])).masked_fill(~usable, -1e9)
    log_probability = similarity - weighted.logsumexp(dim=1, keepdim=True)
    positive = (label[:, None] == label[None]) & usable & (known & (label != NULL_INDEX))[:, None]
    count = positive.sum(dim=1)
    per_anchor = -(log_probability * positive).sum(dim=1) / count.clamp_min(1)
    return (per_anchor * (count > 0)).sum() / (count > 0).sum().clamp_min(1)


def telling(x: Tensor, planted_set: Tensor, nothing: float = 2.5, enough: float = 5.0) -> Tensor:
    """`[B]` from 0 to 1: how far a window of a push-up, pull-up or dip shows that a rep is going on.

    During a pause between strict reps the arm looks just like one that holds still or sways, but the label says
    lifting. Taught both, a network hedges on every hold. The detector bridges pauses by itself, so windows that
    tilt less than `nothing` degrees are left out, not called rest. (An idea of candidate B1's.)
    """
    span = x[:, 6:9].amax(dim=2) - x[:, 6:9].amin(dim=2)
    tilt = torch.rad2deg(span.square().sum(dim=1).sqrt())
    return torch.where(planted_set, ((tilt - nothing) / (enough - nothing)).clamp(0, 1), torch.ones_like(tilt))


def activity_loss(logit: Tensor, target: Tensor, hold: Tensor, weight: Tensor) -> Tensor:
    """Binary cross-entropy that eases off on rest that is already clear, but never on lifting or on holds.

    The detector follows a steady rhythm down to an activity of 0.08, so a hold has to stay well below that.
    """
    loss = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    missed = (torch.sigmoid(logit) - target).abs()
    ease = torch.where((target < 0.5) & ~hold, (0.25 + missed).clamp_max(1), torch.ones_like(missed))
    return (loss * ease * weight).mean()


def class_loss(logits: Tensor, y: Tensor) -> Tensor:
    return F.cross_entropy(logits, y, ignore_index=UNKNOWN_EXERCISE, label_smoothing=0.05)


# MARK: Training


class Average:
    """Exponential moving average of weights and of batch statistics."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay, self.steps = decay, 0
        self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.names = [k for k, v in self.state.items() if v.is_floating_point()]

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.steps += 1
        decay = min(self.decay, (1 + self.steps) / (10 + self.steps))
        current = model.state_dict()
        torch._foreach_lerp_([self.state[k] for k in self.names], [current[k] for k in self.names], 1 - decay)


@torch.no_grad()
def run_model(model, signal: Tensor, start: np.ndarray, batch: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Class logits and activity for the windows that begin at `start`."""
    model.eval()
    device, logits, active = signal.device, [], []
    steps = torch.arange(MARGIN, MARGIN + WINDOW, device=device)
    for i in range(0, len(start), batch):
        rows = torch.from_numpy(start[i : i + batch]).to(device)
        out = model(signal[rows[:, None] + steps].transpose(1, 2).float())
        logits.append(out.class_logits.cpu())
        active.append(out.active_prob[:, 0].cpu())
    return torch.cat(logits).numpy(), torch.cat(active).numpy()


def validate(model, signal: Tensor, store: Store) -> dict[str, dict]:
    """Scores of each source on validation people."""
    logits, active = run_model(model, signal, store.start)
    results = {}
    for number, source in enumerate(SOURCES):
        rows = store.source == number
        if not rows.any():
            continue
        y, p, a, z = store.y[rows], logits[rows], active[rows], store.active[rows]
        rest = z <= 0.2
        result = {"null_false": float((a[rest] >= 0.5).mean())}
        held = store.hold[rows] & rest
        if held.any():
            result["hold_false"] = float((a[held] >= 0.5).mean())
        lifts = y > 0
        if lifts.any():
            guess = p.argmax(axis=1)
            known = y != UNKNOWN_EXERCISE
            result["macro_f1"] = float(f1_score(y[known], guess[known], labels=np.unique(y[known]), average="macro"))
            _, first, member = np.unique(store.recording[rows][lifts], return_index=True, return_inverse=True)
            pooled = np.zeros((len(first), NUM_CLASSES))
            shares = np.exp(p[lifts] - p[lifts].max(axis=1, keepdims=True))
            shares[:, 0] = 0
            np.add.at(pooled, member, shares / shares.sum(axis=1, keepdims=True))
            truth = y[lifts][first]
            hit = pooled.argmax(axis=1) == truth
            result["set_top1"] = float(np.mean([hit[truth == c].mean() for c in np.unique(truth)]))
            result["lift_found"] = float((a[z >= 0.8] >= 0.5).mean())
            result["auroc"] = float(roc_auc_score(z >= 0.5, a))
        results[source] = result
    return results


# MARK: Mining


def false_alarms(checkpoint: Path, cache: Path) -> tuple[list[Recording], list[str]]:
    """Replays training people through the live Swift detector and cuts out what it wrongly took for a set.

    The detector needs several windows in a row and a steady rhythm, so these moments are the ones that cost
    something. Windows that a model gets wrong on their own mostly are not.
    """
    import tempfile

    import eval_e2e
    import prepare_streams
    import scoring
    from corpus import RATE, read_items, write_stream

    streams = cache / "streams"
    if not (streams / "openreal_train.json").exists():
        write_stream(streams / "openreal_train", prepare_streams.openreal_items(PUBLIC, "train"))
        files = prepare_streams._recofit_files(PUBLIC / "recofit")
        people = prepare_streams.split_people(prepare_streams.recofit_people(files), prepare_streams.RECOFIT_FRACTIONS)
        write_stream(streams / "recofit_train", prepare_streams.recofit_items(files, people[0]))
    trained_on = set(Store.load(cache / "train").group.tolist())
    recordings, names = [], []
    model, loaded = load_checkpoint(checkpoint)
    with tempfile.TemporaryDirectory(prefix="kinetix-b3-") as folder:
        scratch = Path(folder)
        package, labels = eval_e2e.package_model("auto", model, loaded, scratch)
        compiled = eval_e2e.compile_model(package, scratch / "compiled")
        replay = eval_e2e.build_replay(eval_e2e.SHARED_CORE.resolve(), scratch / "bin")
        for stream in ("openreal_train", "recofit_train"):
            command = [replay, "--model", compiled, "--labels", labels, "--stream", streams / stream]
            eval_e2e.run([*command, "--out", scratch / "events.jsonl"], f"Replaying {stream}")
            reports = {r["name"]: r for r in map(json.loads, (scratch / "events.jsonl").read_text().splitlines())}
            hours = 0.0
            for item, x in read_items(streams / stream):
                if item["group"] not in trained_on:
                    raise SystemExit(f"{item['group']} is not a training person")
                report = reports[item["name"]]
                busy = [(s["start"], s["end"]) for s in item["sets"]] + [tuple(i) for i in item["ignore"]]
                hours += (report["seconds"] - scoring.covered((0.0, report["seconds"]), busy)) / 3600
                spans = [(e["start"], e["end"], "event") for e in report["events"]]
                spans += [(o["start"], o["end"], "opening") for o in report["openings"] if o["end"] - o["start"] > 5]
                for start, end, what in spans:
                    if scoring.covered((start, end), busy) > 0.1 * (end - start):
                        continue
                    piece = np.array(x[max(0, int((start - 1.5) * RATE)) : int((end + 1.5) * RATE)])
                    if len(piece) < WINDOW:
                        continue
                    source = item["group"].split("-")[0]
                    doing = [d["name"] for d in item["doing"] if d["start"] <= (start + end) / 2 <= d["end"]]
                    recordings.append(Recording.uniform(piece, NULL_INDEX, False, item["group"], source))
                    names.append(f"{HARD}{source}/{what}/{(doing or ['?'])[0]}")
            print(f"{stream}: {hours:.1f} h without sets")
    kinds, counts = np.unique(names, return_counts=True)
    for i in np.argsort(-counts)[:40]:
        print(f"  {counts[i]:4d} {kinds[i]}")
    return recordings, names


def emphasis_of(model, signal: Tensor, data: Store) -> np.ndarray:
    """How much more often to show each window, by how wrong the model is about it. Prints what is hardest."""
    every = 4  # half a second, as on the watch. The windows in between share the result.
    looked = np.arange(0, len(data), every)
    logits, active = run_model(model, signal, data.start[looked])
    chance = np.exp(logits - logits.max(axis=1, keepdims=True))
    chance /= chance.sum(axis=1, keepdims=True)

    owner, share, y, kind = (c[looked] for c in (data.recording, data.active, data.y, data.kind))
    around = np.empty(len(looked))
    for part in np.split(np.arange(len(looked)), np.flatnonzero(np.diff(owner)) + 1):
        kernel = np.ones(min(5, len(part)))
        around[part] = np.convolve(active[part], kernel, "same") / np.convolve(np.ones(len(part)), kernel, "same")
    rest, lifting, named = share <= 0.2, share >= 0.8, y > 0
    found = np.ones(len(looked))
    # RecoFit's people also lift between their labelled sets, so its rest is no certain mistake.
    certain = data.source[looked] != SOURCES.index("recofit")
    found[rest] += np.where(certain, 8, 1)[rest] * around[rest]
    found[lifting] += 2 * (1 - around[lifting])
    found[named] += 3 * (1 - chance[np.flatnonzero(named), y[named]])
    nearest = np.arange(len(data)) // every
    same = data.recording == owner[nearest]
    emphasis = np.where(same, found[nearest], 1.0)

    print("Rest most often taken for lifting, and lifting most often missed, among training people:")
    rows = []
    for number, name in enumerate(data.kinds):
        idle, busy = (kind == number) & rest, (kind == number) & lifting
        if idle.any() and not busy.any():
            rows.append((float((active[idle] >= 0.5).mean()), f"{name}: active in"))
        elif busy.any():
            rows.append((float((active[busy] < 0.5).mean()), f"{name}: missed in"))
    for value, text in sorted(rows, reverse=True)[:30]:
        print(f"  {text} {100 * value:.1f}% of windows")
    guess = chance[:, 1:].argmax(axis=1) + 1
    wrong = named & (guess != y)
    pairs, counts = np.unique(np.stack([y[wrong], guess[wrong]]), axis=1, return_counts=True)
    size = np.bincount(y[named], minlength=NUM_CLASSES)
    print("Exercises most often taken for another:")
    for i in np.argsort(-counts / size[pairs[0]])[:25]:
        a, b = pairs[:, i]
        print(f"  {CLASS_LABELS[a]} as {CLASS_LABELS[b]}: {100 * counts[i] / size[a]:.1f}% of windows")
    return emphasis


def train(args: argparse.Namespace) -> None:
    device = args.device or default_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data, val = Store.load(args.cache / "train"), Store.load(args.cache / "val")
    if len(val) > 60_000:  # all real people, and enough of the simulated ones
        real = np.isin(val.source, [SOURCES.index(s) for s in ("recofit", "wisdm", "realdisp")])
        keep = real | (rng.random(len(val)) < 30_000 / (~real).sum())
        for name in ("start", "y", "active", "source", "recording", "trusted", "hold", "tilt", "kind"):
            setattr(val, name, getattr(val, name)[keep])
    if args.mine:
        data = data.merged(Store.build(*false_alarms(args.mine, args.cache), hop=HOP))
    chances = np.cumsum(sampling_weights(data))

    if args.init:
        model, _ = load_checkpoint(args.init)
        kwargs = torch.load(args.init, map_location="cpu", weights_only=True)["arch_kwargs"]
    else:
        rows = data.start[np.searchsorted(chances, rng.random(20_000)).clip(0, len(data) - 1)]
        sample = data.signal[rows[:, None] + np.arange(MARGIN, MARGIN + WINDOW)]
        kwargs = LEAN | {"mean": sample.mean(axis=(0, 1)).tolist(), "std": sample.std(axis=(0, 1)).tolist()}
        model = build_architecture(ARCH, **kwargs)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, {len(data):,} windows", flush=True)
    teacher_paths = args.teacher or []

    with mps_training_lock("b3-dual-branch"):
        model.to(device)
        teachers = [load_checkpoint(p)[0].to(device) for p in teacher_paths]
        # Half precision rounds gravity by at most 0.0005 g, an eighth of the noise that `augment` adds.
        signal = torch.from_numpy(data.signal.astype(np.float16)).to(device)
        val_signal = torch.from_numpy(val.signal).to(device)
        if args.mine:
            chances = np.cumsum(sampling_weights(data, emphasis_of(load_checkpoint(args.mine)[0].to(device), signal, data)))
        data.signal = val.signal = np.empty(0)
        columns = [torch.from_numpy(c).to(device) for c in (data.start, data.y, data.active, data.hold, data.tilt)]
        recofit = torch.from_numpy(data.source == SOURCES.index("recofit")).to(device)
        pairs = hardness().to(device)
        steps = torch.arange(CONTEXT, device=device)
        config = AugmentConfig()

        decayed = [p for p in model.parameters() if p.ndim > 1]
        plain = [p for p in model.parameters() if p.ndim <= 1]
        groups = [{"params": decayed, "weight_decay": 0.03}, {"params": plain, "weight_decay": 0.0}]
        optimizer = torch.optim.AdamW(groups, lr=args.lr)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps, pct_start=0.12)
        average = Average(model, args.decay)
        frozen = build_architecture(ARCH, **kwargs).to(device)
        started, results = time.monotonic(), {}
        for step in range(1, args.steps + 1):
            model.train()
            if step % 100 == 1:  # drawn in bulk, because every trip to the GPU costs time
                picks = np.searchsorted(chances, rng.random((100, args.batch))).clip(0, len(data) - 1)
                draws = torch.from_numpy(picks).to(device)
            rows = draws[(step - 1) % 100]
            start, y, share, hold, tilt = (c[rows] for c in columns)
            x = signal[start[:, None] + steps].transpose(1, 2).float()
            with torch.no_grad():
                x = play_backwards(shrink_supported(x, tilt, y, hold), y)
                roll = torch.where(recofit[rows], float(RECOFIT_ROLL_DEG), config.roll_deg)
                planted_set = torch.isin(y, torch.tensor(SUPPORTED, device=device))
                x = blend(bridge_gaps(blur(unsteady(augment(x, config, roll)))), y, share, planted_set | hold)
                weight = telling(x, planted_set)
                y = torch.where(weight > 0.3, y, UNKNOWN_EXERCISE)
            target = ((share - 0.25) / 0.5).clamp(0, 1)
            (logits, embedding, activity), specialists = model.logits_with_specialists(x)
            parts = {
                "class": class_loss(logits, y),
                "contrastive": contrastive_loss(embedding, y, pairs),
                "active": activity_loss(activity[:, 0], target, hold, weight),
            }
            loss = parts["class"] + 0.3 * parts["contrastive"] + 1.5 * parts["active"]
            for alone in specialists:
                loss = loss + 0.12 * (class_loss(alone[:, :-1], y) + activity_loss(alone[:, -1], target, hold, weight))
            if teachers:
                with torch.no_grad():
                    soft = torch.stack([F.softmax(t.logits(x)[0] / 2, dim=1) for t in teachers]).mean(dim=0)
                known = (y != UNKNOWN_EXERCISE).float()
                apart = -(soft * F.log_softmax(logits / 2, dim=1)).sum(dim=1) * 4
                parts["distill"] = (apart * known).sum() / known.sum().clamp_min(1)
                loss = loss + 0.25 * parts["distill"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            average.update(model)

            if step % args.every == 0 or step == args.steps:
                frozen.load_state_dict(average.state)
                results = validate(frozen, val_signal, val)
                losses = " ".join(f"{name} {value.item():.3f}" for name, value in parts.items())
                print(f"step {step:5d} {time.monotonic() - started:5.0f}s  {losses}", flush=True)
                for source, r in results.items():
                    print("      ", f"{source:10s}", " ".join(f"{k} {v:.4f}" for k, v in r.items()), flush=True)
        final = frozen.cpu().eval()

    provenance = {
        "lifters": LIFTERS, "seed": SEED, "recofit": "data/public/recofit", "mmfit": None, "watch": None,
        "vgym": "data/virtual_gym", "extra_real": "data/public", "script": Path(__file__).name,
        "steps": args.steps, "init": str(args.init) if args.init else None, "mined": str(args.mine) if args.mine else None,
        "teachers": [str(p) for p in teacher_paths],
    }
    save_checkpoint(args.out, final, provenance, results, arch=ARCH, arch_kwargs=kwargs)
    print(f"Saved {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "train"))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--device")
    parser.add_argument("--out", type=Path, default=ML_ROOT / "hillclimb/candidates/b3_dual_branch_v1.pt")
    parser.add_argument("--init", type=Path, help="train: start from this checkpoint")
    parser.add_argument("--teacher", type=Path, nargs="*", help="train: also learn from these checkpoints")
    parser.add_argument("--mine", type=Path, help="train: show more often what this checkpoint gets wrong")
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--decay", type=float, default=0.999)
    parser.add_argument("--every", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0, help="of the weights and the draws, never of the split")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.cache)
    else:
        train(args)


if __name__ == "__main__":
    main()
