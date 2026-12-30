"""Teaches one watch-sized network what the best models of all three families agree on.

    uv run python hillclimb/distill_champion.py cache                      # once, no GPU, 3 GB in /tmp
    uv run python hillclimb/distill_champion.py probe-ensemble             # is the committee better than its members?
    uv run python hillclimb/distill_champion.py train --student hillclimb/candidates/b2_conformer.pt --out A.pt
    uv run python hillclimb/distill_champion.py average A.pt B.pt --share 0.5 --out C.pt
    uv run python hillclimb/distill_champion.py calibrate --checkpoint C.pt --out D.pt --activity-shift -0.3
    uv run python hillclimb/distill_champion.py compare A.pt B.pt C.pt     # the smooth window metrics, side by side
    uv run python hillclimb/distill_champion.py score-ensemble             # the committee through the live detector

The teachers are the best checkpoints of B1, B2 and B3. On windows of real people the Wave 6B model has a small say as
well. It knows real lifts, but not the 16 that only the simulators have.

How the champion came about, in hillclimb/candidates:

    train --student b2_conformer.pt --out phasec_conformer_v2.pt --steps 5000 --lr 6e-4 --evaluations 5 --seed 2
    average b2_conformer.pt phasec_conformer_v2.pt --share 0.3, then calibrate --activity-shift -0.3
        = phasec_conformer.pt, the best score on validation, but it took a runner for a set, as b2_conformer.pt does
    train --student phasec_conformer.pt --out phasec_conformer_v3.pt --steps 2500 --lr 3e-4 --evaluations 5 --seed 4
          --mine 0 0.4                                     # `runners` were added to the training data for this one
    average phasec_conformer.pt phasec_conformer_v3.pt --share 0.3, then calibrate --class-shift
          '{"null": 0.8, "barbell-bench-press": 0.5, "barbell-overhead-press": -0.5}'
        = phasec_conformer_runner.pt = champion.pt

A student alone finds more exercise than its teachers and also raises more false alarms. A third of the way from the
old weights to the new ones keeps most of the first and little of the second.

MM-Fit and the test streams are never opened. RecoFit is divided with seed 0, exactly as in `train_b2_conformer.py`.
Checkpoints, temperatures and shifts are chosen on validation people only.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.metrics import f1_score, roc_auc_score
from torch import Tensor, nn
from torch.nn import functional as F

import train_b1_res2tcn as b1
import train_b2_conformer as b2
import train_b3_dual_branch as b3
from corpus import RATE, read_items, read_manifest
from gpu_lock import mps_training_lock
from kinetix_ml import synthetic_bootstrap as sim
from kinetix_ml.datasets import RECOFIT_ROLL_DEG, WINDOW, AugmentConfig, Recording, load_recofit
from kinetix_ml.labels import ML_ROOT, NULL_INDEX, NUM_CLASSES, UNKNOWN_EXERCISE, index_of
from kinetix_ml.metrics import softmax
from kinetix_ml.model import EncoderOutput, parameter_count
from kinetix_ml.train import default_device, load_checkpoint, save_checkpoint

HERE = Path(__file__).resolve().parent
CANDIDATES = HERE / "candidates"
CACHE = Path("/tmp/kinetix-phasec")
SEED = b2.SEED

PLANTED = tuple(index_of(s) for s in ("push-up", "pull-up", "tricep-dip"))


# MARK: Teachers


@dataclass(frozen=True)
class Member:
    """One teacher, its say, and how to read it.

    `probability = softmax(logits / temperature)` and `active = sigmoid(scale * logit + shift)`.
    """

    name: str
    path: Path
    names: float = 1.0
    activity: float = 1.0
    temperature: float = 1.0
    scale: float = 1.0
    shift: float = 0.0


# One of each family. B2 names real lifts best and counts twice there. A second model of a family added nothing.
CORE = (
    Member("b2-v6", CANDIDATES / "b2_conformer.pt", names=2.0),
    Member("b1-v4", CANDIDATES / "b1_res2tcn.pt"),
    Member("b3-v5", CANDIDATES / "b3_dual_branch.pt"),
)
SPARE = (
    Member("b2-v2", CANDIDATES / "b2_conformer_v2.pt"),
    Member("b1-v3", CANDIDATES / "b1_res2tcn_v3.pt"),
    Member("b3-v45", CANDIDATES / "b3_dual_branch_v45_average.pt"),
)
# A copy of Wave 6B, because promoting the champion replaces checkpoints/encoder.pt. The numbers are how far the
# committee moves towards it on windows of real people. On simulated windows it is never asked: it does not know 16 of
# the lifts there, and calling them something else is all it could do.
ANCHOR = Member("wave6b", CANDIDATES / "phasec_anchor_wave6b.pt", names=0.15, activity=0.2)


class Committee(nn.Module):
    """The weighted mean opinion of several models, each brought to the same temperature and activity bias first."""

    def __init__(self, members: Sequence[Member], anchor: Member | None = None) -> None:
        super().__init__()
        self.members, self.anchor = tuple(members), anchor
        self.models = nn.ModuleList(load_checkpoint(m.path)[0] for m in (*members, *([anchor] if anchor else [])))
        self.eval().requires_grad_(False)

    def opinions(self, x: Tensor) -> list[tuple[Tensor, Tensor, Tensor]]:
        """Class probabilities, activity and embedding of every member, the anchor last."""
        everyone = (*self.members, *([self.anchor] if self.anchor else []))
        return [read(m, *model.logits(x)) for m, model in zip(everyone, self.models, strict=True)]

    def judge(self, x: Tensor, real: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Class probabilities, activity, and an embedding whose dot products are the mean of the members' cosines.

        Args:
            real: `[B]` bool, windows that somebody really lifted or lived. Only there the anchor has a say.
        """
        opinions = self.opinions(x)
        named, active = blend(self.members, self.anchor, opinions, real)
        cosines = [o[2] for o in opinions[: len(self.members)]]
        return named, active, torch.cat(cosines, dim=1) / math.sqrt(len(cosines))

    def forward(self, imu_window: Tensor) -> EncoderOutput:
        """Keeps to the watch's interface, so that the detector can be run on the committee. Far too big to ship."""
        opinions = [read(m, *model.logits(imu_window)) for m, model in zip(self.members, self.models, strict=False)]
        named, active = blend(self.members, None, opinions, None)
        return EncoderOutput(torch.log(named.clamp_min(1e-7)), opinions[0][2], active)


def read(member: Member, logits: Tensor, embedding: Tensor, activity: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    names = (logits / member.temperature).softmax(dim=1)
    return names, torch.sigmoid(member.scale * activity + member.shift), embedding


def blend(
    members: Sequence[Member], anchor: Member | None, opinions: Sequence[tuple[Tensor, Tensor, Tensor]], real: Tensor | None
) -> tuple[Tensor, Tensor]:
    """`[B, classes]` probabilities and `[B, 1]` activity. `opinions` holds the anchor's last, if there is one."""
    say = [(m.names / sum(m.names for m in members), m.activity / sum(m.activity for m in members)) for m in members]
    named = sum(w * o[0] for (w, _), o in zip(say, opinions, strict=False))
    active = sum(w * o[1] for (_, w), o in zip(say, opinions, strict=False))
    if anchor is not None and real is not None:
        names, activity, _ = opinions[-1]
        there = real.to(named.dtype)[:, None]
        named = named + anchor.names * there * (names - named)
        active = active + anchor.activity * there * (activity - active)
    return named, active


def committee(anchor: bool = True) -> Committee:
    """The committee, read the way `probe-ensemble` found on validation people."""
    path = CACHE / "readings.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run `distill_champion.py probe-ensemble` first.")
    found = json.loads(path.read_text())
    members = [aligned(m, found) for m in (*CORE, ANCHOR)]
    return Committee(members[:-1], members[-1] if anchor else None)


def aligned(member: Member, readings: dict[str, Sequence[float]]) -> Member:
    """The member with its reading. What all shifts have in common is taken out again.

    A fit makes every model bolder, because rest outnumbers lifting in training. But the detector was tuned with models
    that are careful, so the committee stays as careful as its members were on average and only their differences go.
    """
    temperature, scale, shift = readings[member.name]
    return replace(member, temperature=temperature, scale=scale, shift=shift - float(np.mean([readings[m.name][2] for m in CORE])))


# MARK: Recordings


def pendulum_hangs(count: int, seed: int, group: str) -> list[Recording]:
    """Bodies that hang from a bar and swing as steadily as a pendulum. Nobody is doing a pull-up.

    The forearm tilts by 5 to 7 degrees from end to end, as far as a strict pull-up, at 2.1 to 3 s a swing, which is
    also the pace of a pull-up. A quarter swing less than that. What gives them away is that the arm stays straight,
    that they go both ways from the vertical, and that no muscle starts or stops anything. The arm comes from the
    analytical simulator. Nothing here is shared with `strict_suite.py`, whose swings are the test.
    """
    lift, recordings = sim.SUPPORTED_LIFTS["pull-up"], []
    for number, child in enumerate(np.random.SeedSequence([seed, 505]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter = sim.Lifter.random(rng)
        n = int(rng.uniform(12, 24) * RATE)
        t = np.arange(n) / RATE
        level = rng.uniform(0, 0.08) if rng.random() < 0.85 else rng.uniform(0.2, 0.9)  # or hangs from bent arms
        bend = np.clip(level + sim.smooth_noise(rng, n, rng.uniform(0, 0.01), 2.5, 1)[:, 0], 0, 1)
        half = np.deg2rad((rng.uniform(5, 7) if rng.random() < 0.75 else rng.uniform(1, 5)) / 2)
        period, phase = rng.uniform(2.1, 3.0), rng.uniform(0, 2 * np.pi)
        # Air and grip take a little out of every swing. Now and then the hips put it back.
        size = np.exp(-t / rng.uniform(20, 90)) if rng.random() < 0.4 else np.ones(n)
        size = size * (1 + sim.smooth_noise(rng, n, rng.uniform(0, 0.08), 4, 1)[:, 0])
        beat = size * np.sin(2 * np.pi * t / period + phase)
        beat += rng.uniform(0, 0.12) * np.sin(4 * np.pi * t / period + rng.uniform(0, 2 * np.pi))
        # Front to back mostly. `supported_arm` turns the hand to the grip, so every grip sees it from its own side.
        axis = np.array([rng.normal(0, 0.3), 1, rng.normal(0, 0.2)])
        swing = half * beat[:, None] * axis / np.linalg.norm(axis)
        effort = np.linspace(rng.uniform(0.6, 1), rng.uniform(0.9, 2), n)
        wrist, position, extra = sim.supported_arm(sim._pick_grip(lift, rng), lifter, bend, effort, swing, rng)
        channels = sim.imu_from_motion(wrist * lifter.strap, position, rng, extra)
        recordings.append(Recording.uniform(channels, NULL_INDEX, False, f"{group}-{number}", "synthetic"))
    return recordings


def runners(count: int, seed: int, group: str) -> list[Recording]:
    """People who run with bent arms, on the road or softly on a treadmill.

    Taught that unclassed exercise is not "null", the B2 line began to take an even arm swing for a set. The Virtual Gym
    has joggers, but all of them land hard and hold the arm much the same way. These differ in both.
    """
    recordings = []
    for number, child in enumerate(np.random.SeedSequence([seed, 606]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter = sim.Lifter.random(rng)
        n = int(rng.uniform(12, 24) * RATE)
        t = np.arange(n) / RATE
        stride = rng.uniform(0.6, 0.92)  # seconds for one swing there and back, which is two steps
        phase = 2 * np.pi * t / stride + sim.smooth_noise(rng, n, rng.uniform(0, 0.25), 3, 1)[:, 0] + rng.uniform(0, 2 * np.pi)
        beat = np.sin(phase) + rng.uniform(0, 0.2) * np.sin(2 * phase + rng.uniform(0, 2 * np.pi))
        shoulder = np.deg2rad(rng.uniform(-25, 5) + rng.uniform(8, 32) * beat)
        opening = rng.uniform(0, 14) * np.sin(phase + rng.uniform(-1, 1))  # the elbow opens a little on the way back
        fore = shoulder + np.deg2rad(rng.uniform(65, 115) + opening)
        inward = -np.sin(np.deg2rad(rng.uniform(-5, 35)))  # hands come toward the middle of the body
        zero = np.zeros(n)
        along = np.stack([np.sin(fore), np.full(n, inward), -np.cos(fore)], axis=1)
        above = np.stack([np.sin(shoulder), zero, -np.cos(shoulder)], axis=1)
        # The back of the hand faces out with the thumb up, or up with the palm down, or something in between.
        roll = np.deg2rad(rng.uniform(-10, 100))
        dorsal = np.array([0.0, np.cos(roll), np.sin(roll)]) + np.array([0.2, 0, 0])
        wrist = sim.frame(along, dorsal) * sim.Rotation.from_rotvec(np.deg2rad(sim.smooth_noise(rng, n, rng.uniform(0.3, 3), 0.8)))
        position = lifter.upper_arm * above + lifter.forearm * along
        position[:, 2] += rng.uniform(0.012, 0.055) * np.cos(2 * phase + rng.uniform(-0.8, 0.8))
        extra, landing = np.zeros((n, 3)), sim.log_uniform(rng, (0.01, 0.6))
        for strike in np.arange(rng.uniform(0, 0.4), n / RATE, stride / 2):
            sim.add_at(extra, int(strike * RATE), sim.knock(rng, landing))
        channels = sim.imu_from_motion(wrist * lifter.strap, position, rng, extra)
        recordings.append(Recording.uniform(channels, NULL_INDEX, False, f"{group}-{number}", "synthetic"))
    return recordings


@dataclass
class Corpus(b2.Bank):
    """B2's bank, and what each recording shows."""

    kind: np.ndarray  # [recordings] str: exercise, activity, or "around" for the rest of a simulated set
    trusted: np.ndarray  # [N] bool, false for a pause at either end of what RecoFit labels a set

    def shows(self, *kinds: str) -> np.ndarray:
        return np.isin(self.kind, kinds)[self.recording]


def build_split(split: str) -> Corpus:
    """Training or validation people of every source. The rules of who is who are the ones the benchmark uses."""
    from kinetix_ml.real_datasets import load_all_extra_real

    if split not in ("train", "val"):
        raise ValueError("the test people stay unseen")
    recordings: list[Recording] = []
    kinds: list[str] = []

    def add(more: list[Recording], names: Sequence[str]) -> None:
        recordings.extend(more)
        kinds.extend(names)

    simulated = sim.simulate_recordings(b2.LIFTERS, SEED)
    names, people = b1.synthetic_kinds(simulated), b2.people_of(simulated, "synthetic")
    mine = [i for i, r in enumerate(simulated) if r.group in people[split]]
    add([simulated[i] for i in mine], [names[i] for i in mine])

    recofit = load_recofit(b2.PUBLIC / "recofit")
    people = b2.people_of(recofit, "recofit")
    benchmark = {m["group"] for m in json.loads((HERE / "streams/recofit_val.json").read_text())}
    if not benchmark <= people["val"] or people["train"] & (people["val"] | people["test"]):
        raise SystemExit("RecoFit is divided differently from the benchmark")
    mine = [r for r in recofit if r.group in people[split]]
    add(mine, ["recofit"] * len(mine))

    extra = load_all_extra_real(b2.PUBLIC, split=split)
    add(extra, [r.source for r in extra])
    add(*b1.vgym_recordings(split))
    add(hangs := pendulum_hangs(1600 if split == "train" else 150, SEED if split == "train" else 1, f"synthetic-pendulum-{split}"),
        ["pendulum-hang"] * len(hangs))  # fmt: skip
    add(running := runners(900 if split == "train" else 90, SEED if split == "train" else 1, f"synthetic-runner-{split}"),
        ["running"] * len(running))  # fmt: skip
    if split == "train":
        extremes, names, _ = b3.simulate_supported_extremes(3000, SEED)
        add(extremes, ["around" if n.endswith("shallow") else n.split("/")[1] for n in names])

    keep = [i for i, r in enumerate(recordings) if len(r.channels) >= WINDOW]
    recordings, kinds = [recordings[i] for i in keep], [kinds[i] for i in keep]
    bank = b2.bank_of(recordings)
    trusted, at = [], 0
    for r in recordings:
        starts = np.arange(0, len(r.channels) - WINDOW + 1, b2.HOP)
        lifting = bank.lifting[at : at + len(starts)] >= 0.5
        real = r.source in ("recofit", "realdisp") and lifting.any()
        trusted.append(b3.moves(r.channels, starts, lifting) if real else np.ones(len(starts), bool))
        at += len(starts)
    return Corpus(**vars(bank), kind=np.array(kinds), trusted=np.concatenate(trusted))


def build_cache(_: argparse.Namespace) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    seen = {}
    for split in ("train", "val"):
        corpus = build_split(split)
        np.savez(CACHE / f"{split}.npz", **vars(corpus))
        seen[split] = set(corpus.group.tolist())
        windows = {s: int((corpus.source == i).sum()) for i, s in enumerate(b2.SOURCES)}
        print(f"{split}: {len(corpus.group):,} recordings, {len(corpus.signal) / RATE / 3600:.0f} h, windows {windows}, "
              f"{(~corpus.trusted).sum():,} not trusted", flush=True)  # fmt: skip
    if seen["train"] & seen["val"]:
        raise SystemExit("Somebody is in training and in validation")


def load_corpus(split: str) -> Corpus:
    path = CACHE / f"{split}.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run `distill_champion.py cache` first.")
    with np.load(path) as f:
        return Corpus(**{k: f[k] for k in f.files})


# MARK: Validation windows


@dataclass
class Look:
    """Windows every half second, as on the watch, from one validation stream of the benchmark."""

    signal: np.ndarray  # [T, 9] float32
    start: np.ndarray  # [N]
    y: np.ndarray  # [N] class index, UNKNOWN_EXERCISE, NULL_INDEX
    clear: np.ndarray  # [N] bool, all lifting or no lifting at all
    hold: np.ndarray  # [N] bool, in a plank, a hang or a support
    planted: np.ndarray  # [N] bool, in a set of push-ups, pull-ups or dips
    shallow: np.ndarray  # [N] bool, in a pull-up that tilts the forearm by 7 degrees at most
    set_id: np.ndarray  # [N] one number per set, -1 outside
    recording: np.ndarray  # [N]


VAL_STREAMS = ("recofit_val", "openreal_val", "vgym_val", "strict")


def look_at(prefix: Path, every: int = 1) -> Look:
    """`every` keeps only one recording in so many."""
    signal, rows, offset, sets = [], [], 0, 0
    for number, (m, x) in enumerate(read_items(prefix)):
        if number % every:
            continue
        n = len(x)
        signal.append(np.array(x))
        label, inside, ignored = np.zeros(n, np.int64), np.full(n, -1), np.zeros(n, bool)
        held, shallow = np.zeros(n, bool), np.zeros(n, bool)
        for a, b in m["ignore"]:
            ignored[int(a * RATE) : int(b * RATE)] = True
        for s in m["sets"]:
            span = slice(int(s["start"] * RATE), int(s["end"] * RATE))
            label[span], inside[span] = index_of(s["slug"] or "?"), sets
            shallow[span] = m["name"].startswith("pull-up") and (" 5deg" in m["name"] or " 7deg" in m["name"])
            sets += 1
        for h in m["holds"]:
            held[int(h["start"] * RATE) : int(h["end"] * RATE)] = True
        at = np.arange(0, n - WINDOW + 1, b2.HOP)
        share = np.concatenate([[0], np.cumsum(inside >= 0)])
        share = (share[at + WINDOW] - share[at]) / WINDOW
        free = np.concatenate([[0], np.cumsum(ignored)])
        middle = at + WINDOW // 2
        lifting = share >= 0.5
        keep = (free[at + WINDOW] == free[at]) | lifting
        columns = (
            offset + at, np.where(lifting, label[middle], NULL_INDEX), (share <= 0.02) | (share >= 0.98), held[middle],
            lifting & np.isin(label[middle], PLANTED), lifting & shallow[middle],
            np.where(lifting, inside[middle], -1), np.full(len(at), number),
        )  # fmt: skip
        rows.append([c[keep] for c in columns])
        offset += n
    return Look(np.concatenate(signal), *(np.concatenate(c) for c in zip(*rows, strict=True)))


def look_at_kind(corpus: Corpus, kind: str, held: bool = False) -> Look:
    """The simulated rest of one kind, all of whose recordings lie next to each other."""
    rows = np.flatnonzero(corpus.shows(kind))
    low, no = corpus.low[rows].min(), np.zeros(len(rows), bool)
    return Look(
        corpus.signal[low : corpus.high[rows].max()].astype(np.float32), corpus.start[rows] - low, np.zeros(len(rows), np.int64),
        ~no, ~no if held else no, no, no, np.full(len(rows), -1), corpus.recording[rows],
    )  # fmt: skip


def validation_looks(quick: bool = False) -> dict[str, Look]:
    """The benchmark's validation streams and the pendulums of nobody in training. Never a test stream."""
    every = {"openreal_val": 3, "vgym_val": 8} if quick else {"vgym_val": 2}
    looks = {}
    for name in VAL_STREAMS:
        prefix = b2.VIRTUAL_GYM / "episodes_val" if name == "vgym_val" else HERE / "streams" / name
        looks[name] = look_at(prefix, every.get(name, 1))
    val = load_corpus("val")
    return looks | {"pendulum": look_at_kind(val, "pendulum-hang", held=True), "running": look_at_kind(val, "running")}


@torch.no_grad()
def run_on(look: Look, judge, device: str, batch: int = 4096) -> list[np.ndarray]:
    """Whatever tensors `judge` returns for each batch of `[B, 9, 128]` windows, over the whole look."""
    signal, reach = torch.from_numpy(look.signal).to(device), torch.arange(WINDOW, device=device)
    parts = []
    for i in range(0, len(look.start), batch):
        at = torch.from_numpy(look.start[i : i + batch]).to(device)
        parts.append([t.float().cpu() for t in judge(signal[at[:, None] + reach].transpose(1, 2))])
    return [torch.cat(p).numpy() for p in zip(*parts, strict=True)]


def _named(probability: np.ndarray) -> np.ndarray:
    """What is left once null is ruled out, as the watch does when a set has ended."""
    lifts = probability.copy()
    lifts[:, NULL_INDEX] = 0
    return lifts / lifts.sum(axis=1, keepdims=True).clip(1e-9)


def _macro(values: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean([values[y == c].mean() for c in np.unique(y)]))


def _nearest_set(look: Look, embedding: np.ndarray, rows: np.ndarray) -> float:
    """The share of sets whose closest other set of the stream is the same exercise."""
    sets, member = np.unique(look.set_id[rows], return_inverse=True)
    centre = np.zeros((len(sets), embedding.shape[1]))
    np.add.at(centre, member, embedding[rows])
    centre /= np.linalg.norm(centre, axis=1, keepdims=True)
    truth = np.zeros(len(sets), int)
    truth[member] = look.y[rows]
    alike = centre @ centre.T
    np.fill_diagonal(alike, -2)
    return float((truth[alike.argmax(axis=1)] == truth).mean())


def gauge(name: str, look: Look, probability: np.ndarray, active: np.ndarray, embedding: np.ndarray | None = None) -> dict[str, float]:
    """Smooth stand-ins for what the detector makes of a stream. One set more or less hardly moves them."""
    y, clear, rest = look.y, look.clear, look.y == NULL_INDEX
    result: dict[str, float] = {}
    lifts = clear & (y > NULL_INDEX)
    if name in ("recofit_val", "vgym_val"):
        named, truth = _named(probability[lifts]), y[lifts]
        result["f1"] = float(f1_score(truth, named.argmax(axis=1), labels=np.unique(truth), average="macro", zero_division=0))
        result["nll"] = -_macro(np.log(named[np.arange(len(truth)), truth].clip(1e-6)), truth)
        result["auroc"] = float(roc_auc_score(np.r_[np.ones(lifts.sum()), np.zeros((clear & rest).sum())],
                                              np.r_[active[lifts], active[clear & rest]]))  # fmt: skip
        result["active"] = _macro(active[lifts] >= 0.5, truth)
        if embedding is not None:
            result["neighbour"] = _nearest_set(look, embedding, lifts)
    other = clear & (y == UNKNOWN_EXERCISE)
    if other.any():
        result["unknown_auroc"] = float(roc_auc_score(np.r_[np.ones(other.sum()), np.zeros((clear & rest).sum())],
                                                      np.r_[active[other], active[clear & rest]]))  # fmt: skip
        result["unknown_active"] = float((active[other] >= 0.5).mean())
        result["unknown_null"] = float(probability[other, NULL_INDEX].mean())
    result["alarm"] = float((active[clear & rest & ~look.hold] >= 0.5).mean()) if (clear & rest & ~look.hold).any() else 0.0
    if rest.all():
        result["null"] = float(probability[:, NULL_INDEX].mean())
    # The detector starts to listen at 0.18 when the forearm rocks in rhythm.
    if look.hold.any():
        held = look.hold & rest
        result["hold>.18"], result["hold>.5"] = float((active[held] >= 0.18).mean()), float((active[held] >= 0.5).mean())
        for key, rows in (("rep_vs_hold", look.planted & clear), ("shallow_vs_hold", look.shallow & clear)):
            if rows.any():
                result[key] = float(roc_auc_score(np.r_[np.ones(rows.sum()), np.zeros(held.sum())], np.r_[active[rows], active[held]]))
        if look.shallow.any():
            result["shallow>.18"] = float((active[look.shallow & clear] >= 0.18).mean())
    return result


def overall(results: dict[str, dict[str, float]]) -> float:
    """One number to pick a step by. Real people first, and nothing in it jumps by whole sets."""
    r, g, s = results["recofit_val"], results["vgym_val"], results["strict"]
    names = 0.30 * math.exp(-r["nll"]) + 0.15 * math.exp(-g["nll"])
    finds = 0.25 * (10 * r["auroc"] - 9) + 0.15 * (10 * r["unknown_auroc"] - 9)
    holds = 0.10 * s["shallow_vs_hold"] + 0.05 * (1 - results["pendulum"]["hold>.18"])
    alarms = 0.5 * results["openreal_val"]["alarm"] + 0.1 * results["running"]["alarm"]
    return names + finds + holds - alarms


def judge_of(model: nn.Module):
    def judge(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if isinstance(model, Committee):
            named, active, embedding = model.judge(x)
            return named, active[:, 0], embedding
        out = model(x)
        return out.class_logits.softmax(dim=1), out.active_prob[:, 0], out.embedding

    return judge


def gauge_all(model: nn.Module, looks: dict[str, Look], device: str) -> dict[str, dict[str, float]]:
    was_training = model.training
    model.eval()
    results = {name: gauge(name, look, *run_on(look, judge_of(model), device)) for name, look in looks.items()}
    model.train(was_training)
    return results


COLUMNS = (
    ("recofit_val", "f1"), ("recofit_val", "nll"), ("recofit_val", "auroc"), ("recofit_val", "unknown_auroc"),
    ("recofit_val", "unknown_active"), ("recofit_val", "unknown_null"), ("recofit_val", "alarm"), ("recofit_val", "neighbour"),
    ("vgym_val", "f1"), ("vgym_val", "nll"), ("vgym_val", "rep_vs_hold"), ("vgym_val", "hold>.18"),
    ("openreal_val", "alarm"), ("strict", "rep_vs_hold"), ("strict", "shallow_vs_hold"), ("strict", "shallow>.18"),
    ("strict", "hold>.18"), ("pendulum", "hold>.18"), ("running", "alarm"), ("running", "null"),
)  # fmt: skip


def table(rows: dict[str, dict[str, dict[str, float]]]) -> str:
    header = ["model", *(f"{s.split('_')[0]} {k}" for s, k in COLUMNS), "overall"]
    lines = [header, ["---"] * len(header)]
    for name, r in rows.items():
        lines.append([name, *(f"{r.get(s, {}).get(k, float('nan')):.4f}" for s, k in COLUMNS), f"{overall(r):.4f}"])
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


# MARK: Probe


def fit_reading(logits: list[np.ndarray], labels: list[np.ndarray], activity: list[np.ndarray], lifting: list[np.ndarray]) -> tuple[float, float, float]:
    """Temperature, and scale and shift of the activity logit, that make a model as sure as it is right.

    Every stream counts alike. Lifting and rest count alike within it, because how much rest there is says nothing about
    how sure a model should be of a window.
    """

    def names(p: np.ndarray) -> float:
        total = 0.0
        for z, y in zip(logits, labels, strict=True):
            scaled = z / np.exp(p[0])
            scaled = scaled - scaled.max(axis=1, keepdims=True)
            total -= (scaled[np.arange(len(y)), y] - np.log(np.exp(scaled).sum(axis=1))).mean()
        return total

    def finds(p: np.ndarray) -> float:
        total = 0.0
        for z, on in zip(activity, lifting, strict=True):
            scaled = np.exp(p[0]) * z + p[1]
            total += np.logaddexp(0, -scaled[on]).mean() + np.logaddexp(0, scaled[~on]).mean()
        return total

    temperature = float(np.exp(minimize(names, [0.0], method="Nelder-Mead").x[0]))
    scale, shift = minimize(finds, [0.0, 0.0], method="Nelder-Mead").x
    return temperature, float(np.exp(scale)), float(shift)


def probe(args: argparse.Namespace) -> None:
    """Reads every teacher on validation windows, aligns them, and compares committees with their members."""
    device, looks = default_device(), validation_looks()
    everyone = (*CORE, *SPARE, ANCHOR)
    outputs: dict[str, dict[str, list[np.ndarray]]] = {}
    with mps_training_lock("phasec-probe"):
        for m in everyone:
            model = load_checkpoint(m.path)[0].to(device)
            outputs[m.name] = {name: run_on(look, model.logits, device) for name, look in looks.items()}

    readings: dict[str, tuple[float, float, float]] = {}
    print("How to read each teacher (temperature of the names, scale and shift of the activity logit):")
    for m in everyone:
        rows = []
        # The anchor never saw the simulated lifts, so it is read on the ones it knows.
        for name in ("recofit_val",) if m is ANCHOR else ("recofit_val", "vgym_val"):
            look, (z, _, a) = looks[name], outputs[m.name][name]
            known = look.clear & (look.y >= 0)
            rows.append((z[known], look.y[known], a[look.clear, 0], look.y[look.clear] != NULL_INDEX))
        readings[m.name] = fit_reading(*(list(c) for c in zip(*rows, strict=True)))
        look, (z, _, a) = looks["recofit_val"], outputs[m.name]["recofit_val"]
        lifts = look.clear & (look.y > 0)
        sure = softmax(z[lifts])
        t, scale, shift = readings[m.name]
        print(f"  {m.name:8s} T {t:.2f}, scale {scale:.2f}, shift {shift:+.2f}. Before, on RecoFit lifts: sure {sure.max(axis=1).mean():.3f}, "
              f"right {(sure.argmax(axis=1) == look.y[lifts]).mean():.3f}, median activity logit {np.median(a[lifts]):+.1f}")  # fmt: skip
    (CACHE / "readings.json").write_text(json.dumps(readings, indent=1) + "\n")

    def mix(members: Sequence[Member], anchor: Member | None = None, fit: bool = True) -> dict[str, dict[str, float]]:
        if fit:
            members, anchor = [aligned(m, readings) for m in members], anchor and aligned(anchor, readings)
        result = {}
        for stream, look in looks.items():
            opinions = [read(m, *map(torch.from_numpy, outputs[m.name][stream])) for m in (*members, *([anchor] if anchor else []))]
            real = torch.full((len(look.start),), stream in ("recofit_val", "openreal_val"))
            named, active = blend(members, anchor, opinions, real)
            together = torch.cat([o[2] for o in opinions[: len(members)]], dim=1)
            result[stream] = gauge(stream, look, named.numpy(), active[:, 0].numpy(), together.numpy())
        return result

    rows = {m.name: mix([m], fit=False) for m in everyone}
    rows["all six"] = mix((*CORE, *SPARE))
    rows["B1+B2+B3 as trained"] = mix(CORE, fit=False)
    rows["B1+B2+B3 aligned"] = mix(CORE)
    rows["B1+B2+B3 aligned + anchor on real"] = mix(CORE, ANCHOR)
    print("\n" + table(rows))
    if args.report:
        args.report.write_text(json.dumps({"readings": readings, "rows": rows}, indent=1) + "\n")


# MARK: Drawing

NULL_SHARE, UNKNOWN_SHARE = 0.34, 0.13
NULL_SOURCES = {"synthetic": 0.16, "vgym": 0.24, "recofit": 0.29, "wisdm": 0.21, "realdisp": 0.10}
UNKNOWN_SOURCES = {"recofit": 0.8, "realdisp": 0.2}
LIFT_SOURCES = {"synthetic": 1.0, "vgym": 1.8, "recofit": 2.6}
# RecoFit's forearms lean back in an overhead press and stay upright on the bench. The gym's lean the other way. (B3)
REAL_FIRST = {index_of(s): {"synthetic": 1.0, "vgym": 0.8, "recofit": 4.0} for s in ("barbell-bench-press", "barbell-overhead-press")}
# Within the null windows of the simulators. Holds and sways fill few hours and are what the detector falls for. (B1)
NULL_KIND = b1.NULL_KIND | {"unsettled-pull-up-hold": 4.0, "unsettled-push-up-hold": 2.0, "unsettled-tricep-dip-hold": 2.0,
                              "running": 4.0}  # fmt: skip
STILL_KINDS = (
    "swaying-dead-hang", "dead-hang", "plank", "shifting-plank", "dip-support-hold", "loaded-hold", "pendulum-hang",
    "unsettled-pull-up-hold", "unsettled-push-up-hold", "unsettled-tricep-dip-hold",
)  # fmt: skip


def drawing_weights(corpus: Corpus, pendulum: float, emphasis: np.ndarray | None = None) -> np.ndarray:
    """The chance of each window. `emphasis` moves draws to the harder windows within a share and changes no share."""
    y, weights = corpus.y, np.zeros(len(corpus))
    emphasis = np.ones(len(corpus)) if emphasis is None else emphasis
    kind = corpus.kind[corpus.recording]
    kinds = NULL_KIND | {"pendulum-hang": pendulum}

    def fill(rows: np.ndarray, share: float) -> None:
        if rows.any():
            weights[rows] = share * emphasis[rows] / emphasis[rows].sum()

    def fill_sources(label: int, share: float, by_source: dict[str, float]) -> None:
        rows = {s: (y == label) & corpus.trusted & (corpus.source == b2.SOURCES.index(s)) for s in by_source}
        rows = {s: r for s, r in rows.items() if r.any()}
        total = sum(by_source[s] for s in rows)
        for source, mine in rows.items():
            part = share * by_source[source] / total
            if label != NULL_INDEX or source not in ("synthetic", "vgym"):
                fill(mine, part)
                continue
            present = np.unique(kind[mine])
            every = sum(kinds.get(k, 1.0) for k in present)
            for k in present:
                fill(mine & (kind == k), part * kinds.get(k, 1.0) / every)

    fill_sources(NULL_INDEX, NULL_SHARE, NULL_SOURCES)
    fill_sources(UNKNOWN_EXERCISE, UNKNOWN_SHARE, UNKNOWN_SOURCES)
    parts = {c: b2.CLASS_SHARE.get(c, 1.0) for c in range(1, NUM_CLASSES)}
    for label, part in parts.items():
        share = (1 - NULL_SHARE - UNKNOWN_SHARE) * part / sum(parts.values())
        fill_sources(label, share, REAL_FIRST.get(label, LIFT_SOURCES))
    return weights / weights.sum()


def hardness(model: nn.Module, cutter: b2.Cutter, strength: float) -> np.ndarray:
    """How much more often to draw what the model gets wrong. RecoFit's rest is left alone: it is full of warm-up reps."""
    corpus, rows = cutter.bank, np.arange(1, len(cutter.bank), b2.MINE_EVERY)
    y, found = corpus.y[rows], b2.predict(model, cutter, rows)
    right = found["probability"][np.arange(len(rows)), np.maximum(y, 0)]
    missed = np.where(y == NULL_INDEX, found["active"], 1 - found["active"])
    wrong = np.where(y == UNKNOWN_EXERCISE, missed, np.maximum(1 - right, missed))
    lifting = corpus.lifting[rows]
    wrong[(lifting > 0.05) & (lifting < 0.95)] = 0.3  # the edge of a set is unclear, not hard
    wrong[(y == NULL_INDEX) & (corpus.source[rows] == b2.SOURCES.index("recofit"))] = 0.0
    nearest = (np.arange(len(corpus)) // b2.MINE_EVERY).clip(max=len(rows) - 1)
    return 1 + strength * np.minimum(wrong, 0.9)[nearest]


# MARK: Lessons


def alter(x: Tensor, y: Tensor, still: Tensor, planted: Tensor, roll_deg: Tensor, shallowest: float = 6.5) -> Tensor:
    """`[B, 9, 168]` recorded to `[B, 9, 128]` as somebody else's watch might have seen it.

    B2's alterations, except that planted hands are B1's business: reps and holds are smoothed and rescaled alike, so
    that a quiet wrist means neither, and two pull-ups are never mixed, because out of step they look like a sway.
    """
    config, b, device = AugmentConfig(), len(x), x.device

    def uniform(low: float, high: float) -> Tensor:
        return torch.rand(b, device=device) * (high - low) + low

    x = b1.rescale_rocking(x, planted & ~still, still, shallowest=shallowest, widest=7.0)
    x = b2.tempo_warp(x, uniform(0.68, 1.28))
    x = b1.blur(x, uniform(0, 1) < 0.2)
    x = b2.move_watch(x, torch.randn(b, device=device).clamp(-2, 2) * 0.02)
    x = b2.misjudge_gravity(x, uniform(-0.25, 0.5) * (uniform(0, 1) < 0.5))
    tilt = torch.where(roll_deg > config.roll_deg, 10.0, 7.0)
    spread = torch.stack([roll_deg, tilt, tilt], dim=1)
    x = b2.rotate_channels(x, b2.rotation_matrices(torch.randn(b, 3, device=device) * spread * math.pi / 180))
    ones = torch.ones(b, device=device)
    size = [uniform(*config.amplitude)] * 3 + [uniform(*config.amplitude)] * 3 + [ones] * 3
    x = x * torch.stack(size, 1)[:, :, None]
    mixed = b2.mix(x, y, 0.15, 0.15)
    x = b2.hide_time(torch.where(planted[:, None, None], x, mixed), 0.2)
    sigma = torch.tensor([config.accel_noise] * 3 + [config.gyro_noise] * 3 + [config.gravity_noise] * 3, device=device)
    x = x + torch.randn_like(x) * sigma[None, :, None] * torch.rand(b, 1, 1, device=device)
    bias = torch.zeros(b, 9, 1, device=device)
    bias[:, 3:6] = torch.randn(b, 3, 1, device=device) * config.gyro_bias
    return x + bias


def blend_pairs(x: Tensor, allowed: Tensor, chance: float) -> tuple[Tensor, Tensor, Tensor]:
    """Lays another window over some of them, up to half and half. Only between windows that are both `allowed`.

    On its own training windows a teacher is certain, and certainty teaches little. On a movement nobody ever made it
    has to weigh one thing against another, and those doubts are what the student learns from. (B2)

    Returns the windows, which of them are blends, and the partner of each.
    """
    b, device = len(x), x.device
    partner = torch.randperm(b, device=device)
    blended = (torch.rand(b, device=device) < chance) & allowed & allowed[partner]
    share = (0.5 * torch.rand(b, device=device) * blended)[:, None, None]
    return torch.where(blended[:, None, None], b1.unit_gravity(torch.lerp(x, x[partner], share)), x), blended, partner


def softened(probability: Tensor, temperature: float) -> Tensor:
    """What `softmax(logits / temperature)` would have been, from the probabilities alone."""
    return (probability.clamp_min(1e-7).log() / temperature).softmax(dim=1)


def distill_names(logits: Tensor, probability: Tensor, temperature: float) -> Tensor:
    """`[B]` divergence of the student's softened names from the committee's, on the scale of a cross-entropy."""
    target = softened(probability, temperature)
    return (target * (target.clamp_min(1e-9).log() - (logits / temperature).log_softmax(dim=1))).sum(dim=1) * temperature**2


def relational(student: Tensor, teachers: Tensor) -> Tensor:
    """How far the cosines between all pairs of windows are from the committee's.

    The three families turned their embeddings every which way, but who is close to whom does not depend on that.
    """
    b = len(student)
    apart = (student @ student.T - teachers @ teachers.T).square()
    return (apart.sum() - apart.diagonal().sum()) / (b * (b - 1))


@dataclass
class Batch:
    x: Tensor  # [B, 9, 128]
    y: Tensor  # [B] class index, UNKNOWN_EXERCISE or NULL_INDEX
    lifting: Tensor  # [B] share of the window that is lifting
    counts: Tensor  # [B] 0 to 1, low where a still planted hand could be a pause or a hold
    real: Tensor  # [B] bool
    planted: Tensor  # [B] bool, a hand on the floor or a bar, in a set or in a hold
    still: Tensor  # [B] bool, a hold. The teachers take sways for sets, so here only the label is believed.


def lesson(student: nn.Module, teachers: Committee, batch: Batch, families: Tensor, args: argparse.Namespace) -> dict[str, Tensor]:
    """What the student is told about one batch: by the labels, and by the committee, by itself on blends."""
    y, unknown = batch.y, batch.y == UNKNOWN_EXERCISE
    x, blended, partner = blend_pairs(batch.x, ~batch.planted & ~unknown, args.match)
    with torch.no_grad():
        named, believed, cosines = teachers.judge(x, batch.real & (~blended | batch.real[partner]))
    logits, embedding, activity = student.logits(x)

    # 1. Names. Windows half in and half out of a set have no clear answer, and unclassed exercise has no name at all.
    clear = (0.25 + 0.75 * ((batch.lifting <= 0.3) | (batch.lifting >= 0.7)).float()) * batch.counts
    trust = torch.where(blended, 1.0, torch.where(unknown | batch.still, 0.0, args.trust))
    truth = F.one_hot(y.clamp_min(0), NUM_CLASSES).float() * (1 - args.smoothing) + args.smoothing / NUM_CLASSES
    told = -(truth * logits.log_softmax(dim=1)).sum(dim=1) * clear * ~unknown * (1 - trust)
    learnt = distill_names(logits, named, args.temperature) * torch.where(blended, 1.0, batch.counts) * trust
    # Unclassed exercise is still not "null", and the detector believes in an uneven set only if the model is sure of that.
    nameless = -torch.log1p(-logits.softmax(dim=1)[:, NULL_INDEX].clamp(max=1 - 1e-4)) * clear * unknown

    # 2. Activity. All exercise is lifting, with a class or without. The teachers missed some of the latter, so they
    # are not asked about it.
    target = torch.lerp(((batch.lifting - 0.3) / 0.4).clamp(0, 1), believed[:, 0], trust)
    miss = (torch.sigmoid(activity[:, 0]) - target).abs().detach()
    found = F.binary_cross_entropy_with_logits(activity[:, 0], target, reduction="none") * (0.5 + miss)
    settled = torch.where(blended | (batch.counts < 0.5), UNKNOWN_EXERCISE, y)
    return {
        "told": told.mean(),
        "learnt": learnt.mean(),
        "nameless": nameless.sum() / unknown.sum().clamp_min(1),
        "active": (found * torch.where(blended, 1.0, batch.counts)).mean(),
        "relational": relational(embedding.float(), cosines),
        "contrastive": b2.contrastive(embedding.float(), settled, families, 0.1),
    }


# MARK: Training


def train(args: argparse.Namespace) -> None:
    device = default_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    corpus, looks = load_corpus("train"), validation_looks(quick=True)
    people = {json.dumps(m["group"]) for n in ("recofit_val", "openreal_val") for m in read_manifest(HERE / "streams" / n)}
    if people & {json.dumps(g) for g in corpus.group.tolist()}:
        raise SystemExit("Somebody is in training and in validation")
    student, checkpoint = load_checkpoint(args.student)
    arch, kwargs = checkpoint["arch"], checkpoint["arch_kwargs"]
    weigh = {"told": 1.0, "learnt": 1.0, "nameless": args.nameless, "active": args.activity,
             "relational": args.relational, "contrastive": args.contrastive}  # fmt: skip

    with mps_training_lock(f"phasec-{arch}"):
        teachers = committee().to(device)
        cutter = b2.Cutter(corpus, device)
        student = student.to(device).train()
        for block in getattr(student, "blocks", ()):
            block.drop = args.drop
        average = b2.Average(student, args.ema)
        drawer = b2.Drawer(corpus, rng)
        families = b2.likeness(device, 2.0)
        real = np.isin(corpus.source, [b2.SOURCES.index(s) for s in ("recofit", "wisdm", "realdisp")])
        still = corpus.shows(*STILL_KINDS)
        roll = np.where(corpus.source == b2.SOURCES.index("recofit"), RECOFIT_ROLL_DEG, AugmentConfig().roll_deg)
        groups = [
            {"params": [p for p in student.parameters() if p.ndim >= 2], "weight_decay": args.decay},
            {"params": [p for p in student.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.98), fused=True)
        warmup = max(1, int(args.warmup * args.steps))

        def rate(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(args.steps - warmup, 1)))

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
        print(f"{arch}: {parameter_count(student):,} parameters on {device}, {len(corpus):,} windows", flush=True)
        results = {"start": gauge_all(average.model, looks, device)}
        mine_at = {max(1, int(f * args.steps)) for f in args.mine}
        every, began, best, best_state, best_step = math.ceil(args.steps / args.evaluations), time.monotonic(), -math.inf, None, 0

        def tensor(values: np.ndarray, kind: torch.dtype | None = None) -> Tensor:
            return torch.from_numpy(values).to(device, kind)

        for step in range(1, args.steps + 1):
            if step in mine_at:
                drawer.use(drawing_weights(corpus, args.pendulum, hardness(average.model, cutter, args.hard)))
                print(f"step {step}: looked for hard windows, {time.monotonic() - began:.0f} s", flush=True)
            row, start, y, lifting = drawer(args.batch)
            with torch.no_grad():
                y, lifting, held = tensor(y), tensor(lifting), tensor(still[row])
                set_of_planted = torch.isin(y, torch.tensor(PLANTED, device=device)) & (lifting > 0)
                x = alter(cutter(start, row), y, held, held | set_of_planted, tensor(roll[row], torch.float32), args.shallowest)
                counts = b1.decidable(y, lifting, b1.tilt_degrees(x), args.nothing, args.enough)
                batch = Batch(x, y, lifting, counts, tensor(real[row]), held | set_of_planted, held)
            parts = lesson(student, teachers, batch, families, args)
            loss = sum(weigh[k] * v for k, v in parts.items())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()
            schedule.step()
            average.update(student)
            if step == 100:
                print(f"{(time.monotonic() - began) * 10:.0f} ms a step", flush=True)
            if step % every == 0 or step == args.steps:
                results[str(step)] = found = gauge_all(average.model, looks, device)
                print(f"step {step} {time.monotonic() - began:.0f}s " + " ".join(f"{k} {v.item():.4f}" for k, v in parts.items()), flush=True)
                if not math.isfinite(loss.item()):
                    raise SystemExit("The loss is no longer a number")
                if overall(found) > best:
                    best, best_step = overall(found), step
                    best_state = {k: v.detach().cpu().clone() for k, v in average.model.state_dict().items()}
        last = average.model.cpu()
        del cutter, teachers, student
    print("\n" + table(results))
    settings = json.loads(json.dumps({k: v for k, v in vars(args).items() if k != "run"}, default=str))
    validation = {
        "script": "hillclimb/distill_champion.py", "settings": settings, "history": results, "best_step": best_step,
        "teachers": [str(m.path.relative_to(ML_ROOT)) for m in (*CORE, ANCHOR)],
    }  # fmt: skip
    save_checkpoint(args.out.with_stem(args.out.stem + "_last"), last, b2.TRAINED_ON, validation, arch=arch, arch_kwargs=kwargs)
    last.load_state_dict(best_state)
    save_checkpoint(args.out, last, b2.TRAINED_ON, validation, arch=arch, arch_kwargs=kwargs)
    print(f"Saved {args.out}, from step {best_step}")


# MARK: Finishing


def shift_heads(model: nn.Module, activity: float, names: dict[str, float]) -> None:
    """Adds to the activity logit and to the logits of some exercises, inside the weights."""
    with torch.no_grad():
        model.activity[-1].bias += activity
        for slug, amount in names.items():
            model.classifier.bias[index_of(slug)] += amount


def calibrate(args: argparse.Namespace) -> None:
    model, checkpoint = load_checkpoint(args.checkpoint)
    names = json.loads(args.class_shift)
    shift_heads(model, args.activity_shift, names)
    change = {"from": str(args.checkpoint), "activity_shift": args.activity_shift, "class_shift": args.class_shift}
    validation = checkpoint["validation"] | {"calibration": change}
    save_checkpoint(args.out, model, checkpoint["data"], validation, arch=checkpoint["arch"], arch_kwargs=checkpoint["arch_kwargs"])
    print(f"Saved {args.out}: {change}")


def average(args: argparse.Namespace) -> None:
    """The mean of two checkpoints of one lineage. Strangers do not average."""
    model, checkpoint = load_checkpoint(args.first)
    other, theirs = load_checkpoint(args.second)
    if (checkpoint["arch"], checkpoint["arch_kwargs"]) != (theirs["arch"], theirs["arch_kwargs"]):
        raise SystemExit("These two are not the same network")
    second = other.state_dict()
    model.load_state_dict(
        {k: torch.lerp(v, second[k], args.share) if v.is_floating_point() else v for k, v in model.state_dict().items()}
    )
    validation = {"average_of": [str(args.first), str(args.second)], "share_of_second": args.share}
    save_checkpoint(args.out, model, checkpoint["data"], validation, arch=checkpoint["arch"], arch_kwargs=checkpoint["arch_kwargs"])
    print(f"Saved {args.out}")


def compare(args: argparse.Namespace) -> None:
    device, looks = default_device(), validation_looks()
    with mps_training_lock("phasec-compare"):
        print(table({p.stem: gauge_all(load_checkpoint(p)[0].to(device), looks, device) for p in args.checkpoints}))


def score_ensemble(args: argparse.Namespace) -> None:
    """The committee through the live detector on validation streams, for the record of what distilling could reach.

    It is six times too big for the watch, so it is never written to the leaderboard. The anchor sits this one out,
    because the detector cannot tell it who is real.
    """
    import eval_e2e

    everyone = committee(anchor=False)
    eval_e2e.load_checkpoint = lambda path: (everyone, {"data": b2.TRAINED_ON, "arch": "committee"})
    settings = argparse.Namespace(
        tag=args.tag, checkpoint=CORE[0].path, mlpackage="auto", sharedcore=eval_e2e.SHARED_CORE, val_only=True,
        skip_tests=True, no_record=True, notes="B1 + B2 + B3",
    )  # fmt: skip
    record = eval_e2e.evaluate(settings)
    (eval_e2e.RUNS / record["run_id"] / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    print(eval_e2e.summary(record, eval_e2e.load_runs()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("cache").set_defaults(run=build_cache)
    p = commands.add_parser("probe-ensemble")
    p.set_defaults(run=probe)
    p.add_argument("--report", type=Path)
    t = commands.add_parser("train")
    t.set_defaults(run=train)
    t.add_argument("--student", type=Path, required=True, help="the checkpoint to start from")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=8e-4)
    t.add_argument("--decay", type=float, default=0.05)
    t.add_argument("--warmup", type=float, default=0.08)
    t.add_argument("--ema", type=float, default=0.999)
    t.add_argument("--seed", type=int, default=0, help="of the draws, never of who is held out")
    t.add_argument("--evaluations", type=int, default=6)
    t.add_argument("--match", type=float, default=0.45, help="share of windows blended for the committee to judge alone")
    t.add_argument("--trust", type=float, default=0.6, help="weight of the committee against the labels on plain windows")
    t.add_argument("--temperature", type=float, default=2.0)
    t.add_argument("--smoothing", type=float, default=0.04)
    t.add_argument("--nameless", type=float, default=0.3)
    t.add_argument("--activity", type=float, default=1.5)
    t.add_argument("--relational", type=float, default=10.0)
    t.add_argument("--contrastive", type=float, default=0.2)
    t.add_argument("--pendulum", type=float, default=2.5, help="share of steady swings among the simulator's rest")
    t.add_argument("--shallowest", type=float, default=6.5, help="degrees of tilt that a rep keeps when it is scaled down")
    t.add_argument("--nothing", type=float, default=4.5, help="degrees of tilt under which a planted window is left out")
    t.add_argument("--enough", type=float, default=6.0, help="degrees of tilt from which it counts in full")
    t.add_argument("--drop", type=float, default=0.1)
    t.add_argument("--mine", type=float, nargs="*", default=[0.0, 0.5], help="when to look for hard windows")
    t.add_argument("--hard", type=float, default=3.0)
    c = commands.add_parser("calibrate")
    c.set_defaults(run=calibrate)
    c.add_argument("--checkpoint", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--activity-shift", type=float, default=0.0)
    c.add_argument("--class-shift", default="{}", help="JSON of exercise ids and what to add to their logits")
    a = commands.add_parser("average")
    a.set_defaults(run=average)
    a.add_argument("first", type=Path)
    a.add_argument("second", type=Path)
    a.add_argument("--share", type=float, default=0.5, help="weight of the second")
    a.add_argument("--out", type=Path, required=True)
    o = commands.add_parser("compare")
    o.set_defaults(run=compare)
    o.add_argument("checkpoints", type=Path, nargs="+")
    e = commands.add_parser("score-ensemble")
    e.set_defaults(run=score_ensemble)
    e.add_argument("--tag", default="phasec-teachers")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
