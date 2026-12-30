"""Teaches the model your own reps, from the workouts your Apple Watch recorded, without forgetting everybody else's.

    uv run python hillclimb/finetune_watch.py --watch-dir data/watch               # in ml/: learn, check, and report
    uv run python hillclimb/finetune_watch.py --watch-dir data/watch --install     # and put it in the watch app if it passes
    uv run python hillclimb/finetune_watch.py --watch-dir data/watch --dry-run     # only read the files and take ten steps

It reads both exports, `kinetix-workout-*.csv` (Save Workout IMU) and `kinetix-imu-*.csv` (a recorded set). Rest between
sets, and sets that detection made up and you deleted, are labelled `null` in them and teach the model to stay quiet.

What keeps the other lifts safe:

1. **Replay.** Three quarters of every batch come from the training people of RecoFit, WISDM, RealDISP and the simulators.
2. **The old model as teacher.** On those windows the new one has to agree with it, embeddings included, so that what your
   watch has already learned about your exercises (`PersonalPrototypeStore`) still fits.
3. **An anchor.** Every weight is pulled back to where it was, the learning rate is low and the weights are averaged.
4. **Halfway back.** The result is blended with the old weights until windows it never trained on show no forgetting.
5. **The benchmark.** Size, speed, Core ML against PyTorch, the validation score and, before installing, all Swift tests.
   Nothing is installed unless everything passes, and the model that was there is kept next to the new one.

The recordings never leave this Mac. MM-Fit and the test people are never opened.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ML = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and importlib.util.find_spec("coremltools") is None:
    # Started from outside ml/, where uv does not know which packages this needs.
    os.execvp("uv", ["uv", "run", "--project", str(ML), "python", str(Path(__file__).resolve()), *sys.argv[1:]])

import argparse
import copy
import csv
import gc
import hashlib
import json
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field, fields
from datetime import datetime

import numpy as np
import torch
from corpus import Item, activity, labelled
from gpu_lock import mps_training_lock
from phased_curriculum import pieces_of
from torch.nn import functional as F

from kinetix_ml.datasets import CONTEXT, CSV_COLUMNS, HOP, MARGIN, SAMPLE_RATE, WINDOW, AugmentConfig, Recording, augment
from kinetix_ml.labels import NULL_INDEX, NUM_CLASSES, REPO_ROOT, UNKNOWN_EXERCISE, WATCH_RESOURCES, index_of, write_labels
from kinetix_ml.train import DEFAULT_CHECKPOINT, default_device, load_checkpoint, save_checkpoint

HERE = Path(__file__).resolve().parent
OUT = HERE / "candidates/watch"
REPLAY = HERE / "replay/finetune.npz"
JOBS = 4  # cores for the benchmark, so that the Mac stays usable meanwhile

# MARK: Reading the exports

MAX_GAP = 0.25  # seconds without a sample, after which the motion does not belong together
MOST_BAD_ROWS = 0.01
RATES = (40.0, 110.0)  # samples a second. The watch records 50.


class Unusable(ValueError):
    """Why a file cannot teach anything."""


def read_workout(path: Path) -> list[Item]:
    """One export as unbroken recordings at 50 Hz, with its sets and the rest in between.

    Raises:
        Unusable: with the reason, for a file that is empty, damaged or not an export at all.
    """
    try:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            names = reader.fieldnames or ()
            if not names:
                raise Unusable("the file is empty")
            if missing := [c for c in CSV_COLUMNS if c not in names]:
                raise Unusable(f"columns are missing: {', '.join(missing)}")
            rows = list(reader)
    except (UnicodeDecodeError, csv.Error) as error:
        raise Unusable(f"not a readable CSV ({error})") from error
    if not rows:
        raise Unusable("there are no samples in it")

    numbers, keys, reps = np.empty((len(rows), 10)), [], []
    good = np.zeros(len(rows), bool)
    for i, row in enumerate(rows):
        try:
            numbers[i] = [float(row[c]) for c in CSV_COLUMNS[:10]]
            rep = int(float(row["rep_index"] or 0))
        except (TypeError, ValueError):  # half a line, where a transfer broke off
            keys.append(("", ""))
            reps.append(0)
            continue
        good[i] = np.isfinite(numbers[i]).all()
        keys.append(((row["exercise_id"] or "").strip(), (row["set_id"] or "").strip()))
        reps.append(rep)
    if (~good).mean() > max(MOST_BAD_ROWS, 1.5 / len(rows)):
        raise Unusable(f"{(~good).sum()} of {len(rows)} lines are damaged")
    numbers, reps = numbers[good], np.array(reps)[good]
    keys = [k for k, ok in zip(keys, good, strict=True) if ok]
    t, channels = numbers[:, 0], numbers[:, 1:]
    if len(t) < WINDOW:
        raise Unusable(f"only {len(t)} samples, and the model needs {WINDOW} at once")
    step = np.diff(t)
    rate = 1 / max(float(np.median(step[step > 0])) if (step > 0).any() else np.inf, 1e-9)
    if not RATES[0] <= rate <= RATES[1]:
        raise Unusable(f"{rate:.0f} samples a second instead of 50")
    pull = float(np.median(np.linalg.norm(channels[:, 6:9], axis=1)))
    if not 0.8 <= pull <= 1.2:
        raise Unusable(f"gravity measures {pull:.2f} g, so the units or the columns are wrong")

    cuts = np.flatnonzero((step <= 0) | (step > MAX_GAP)) + 1
    items = []
    for number, (a, b) in enumerate(zip([0, *cuts], [*cuts, len(t)], strict=True)):
        if b - a < 2 or (t[b - 1] - t[a]) * SAMPLE_RATE < WINDOW:
            continue
        clock = np.arange(t[a], t[b - 1] + 1e-6, 1 / SAMPLE_RATE)
        x = np.stack([np.interp(clock, t[a:b], c) for c in channels[a:b].T], axis=1).astype(np.float32)
        length, sets, rest = len(x) / SAMPLE_RATE, [], []
        edges = [a, *(i for i in range(a + 1, b) if keys[i] != keys[i - 1]), b]
        for first, last in zip(edges, edges[1:], strict=False):
            exercise, set_id = keys[first]
            start = t[first] - t[a]
            end = min(t[last] - t[a] if last < b else length, length)
            if index_of(exercise) == NULL_INDEX:
                rest.append(activity(start, end, "rest"))
                continue
            slug = exercise if index_of(exercise) != UNKNOWN_EXERCISE else None
            sets.append(labelled(start, end, int(reps[first:last].max()), exercise, slug) | {"id": set_id})
        items.append(Item(f"{path.stem} part {number}", x, sets, path.stem, doing=rest))
    if not items:
        raise Unusable("the sensors stopped so often that nothing is left")
    return items


@dataclass
class Exports:
    items: list[Item] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)

    @property
    def sets(self) -> Counter:
        """Sets of each exercise. One that a sensor gap cut in two is still one."""
        return Counter(name for _, _, name in {(i.group, s["id"] or f"{i.name} {s['start']}", s["name"]) for i in self.items for s in i.sets})

    @property
    def unnamed(self) -> set[str]:
        return {s["name"] for i in self.items for s in i.sets if s["slug"] is None}

    @property
    def rest(self) -> list[float]:
        """Seconds of every stretch without a set that is long enough to learn from."""
        lengths = [d["end"] - d["start"] for i in self.items for d in i.doing]
        return [s for s in lengths if s * SAMPLE_RATE >= WINDOW]

    def summary(self) -> str:
        lines = [f"{len(self.files)} recordings, {sum(len(i.channels) for i in self.items) / SAMPLE_RATE / 60:.0f} minutes"]
        lines += [f"  {n:3d} × {name}" + (" (no class of its own, so it only teaches when you are lifting)" if name in self.unnamed else "")
                  for name, n in sorted(self.sets.items(), key=lambda kv: (-kv[1], kv[0]))]  # fmt: skip
        lines.append(f"  {len(self.rest):3d} × null, {sum(self.rest) / 60:.0f} minutes of rest and of sets you deleted")
        lines += [f"  left out {name}: {why}" for name, why in self.skipped.items()]
        return "\n".join(lines)


def read_exports(folder: Path) -> Exports:
    """Every CSV in the folder and below it. A file that is there twice counts once."""
    found, seen = Exports(), {}
    for path in sorted(folder.rglob("*.csv")):
        name = str(path.relative_to(folder))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            found.skipped[name] = f"the same as {seen[digest]}"
            continue
        try:
            items = read_workout(path)
        except Unusable as error:
            found.skipped[name] = str(error)
            continue
        seen[digest] = name
        found.items += items
        found.files.append(name)
    return found


# MARK: Windows


@dataclass
class Windows:
    x: np.ndarray  # [N, 9, 168] float16, with spare samples on both sides to stretch time into
    y: np.ndarray  # [N] class index, UNKNOWN_EXERCISE or NULL_INDEX
    lifting: np.ndarray  # [N] float32, share of the window that is lifting
    piece: np.ndarray  # [N] windows of one set, or of one stretch of rest, share a number

    def __len__(self) -> int:
        return len(self.y)

    def take(self, rows: np.ndarray) -> Windows:
        return Windows(**{f.name: getattr(self, f.name)[rows] for f in fields(self)})

    @property
    def seen(self) -> np.ndarray:
        """What the watch would show the model."""
        return self.x[:, :, MARGIN : MARGIN + WINDOW].astype(np.float32)


def cut(recordings: list[Recording], hop: int = HOP) -> Windows:
    x, y, lifting, piece = [], [], [], []
    for number, r in enumerate(recordings):
        padded = np.pad(r.channels, ((MARGIN, MARGIN), (0, 0)), mode="edge")
        for start in range(0, len(r.channels) - WINDOW + 1, hop):
            share = float(r.active[start : start + WINDOW].mean())
            x.append(padded[start : start + CONTEXT].T.astype(np.float16))
            y.append(int(r.label[r.active][0]) if share >= 0.5 else NULL_INDEX)
            lifting.append(share)
            piece.append(number)
    return Windows(
        np.stack(x) if x else np.zeros((0, 9, CONTEXT), np.float16), np.array(y, np.int64),
        np.array(lifting, np.float32), np.array(piece, np.int64),
    )  # fmt: skip


def watch_windows(items: list[Item]) -> Windows:
    """Every set with what came right before and after it, and the rest."""
    recordings: list[Recording] = []
    for item in items:
        recordings += pieces_of(item, source="watch")[0]
    # A second start for every window doubles the few real ones there are.
    return cut(recordings, hop=HOP // 2)


def held_out(windows: Windows, share: float, rng: np.random.Generator) -> np.ndarray:
    """`[N]` bool. The last set of every exercise with three or more, and some of the rest, to see whether it helps."""
    pieces = np.unique(windows.piece)
    lifts = {int(p): int(windows.y[(windows.piece == p) & (windows.lifting >= 0.5)][0])
             for p in pieces if (windows.lifting[windows.piece == p] >= 0.5).any()}  # fmt: skip
    chosen: list[int] = []
    for label in set(lifts.values()):
        mine = sorted(p for p, y in lifts.items() if y == label)
        if len(mine) >= 3:
            chosen += mine[-max(1, round(share * len(mine))) :]
    rest = [int(p) for p in pieces if int(p) not in lifts]
    if len(rest) >= 5:
        chosen += rng.choice(rest, max(1, round(share * len(rest))), replace=False).tolist()
    return np.isin(windows.piece, chosen)


def build_replay(count: int) -> Windows:
    """Windows of training people from every source, drawn as Phase D draws them. Takes half an hour the first time."""
    import distill_champion as phase_c
    import train_b2_conformer as b2
    import train_phased as phase_d

    if not (phase_d.CACHE / "train.npz").exists():
        print("Building the training corpus for replay. This happens once and takes about half an hour.", flush=True)
        if not (phase_c.CACHE / "train.npz").exists():
            phase_c.build_cache(argparse.Namespace())
        phase_d.build_cache(argparse.Namespace())
    corpus = phase_d.load_corpus("train")
    weights = phase_d.drawing_weights(corpus, argparse.Namespace(pendulum=2.5, stretch=1.0, early=2.5))
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(len(corpus), min(count, int((weights > 0).sum())), replace=False, p=weights))
    reach = np.arange(CONTEXT) - MARGIN
    at = np.clip(corpus.start[rows][:, None] + reach, corpus.low[rows][:, None], corpus.high[rows][:, None] - 1)
    windows = Windows(corpus.signal[at].transpose(0, 2, 1), corpus.y[rows], corpus.lifting[rows].astype(np.float32), rows)
    real = np.isin(corpus.source[rows], [b2.SOURCES.index(s) for s in ("recofit", "wisdm", "realdisp")]).mean()
    print(f"{len(rows):,} windows to replay, {100 * real:.0f}% of them from real people", flush=True)
    del corpus, weights  # several gigabytes that nothing after this needs
    gc.collect()
    return windows


def load_replay(count: int) -> Windows:
    if REPLAY.exists():
        with np.load(REPLAY) as f:
            return Windows(**{k: f[k] for k in f.files})
    windows = build_replay(count)
    REPLAY.parent.mkdir(parents=True, exist_ok=True)
    np.savez(REPLAY, **vars(windows))
    return windows


# MARK: Learning


@dataclass(frozen=True)
class Settings:
    steps: int = 1200
    batch: int = 256
    watch_share: float = 0.25  # of every batch
    rest_share: float = 0.4  # of the watch's part
    lr: float = 1e-4
    ema: float = 0.995
    anchor: float = 2e-3  # pull of the old weights, on the sum of squared distances
    agree: float = 1.0  # weight of the old model's opinion on replayed windows
    embedding: float = 2.0
    seed: int = 0


# Your watch sits on your wrist the way it sits, so your own windows are changed less than those of strangers.
OWN = AugmentConfig(roll_deg=8, tilt_deg=4, tempo=(0.88, 1.14), amplitude=(0.92, 1.08))


def watch_weights(windows: Windows, rest_share: float) -> np.ndarray:
    """Every exercise counts alike however many sets of it there are, and rest gets its own share."""
    weights = np.zeros(len(windows))
    labels = [int(y) for y in np.unique(windows.y)]
    lifts = [y for y in labels if y != NULL_INDEX]
    for y in labels:
        mine = windows.y == y
        share = (rest_share if lifts else 1.0) if y == NULL_INDEX else (1 - rest_share * (NULL_INDEX in labels)) / len(lifts)
        weights[mine] = share / mine.sum()
    return weights / weights.sum()


def finetune(base: torch.nn.Module, watch: Windows, replay: Windows, settings: Settings, device: str) -> torch.nn.Module:
    """A copy of `base` that also knows the watch's windows. Batch normalisation keeps the statistics it has."""
    torch.manual_seed(settings.seed)
    rng = np.random.default_rng(settings.seed)
    teacher = copy.deepcopy(base).to(device).eval().requires_grad_(False)
    student = copy.deepcopy(base).to(device).requires_grad_(True)
    student.eval()  # a few people's batches would throw the statistics off, and dropout adds nothing at this pace
    average = copy.deepcopy(student).requires_grad_(False)
    home = {k: p.detach().clone() for k, p in student.named_parameters()}
    optimizer = torch.optim.AdamW(student.parameters(), lr=settings.lr, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, settings.lr, total_steps=settings.steps + 1, pct_start=0.1)
    own = max(1, round(settings.watch_share * settings.batch))
    chance = watch_weights(watch, settings.rest_share)

    for step in range(1, settings.steps + 1):
        mine, theirs = rng.choice(len(watch), own, p=chance), rng.integers(0, len(replay), settings.batch - own)
        x = torch.cat([
            augment(torch.from_numpy(watch.x[mine].astype(np.float32)).to(device), OWN),
            augment(torch.from_numpy(replay.x[theirs].astype(np.float32)).to(device)),
        ])  # fmt: skip
        y = torch.from_numpy(np.concatenate([watch.y[mine], replay.y[theirs]])).to(device)
        lifting = torch.from_numpy(np.concatenate([watch.lifting[mine], replay.lifting[theirs]])).to(device)
        old = torch.arange(len(x), device=device) >= own
        with torch.no_grad():
            names, place, believed = teacher.logits(x)
        logits, embedding, active = student.logits(x)

        known = (y != UNKNOWN_EXERCISE).float() * (0.25 + 0.75 * ((lifting <= 0.3) | (lifting >= 0.7)).float())
        truth = F.one_hot(y.clamp_min(0), NUM_CLASSES).float() * 0.96 + 0.04 / NUM_CLASSES
        told = (-(truth * logits.log_softmax(dim=1)).sum(dim=1) * known).mean()
        kept = F.kl_div(logits.log_softmax(dim=1), names.log_softmax(dim=1), reduction="none", log_target=True).sum(dim=1)
        target = ((lifting - 0.3) / 0.4).clamp(0, 1)
        target = torch.where(old, 0.5 * target + 0.5 * torch.sigmoid(believed[:, 0]), target)
        loss = (
            told + settings.agree * (kept * old).mean()
            + F.binary_cross_entropy_with_logits(active[:, 0], target)
            + settings.embedding * (1 - (embedding * place).sum(dim=1)).mean()
            + settings.anchor * sum((p - home[k]).square().sum() for k, p in student.named_parameters())
        )  # fmt: skip
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            decay = min(settings.ema, (1 + step) / (10 + step))
            for a, p in zip(average.parameters(), student.parameters(), strict=True):
                a.lerp_(p, 1 - decay)
        if step % 200 == 0 or step == settings.steps:
            print(f"  step {step}: {loss.item():.3f}, of it names {told.item():.3f}", flush=True)
    return average.cpu().eval()


@torch.no_grad()
def look(model: torch.nn.Module, windows: Windows, device: str) -> dict[str, float]:
    """How often lifts get their name and are noticed, how often rest is taken for lifting, and how sure it is of the truth."""
    model = model.to(device).eval()
    names, active = [], []
    seen = windows.seen
    for i in range(0, len(seen), 2048):
        out = model(torch.from_numpy(seen[i : i + 2048]).to(device))
        names.append(out.class_logits.log_softmax(dim=1).cpu())
        active.append(out.active_prob[:, 0].cpu())
    model.cpu()
    p, on = torch.cat(names).numpy(), torch.cat(active).numpy()
    clear = (windows.lifting <= 0.02) | (windows.lifting >= 0.98)
    named, rest, lifts = clear & (windows.y > NULL_INDEX), clear & (windows.y == NULL_INDEX), clear & (windows.y != NULL_INDEX)
    result = {}
    if named.any():
        truth = windows.y[named]
        result["named right"] = float((p[named][:, 1:].argmax(axis=1) + 1 == truth).mean())
        result["surprise"] = float(-p[named][np.arange(len(truth)), truth].mean())
    if lifts.any():
        result["noticed"] = float((on[lifts] >= 0.5).mean())
    if rest.any():
        result["false alarms"] = float((on[rest] >= 0.5).mean())
    return result


def between(old: torch.nn.Module, new: torch.nn.Module, share: float) -> torch.nn.Module:
    model, theirs = copy.deepcopy(old), new.state_dict()
    model.load_state_dict({k: torch.lerp(v, theirs[k], share) if v.is_floating_point() else v for k, v in old.state_dict().items()})
    return model


def forgot(before: dict[str, float], after: dict[str, float]) -> bool:
    """On windows of other people. Small enough to miss is small enough to accept."""
    return (
        after["named right"] < before["named right"] - 0.004 or after["noticed"] < before["noticed"] - 0.006
        or after["false alarms"] > before["false alarms"] + 0.004 or after["surprise"] > before["surprise"] + 0.03
    )  # fmt: skip


def settle(base: torch.nn.Module, tuned: torch.nn.Module, memory: Windows, device: str) -> tuple[torch.nn.Module, float]:
    """As far toward the tuned weights as the other lifts allow."""
    before = look(base, memory, device)
    for share in (1.0, 0.75, 0.5, 0.35, 0.2):
        model = between(base, tuned, share)
        if not forgot(before, look(model, memory, device)):
            return model, share
    return copy.deepcopy(base), 0.0


# MARK: Checking


def export(checkpoint: Path, folder: Path) -> Path:
    """The Core ML package next to its checkpoint. The benchmark compares the two."""
    from kinetix_ml.export_coreml import LABELS_NAME, MODEL_NAME, convert, describe_data, verify_interface

    model, saved = load_checkpoint(checkpoint)
    package = folder / MODEL_NAME
    if package.exists():
        shutil.rmtree(package)
    converted = convert(model, describe_data(saved["data"]))
    verify_interface(converted)
    converted.save(str(package))
    write_labels(folder / LABELS_NAME)
    return package


def benchmark(tag: str, checkpoint: Path, package: str) -> dict:
    """`eval_e2e.py --val-only`, off the leaderboard, because a personal model competes with nobody."""
    import eval_e2e

    settings = argparse.Namespace(
        tag=tag, checkpoint=checkpoint, mlpackage=package, sharedcore=eval_e2e.SHARED_CORE, val_only=True,
        skip_tests=True, no_record=True, notes="personal fine-tune", jobs=JOBS,
    )  # fmt: skip
    record = eval_e2e.evaluate(settings)
    (eval_e2e.RUNS / record["run_id"] / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def objections(new: dict, old: dict) -> list[str]:
    """Why the new model may not be installed. `old` is the same run with the model it would replace."""
    wrong = [f"the {k} gate fails" for k, v in new["gates"].items() if v is False]
    a, b = new["parts"], old["parts"]
    for name, key, slack in (
        ("RecoFit", "recofit_e2e", 0.015), ("naming the 31 lifts", "vgym_all31_set_top1", 0.01),
        ("strict push-ups, pull-ups and dips", "strict_fixed_hand_recall", 0.0141),
        ("few-shot naming", "vgym_few_shot", 0.01),
    ):  # fmt: skip
        if a[key] < b[key] - slack:
            wrong.append(f"{name} fell from {100 * b[key]:.1f}% to {100 * a[key]:.1f}%")
    if new["composite_score"] < old["composite_score"] - 1:
        wrong.append(f"the validation score fell from {old['composite_score']:.2f} to {new['composite_score']:.2f}")
    for name, stream, slack in (("everyday life", "openreal_val", 0.0), ("the gym", "recofit_val", 0.2)):
        x, y = new["streams"][stream]["false_per_hour"], old["streams"][stream]["false_per_hour"]
        if x > y + slack:
            wrong.append(f"false sets in {name} rose from {y:.2f} to {x:.2f} an hour")
    x, y = (r["streams"]["strict"]["hold_false_open_rate"] for r in (new, old))
    if x > y:
        wrong.append(f"planks and hangs shown as sets rose from {100 * y:.0f}% to {100 * x:.0f}%")
    return wrong


def swift_tests(package: Path) -> tuple[bool, str]:
    """All OpenWatchIMU tests with this package in models/, in a copy, so the repo itself is not touched."""
    import eval_e2e

    with tempfile.TemporaryDirectory(prefix="kinetix-install-") as folder:
        core, resources = Path(folder) / "swift", Path(folder) / "models"
        shutil.copytree(REPO_ROOT / "swift", core, ignore=shutil.ignore_patterns(".build", ".swiftpm"))
        resources.mkdir(parents=True)
        shutil.copytree(package, resources / package.name)
        write_labels(resources / "class_labels.json")
        return eval_e2e._tests(["swift", "test", "--package-path", str(core)])


def install(package: Path, checkpoint: Path, resources: Path = WATCH_RESOURCES, current: Path = DEFAULT_CHECKPOINT) -> Path:
    """Swaps package and checkpoint together and returns the folder with the old ones."""
    kept = checkpoint.parent / "replaced"
    kept.mkdir(parents=True, exist_ok=True)
    target, incoming = resources / package.name, resources / f".{package.name}.incoming"
    if incoming.exists():
        shutil.rmtree(incoming)
    shutil.copytree(package, incoming)
    if current.exists():
        shutil.copy2(current, kept / current.name)
    if target.exists():
        if (kept / target.name).exists():
            shutil.rmtree(kept / target.name)
        shutil.move(target, kept / target.name)
    incoming.rename(target)
    write_labels(resources / "class_labels.json")
    current.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, current)
    return kept


# MARK: Command


def percent(result: dict[str, float]) -> str:
    return ", ".join(f"{k} {100 * v:.1f}%" for k, v in result.items() if k != "surprise") or "nothing to measure"


def found_folder(folder: Path) -> Path:
    """`data/watch` means the one in ml/, wherever this is started."""
    return folder if folder.is_absolute() or folder.is_dir() else ML / folder


def run(args: argparse.Namespace) -> int:
    folder = found_folder(args.watch_dir)
    if not folder.is_dir():
        raise SystemExit(f"{folder} does not exist")
    exports = read_exports(folder)
    print(exports.summary(), flush=True)
    if not exports.items:
        raise SystemExit(f"No usable recordings in {folder}. AirDrop or copy the kinetix-*.csv files from the iPhone there.")
    windows = watch_windows(exports.items)
    if not len(windows):
        raise SystemExit("No set and no stretch of rest is as long as one window of 2.6 s")
    base, checkpoint = load_checkpoint(args.checkpoint)
    device, rng = default_device(), np.random.default_rng(0)
    apart = held_out(windows, args.hold_out, rng)
    learn, own = windows.take(np.flatnonzero(~apart)), windows.take(np.flatnonzero(apart))
    print(f"{len(learn):,} windows to learn from, {len(own):,} kept apart to check with", flush=True)

    with mps_training_lock("finetune-watch"):
        replay = load_replay(args.replay)
        order = rng.permutation(len(replay))
        memory, replay = replay.take(order[: len(order) // 6]), replay.take(order[len(order) // 6 :])
        settings = Settings(steps=10 if args.dry_run else args.steps, lr=args.lr, seed=args.seed)
        tuned = finetune(base, learn, replay, settings, device)
        model, share = settle(base, tuned, memory, device)
        print(f"Kept {100 * share:.0f}% of the change")
        for name, part in (("Your sets that it never saw", own), ("Your sets that it learned from", learn), ("Other people", memory)):
            if len(part):
                print(f"{name}: {percent(look(base, part, device))}\n{'':4s}now: {percent(look(model, part, device))}")
    if args.dry_run:
        print("Dry run: nothing was saved.")
        return 0
    if share == 0:
        print("Every version that knew your sets had forgotten others, so the old model stays.")
        return 1

    out = OUT / f"{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    path = out / "encoder.pt"
    data = dict(checkpoint["data"]) | {"watch": str(args.watch_dir)}
    sets = dict(exports.sets)
    validation = {"script": "hillclimb/finetune_watch.py", "from": str(args.checkpoint), "sets": sets, "share": share,
                  "settings": vars(settings)}  # fmt: skip
    save_checkpoint(path, model, data, validation, arch=checkpoint["arch"], arch_kwargs=checkpoint["arch_kwargs"])
    package = export(path, out)
    print("Running the validation benchmark on the old model and the new one, about two minutes each", flush=True)
    old, new = benchmark("watch-before", args.checkpoint, "auto"), benchmark("watch-after", path, str(package))
    wrong = objections(new, old)
    print(f"Validation score {old['composite_score']:.2f} -> {new['composite_score']:.2f}, {new['package']['megabytes']:.2f} MB, "
          f"{new['latency']['inferMedian']:.2f} ms, {max(new['pytorch_coreml_difference'].values(), default=np.nan):.4f} from PyTorch")  # fmt: skip
    if not wrong and args.install:
        print("Running the Swift tests with it", flush=True)
        passed, said = swift_tests(package)
        if not passed:
            wrong.append(f"Swift tests: {said}")
    if wrong:
        print("Not good enough to install:\n" + "\n".join(f"  {w}" for w in wrong) + f"\nIt is in {out}")
        return 1
    if not args.install:
        print(f"It passes. It is in {out}\nRun this again with --install, or with --install-from {out}, to put it in the app.")
        return 0
    kept = install(package, path)
    print(f"Installed in {WATCH_RESOURCES}. Build the watch app to use it. The model it replaced is in {kept}")
    return 0


def install_from(folder: Path) -> int:
    """Installs what an earlier run left in `folder`, after the same checks."""
    package, path = folder / "ExerciseEncoder.mlpackage", folder / "encoder.pt"
    if not package.is_dir() or not path.exists():
        raise SystemExit(f"{folder} holds no fine-tuned model")
    old, new = benchmark("watch-before", DEFAULT_CHECKPOINT, "auto"), benchmark("watch-after", path, str(package))
    wrong = objections(new, old)
    if not wrong:
        passed, said = swift_tests(package)
        wrong += [] if passed else [f"Swift tests: {said}"]
    if wrong:
        print("Not installed:\n" + "\n".join(f"  {w}" for w in wrong))
        return 1
    print(f"Installed. The model it replaced is in {install(package, path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--watch-dir", type=Path, default=Path("data/watch"), help="folder of kinetix-*.csv exports")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="the model to start from")
    parser.add_argument("--install", action="store_true", help="put the result in the watch app if it passes every check")
    parser.add_argument("--install-from", type=Path, metavar="FOLDER", help="check and install what an earlier run made")
    parser.add_argument("--dry-run", action="store_true", help="read the files and take ten steps, and save nothing")
    parser.add_argument("--steps", type=int, default=Settings.steps)
    parser.add_argument("--lr", type=float, default=Settings.lr)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hold-out", type=float, default=0.15, help="share of the sets to check with instead of learning")
    parser.add_argument("--replay", type=int, default=60_000, help="windows of other people to keep in mind")
    args = parser.parse_args()
    began = time.monotonic()
    code = install_from(args.install_from) if args.install_from else run(args)
    print(f"{(time.monotonic() - began) / 60:.0f} minutes")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
