"""Scores a model and the live Swift detector together, the way they run on the watch, and keeps the leaderboard.

    uv run python hillclimb/eval_e2e.py --tag my-idea --checkpoint checkpoints/encoder.pt --mlpackage auto --val-only
    uv run python hillclimb/eval_e2e.py --tag my-idea --checkpoint checkpoints/encoder.pt

Tune with --val-only. It never opens MM-Fit or any other test stream. Run the full benchmark only for a model that
is finished, because every look at the test makes it a little less blind.

Every run also replays short sets, with the model as it is and with a model that hesitates (see "Short sets" below).
That is a diagnosis: it is printed, kept under "short_sets" and never counts towards the score. The same goes for the
sets of one person with a real Apple Watch, kept under "real_watch" (see "Real Apple Watch" below).

See README.md for what the numbers mean.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import scoring
from corpus import RATE, Item, activity, exists, fingerprint, labelled, read_items, read_manifest
from kinetix_ml import benchmark
from kinetix_ml.datasets import WINDOW, Recording, WindowSet, build_windows
from kinetix_ml.evaluate import few_shot
from kinetix_ml.labels import ML_ROOT, NULL_INDEX, REPO_ROOT, WATCH_RESOURCES, index_of, write_labels
from kinetix_ml.metrics import predict, score
from kinetix_ml.train import DEFAULT_CHECKPOINT, default_device, load_checkpoint
from prepare_streams import SPLIT_SEED, STREAMS, build, builders
from strict_suite import (
    BARS,
    DIPS,
    FLOOR,
    HANG,
    PULL_UPS,
    PUSH_UPS,
    STAND,
    SWINGS,
    Grip,
    Path as WristPath,
    get_into_position,
    get_out,
    roll_for,
)

HERE = Path(__file__).resolve().parent
LEADERBOARD = HERE / "leaderboard.json"
LEADERBOARD_PAGE = HERE / "LEADERBOARD.md"
RUNS = HERE / "runs"
REPLAY = REPO_ROOT / "swift"
SHARED_CORE = REPO_ROOT / "swift"
VIRTUAL_GYM = ML_ROOT / "data/virtual_gym"

# Beyond the ones with a role in the composite.
EXTRA_STREAMS = {scoring.FULL: ("recofit_null",), scoring.VAL: ()}


def stream_paths(mode: str) -> dict[str, Path]:
    """Every stream of this kind of run that exists, by name."""
    names = (*scoring.ROLES[mode].values(), *EXTRA_STREAMS[mode])
    paths = {n: VIRTUAL_GYM / n.replace("vgym_", "episodes_") if n.startswith("vgym_") else STREAMS / n for n in names}
    return {n: p for n, p in paths.items() if exists(p)}


# MARK: Swift


def run(command: list[str | Path], what: str, env: dict[str, str] | None = None) -> str:
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True, env=env)
    if done.returncode != 0:
        errors = [line for line in (done.stdout + done.stderr).splitlines() if "error" in line.lower()]
        tail = "\n".join(errors[:20]) or (done.stdout + done.stderr)[-3000:]
        raise SystemExit(f"{what} failed:\n{tail}")
    return done.stdout


@contextmanager
def locked(path: Path) -> Iterator[None]:
    """One process at a time, because several agents climb at once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def scratch_path(shared_core: Path, kind: str) -> Path:
    # A build folder for each copy of SharedCore, so that two of them never mix.
    return REPLAY / ".build" / f"{kind}-{hashlib.sha256(str(shared_core).encode()).hexdigest()[:8]}"


def build_replay(shared_core: Path, into: Path) -> Path:
    """Builds KinetixReplay against this SharedCore and copies it out, so a later build cannot change this run."""
    scratch = scratch_path(shared_core, "replay")
    env = os.environ | {"KINETIX_SHAREDCORE": str(shared_core)}
    options = ["-c", "release", "--package-path", REPLAY, "--scratch-path", scratch, "--manifest-cache", "none"]
    with locked(scratch.with_suffix(".lock")):
        run(["swift", "build", *options], "Building KinetixReplay", env)
        products = Path(run(["swift", "build", *options, "--show-bin-path"], "Finding KinetixReplay", env).strip())
        into.mkdir(parents=True, exist_ok=True)
        shutil.copy2(products / "KinetixReplay", into)
        for bundle in products.glob("*.bundle"):
            shutil.copytree(bundle, into / bundle.name, dirs_exist_ok=True)
    return into / "KinetixReplay"


def test_shared_core(shared_core: Path) -> tuple[bool, str]:
    scratch = scratch_path(shared_core, "tests")
    with locked(scratch.with_suffix(".lock")):
        return _tests(["swift", "test", "--package-path", str(shared_core), "--scratch-path", str(scratch)])


def test_python() -> tuple[bool, str]:
    return _tests([sys.executable, "-m", "pytest", "-q", str(ML_ROOT / "tests")])


def _tests(command: list[str]) -> tuple[bool, str]:
    done = subprocess.run(command, capture_output=True, text=True, cwd=ML_ROOT)
    lines = [x for x in (done.stdout + done.stderr).splitlines() if x.strip()]
    telling = [x for x in lines if "passed" in x or "failed" in x or "error:" in x]
    result = (telling or lines or ["no output"])[-1].strip()
    if done.returncode != 0:
        # Names, because the broken test is often in somebody else's unfinished work.
        named = [x.strip() for x in lines if x.startswith(("FAILED", "ERROR")) or ("error:" in x and x != result)]
        result = "; ".join([result, *named[:5]])[:1500]
    return done.returncode == 0, result


def fingerprint_tree(folder: Path, patterns: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for path in sorted({p for pattern in patterns for p in folder.rglob(pattern) if p.is_file()}):
        digest.update(str(path.relative_to(folder)).encode() + path.read_bytes())
    return digest.hexdigest()[:16]


# MARK: Model


def package_model(argument: str, model, checkpoint: dict, scratch: Path) -> tuple[Path, Path]:
    """The .mlpackage to score and its labels. "auto" converts the checkpoint, and leaves the app alone."""
    if argument != "auto":
        package = Path(argument).resolve()
        if not package.is_dir():
            raise SystemExit(f"{package} does not exist. Pass --mlpackage auto to convert the checkpoint.")
        labels = package.parent / "class_labels.json"
        # A copy, because coremltools rewrites the manifest of a package by merely opening it.
        copy = scratch / package.name
        shutil.copytree(package, copy)
        return copy, labels if labels.exists() else WATCH_RESOURCES / "class_labels.json"
    from kinetix_ml.export_coreml import MODEL_NAME, convert, describe_data

    package, labels = scratch / MODEL_NAME, scratch / "class_labels.json"
    convert(model, describe_data(checkpoint["data"])).save(str(package))
    write_labels(labels)
    return package, labels


def compile_model(package: Path, into: Path) -> Path:
    into.mkdir(parents=True, exist_ok=True)
    run(["xcrun", "coremlcompiler", "compile", package, into], f"Compiling {package.name}")
    return into / f"{package.stem}.mlmodelc"


def compare_with_pytorch(model, package: Path, windows: np.ndarray) -> tuple[dict[str, float], str | None]:
    """The largest difference of each output, and what is wrong with the interface if anything is."""
    import coremltools as ct

    from kinetix_ml.export_coreml import parity, verify_interface

    converted = ct.models.MLModel(str(package))
    try:
        verify_interface(converted)
    except ValueError as error:
        return {}, str(error)
    return parity(model, converted, windows), None


def training_leaks(data: dict) -> list[str]:
    """Reasons why this checkpoint may have trained on people it is scored on."""
    leaks = []
    if data.get("mmfit"):
        leaks.append("trained on MM-Fit, the blind test")
    if data.get("recofit") and data.get("seed", SPLIT_SEED) != SPLIT_SEED:
        leaks.append(f"seed {data['seed']} divides RecoFit differently, so test people were in training")
    return leaks


# MARK: Windows

NULL_HOP = 100  # rest is long and much alike


def stream_windows(prefix: Path) -> WindowSet:
    """Every window of every set, and one every two seconds from the free time in between."""
    lifting, resting = [], []
    for m, x in read_items(prefix):
        spans = sorted((s["start"], s["end"], index_of(s["slug"] or "?")) for s in m["sets"])
        busy = sorted([(a, b) for a, b, _ in spans] + [tuple(i) for i in m["ignore"]])
        for a, b, label in spans:
            part = np.array(x[int(a * RATE) : int(b * RATE)])
            lifting.append(Recording.uniform(part, label, True, m["group"], prefix.name))
        edge, length = 0.0, m["count"] / RATE
        for a, b in [*busy, (length, length)]:
            if (a - edge) * RATE >= WINDOW:
                part = np.array(x[int(np.ceil(edge * RATE)) : int(a * RATE)])
                resting.append(Recording.uniform(part, NULL_INDEX, False, m["group"], prefix.name))
            edge = max(edge, b)
    return WindowSet.concat([build_windows(lifting), build_windows(resting, hop=NULL_HOP)])


def window_scores(model, paths: dict[str, Path]) -> tuple[dict[str, dict], dict[str, tuple[float | None, int]]]:
    results, prototypes = {}, {}
    for name, prefix in paths.items():
        windows = stream_windows(prefix)
        result = score(predict(model, windows), windows)
        result.pop("per_exercise", None)
        prototypes[name] = few_shot(model, windows), few_shot_trials(prefix)
        results[name] = result | dict(zip(("few_shot_set_accuracy", "few_shot_sets"), prototypes[name], strict=True))
    return results, prototypes


def few_shot_trials(prefix: Path) -> int:
    """Sets behind the few-shot accuracy: those left over once each person's first set of an exercise is taken."""
    people: dict[str, list[str]] = {}
    for m in read_manifest(prefix):
        people.setdefault(m["group"], []).extend(s["slug"] for s in m["sets"] if s["slug"])
    return sum(len(sets) - len(set(sets)) for sets in people.values() if len(set(sets)) > 1)


# MARK: Short sets

# Three pull-ups are over in five seconds, and the other streams hardly have any set that short. `short` is made up, from
# standing to standing: pull-ups in three grips, push-ups, dips and heavy barbell lifts at every pace, together with what
# must not be logged, one or two reps and swinging from the bar. `short_real` cuts the long sets of RecoFit's validation
# people down to 3 to 6 reps. No test person is in either, so full runs may show them too.

# Logits taken off the model's activity, as KinetixReplay does with --doubt. A stranger's form looks like that to it.
DOUBT = 2.0

SHORT_REPS = (3, 4, 5)
PLANTED = {  # posture, grips, degrees of lean, seconds of a brisk, normal, strict and tiring rep
    "pull-up": (HANG, (PULL_UPS[0], PULL_UPS[1], PULL_UPS[3]), (9, 14, 20, 28), (1.4, 2.2, 3.5, 2.0)),
    "push-up": (FLOOR, PUSH_UPS[:2], (10, 15, 20, 26), (1.2, 1.9, 3.4, 1.7)),
    "tricep-dip": (BARS, DIPS, (13, 18, 24, 30), (1.3, 2.0, 3.4, 1.8)),
}
PACES = {"brisk": 1.0, "normal": 1.0, "strict": 1.0, "tiring": 1.35}  # how much longer the last rep takes than the first
# Angle of the forearm, seconds of rest between reps, and the way to the middle of a rep: metres forward and up, radians.
BARBELL = {
    "barbell-bench-press": (np.pi, 0.1, (0.05, -0.38, -0.12)),
    "barbell-overhead-press": (np.pi - 0.3, 0.2, (0.08, 0.48, 0.25)),
    "barbell-back-squat": (2.5, 0.4, (0.05, -0.5, 0.3)),
    "barbell-deadlift": (0.12, 0.6, (-0.05, 0.52, -0.1)),
    "barbell-bicep-curl": (0.12, 0.1, None),
}
BARBELL_PACES = {"heavy": (2.6, 1.0), "grinding": (2.4, 1.5)}


def tempos(path: WristPath, reps: int, seconds: float, last: float) -> np.ndarray:
    return seconds * np.linspace(1, last, reps) * path.rng.uniform(0.95, 1.05, reps)


def bump(path: WristPath, seconds: float, rest: float, turn: float) -> np.ndarray:
    """From 0 to 1 and back, then a moment of rest. `turn` is the share of the time until the turning point."""
    p = np.minimum(path._clock(seconds + rest) / seconds, 1)
    return 0.5 - 0.5 * np.cos(np.pi * np.where(p < turn, p / turn, (1 - p) / (1 - turn)))


def standing(seed: int, walks_up: bool) -> WristPath:
    path = WristPath(seed)
    path.rest(3)
    if walks_up:
        path.walk(5)
        path.rest(1)
    return path


def walk_off(path: WristPath) -> None:
    path.rest(path.rng.uniform(2, 3))
    path.walk(7)
    path.rest(7)


def planted_set(path: WristPath, slug: str, grip: Grip, degrees: float, rep_seconds: np.ndarray) -> tuple[float, float]:
    posture = PLANTED[slug][0]
    # The watch sits a little differently on every wrist, and so do the hands on the bar.
    get_into_position(path, posture, roll_for(posture, grip) + np.deg2rad(path.rng.uniform(-25, 25)))
    path.rest(path.rng.uniform(1.5, 2.5))
    start = path.seconds
    for seconds in rep_seconds:
        lean = np.deg2rad(degrees) * path.rng.uniform(0.88, 1.12) * path.direction
        path.planted(lean * bump(path, seconds * 0.93, seconds * 0.07, 0.45 if slug == "pull-up" else 0.55))
    end = path.seconds
    path.rest(path.rng.uniform(0.3, 1.0))
    get_out(path, posture)
    return start, end


def barbell_set(path: WristPath, slug: str, rep_seconds: np.ndarray) -> tuple[float, float]:
    angle, rest, way = BARBELL[slug]
    roll = np.deg2rad(path.rng.uniform(-25, 25)) + (np.pi / 2 if slug == "barbell-deadlift" else 0)
    path.move(angle, roll, 0.3, 0.2 if angle > 2 else -0.2, 1.4)
    path.rest(path.rng.uniform(1.5, 2.5))
    start = path.seconds
    for seconds in rep_seconds:
        s = bump(path, seconds, rest, 0.55) * path.rng.uniform(0.94, 1.06)
        if way:
            path._swing(*(part * s for part in way))
        else:  # the forearm turns about the elbow
            a0, a = path.now[2], path.now[2] + 2.1 * s
            path._swing(0.27 * (np.sin(a) - np.sin(a0)), -0.27 * (np.cos(a) - np.cos(a0)), a - a0)
    end = path.seconds
    path.rest(path.rng.uniform(0.4, 1.0))
    path.move(STAND, 0, -0.3, -0.2 if angle > 2 else 0.2, 1.3)
    return start, end


def short_items() -> list[Item]:
    items: list[Item] = []

    def add(kind: str, slug: str, reps: int, lift: Callable[[WristPath], tuple[float, float]]) -> None:
        path = standing(5000 + len(items), walks_up=len(items) % 2 == 1)
        start, end = lift(path)
        walk_off(path)
        name, x = f"{len(items)} {slug} {kind} x{reps}", path.record(path.rng.uniform(0.4, 0.8))
        if reps >= min(SHORT_REPS):
            items.append(Item(name, x, [labelled(start, end, reps, f"{slug} {kind}", slug)]))
        else:
            items.append(Item(name, x, doing=[activity(start - 1, end + 1, f"{reps} of {slug}")]))

    for slug, (_, grips, leans, seconds) in PLANTED.items():
        for p, (pace, last) in enumerate(PACES.items()):
            attempts = [(g, reps) for g in range(len(grips)) for reps in SHORT_REPS] + [(p % len(grips), r) for r in (1, 2)]
            for g, reps in attempts:
                degrees = leans[(p + g + reps) % len(leans)]
                add(
                    f"{pace} {grips[g].name} {degrees}deg", slug, reps,
                    lambda path: planted_set(path, slug, grips[g], degrees, tempos(path, reps, seconds[p], last)),
                )
    for slug in BARBELL:
        for pace, timing in BARBELL_PACES.items():
            for reps in (*SHORT_REPS, 2):
                add(pace, slug, reps, lambda path: barbell_set(path, slug, tempos(path, reps, *timing)))
    for i in range(16):
        path = standing(5900 + i, walks_up=i % 2 == 1)
        grip = SWINGS[i % len(SWINGS)]
        get_into_position(path, HANG, roll_for(HANG, grip) + np.deg2rad(path.rng.uniform(-25, 25)))
        start = path.seconds
        path.rest(0.5)
        size, period = path.rng.uniform(1.5, 3.5), path.rng.uniform(2.0, 2.9)
        path.planted(np.deg2rad(1) * path.waves(10 + 2 * i, (size, period), (0.5, 3.7)))
        hold = activity(start, path.seconds, "swinging from the bar")
        get_out(path, HANG)
        walk_off(path)
        name = f"swinging {i} {2 * size:.1f}deg {period:.1f}s"
        items.append(Item(name, path.record(path.rng.uniform(0.2, 0.5)), holds=[hold], doing=[hold]))
    return items


def rhythm(motion: np.ndarray) -> tuple[float, float]:
    """Samples from one rep to the next, and how well they match."""
    centred = motion - motion.mean(axis=0)
    lags = np.arange(int(0.6 * RATE), min(int(8 * RATE), len(motion) // 2))
    match = np.array(
        [
            (centred[lag:] * centred[:-lag]).sum()
            / np.sqrt((centred[lag:] ** 2).sum() * (centred[:-lag] ** 2).sum() + 1e-12)
            for lag in lags
        ]
    )
    tops = [i for i in range(1, len(lags) - 1) if match[i - 1] < match[i] >= match[i + 1]]
    if not tops:
        return 0, 0
    first = next(i for i in tops if match[i] >= 0.8 * max(match[tops]))
    return float(lags[first]), float(match[first])


def shortened(x: np.ndarray, start: int, end: int, reps: int, wanted: int) -> tuple[int, int, int] | None:
    """Where to jump from and to so that about `wanted` reps are left, and how many it really are.

    The arm is in the same place and moving the same way at both moments, so nothing shows, and the real start and end of
    the set stay. None when the rhythm does not say for sure how many reps the jump leaves out.
    """
    from scipy.signal import butter, filtfilt

    low = butter(2, 4 / (RATE / 2))
    calm = filtfilt(*low, x[:, :6], axis=0) * np.repeat([1.5, 0.4], 3)
    motion = np.concatenate([calm, x[:, 6:9]], axis=1)
    period, match = rhythm(motion[start + 100 : end - 100])
    if match < 0.55 or not 0.75 < period * reps / (end - start) < 1.12:
        return None
    around = max(0.0, end - start - reps * period)  # getting ready belongs to the label too
    middle = int(start + around / 2 + period * wanted / 2)
    best = (np.inf, 0, 0)
    for a in range(middle - int(period / 2), middle + int(period / 2)):
        gap = (reps - wanted) * period
        b = np.arange(a + int(0.8 * gap), min(end - 10, a + int(1.2 * gap)), 2)
        if not len(b):
            continue
        left = (a - start) + (end - b) - wanted * period - around
        cost = ((motion[b] - motion[a]) ** 2).sum(axis=1) + 0.08 * (left / period) ** 2
        best = min(best, (float(cost.min()), a, int(b[cost.argmin()])))
    cost, a, b = best
    local = rhythm(motion[a:b])[0] if b - a > 3.6 * period else period
    left_out = (b - a) / (local or period)
    kept = reps - round(left_out)
    if cost > 0.4 or abs(left_out - round(left_out)) > 0.25 or not 3 <= kept <= 6:
        return None
    return a, b, kept


def short_real_items() -> list[Item]:
    items = []
    margin = int(12 * RATE)
    for m, mapped in read_items(STREAMS / "recofit_val"):
        x = np.array(mapped)
        spans = [(int(s["start"] * RATE), int(s["end"] * RATE)) for s in m["sets"]]
        ignored = [(int(a * RATE), int(b * RATE)) for a, b in m["ignore"]]
        for k, (s, (start, end)) in enumerate(zip(m["sets"], spans, strict=True)):
            busy = ignored + spans[:k] + spans[k + 1 :]
            first = max([b for _, b in busy if b <= start + 25] + [start - margin, 0])
            last = min([a for a, _ in busy if a >= end - 25] + [end + margin, len(x)])
            for wanted in SHORT_REPS if s["reps"] >= 6 else ():
                cut = shortened(x, start, end, s["reps"], wanted)
                if cut is None:
                    continue
                a, b, kept = cut
                before, after = x[min(first, start) : a].copy(), x[b : max(last, end)].copy()
                step = (after[0] - before[-1]) / 2
                before[-10:] += step * np.linspace(0, 1, 10)[:, None]
                after[:10] -= step * np.linspace(1, 0, 10)[:, None]
                y = np.concatenate([before, after])
                y[:, 6:9] /= np.linalg.norm(y[:, 6:9], axis=1, keepdims=True)
                lead = start - min(first, start)
                span = labelled(lead / RATE, (len(before) + end - b) / RATE, kept, s["name"], s["slug"])
                items.append(Item(f"{m['name']} set {k} to {wanted}", y, [span], m["group"]))
    return items


SHORT_STREAMS: dict[str, Callable[[], list[Item]]] = {"short": short_items, "short_real": short_real_items}


def score_short(manifest: list[dict], reports: list[dict]) -> dict:
    """How many short sets were found, counted and named, by exercise, and what was logged that is no set."""
    sets = [m for m in manifest if m["sets"]]
    kinds = {
        "all": sets,
        "with 3 reps": [m for m in sets if m["sets"][0]["reps"] == 3],
        **{slug: [m for m in sets if m["sets"][0]["slug"] == slug] for slug in PLANTED},
        "barbell and others": [m for m in sets if m["sets"][0]["slug"] not in PLANTED],
    }
    events = {r["name"]: r for r in reports}
    single = [m for m in manifest if not m["sets"] and not m["holds"]]
    swings = [m for m in manifest if m["holds"]]
    return {
        "sets": {kind: scoring.score_stream(mine, reports)["all"] for kind, mine in kinds.items() if mine},
        "one_or_two_reps": len(single),
        "one_or_two_reps_logged": sum(bool(events[m["name"]]["events"]) for m in single),
        "swings": len(swings),
        "swings_shown": sum(bool(events[m["name"]]["openings"]) for m in swings),
        "swings_logged": sum(bool(events[m["name"]]["events"]) for m in swings),
    }


def short_page(short: dict[str, dict]) -> str:
    header = ["Short sets", "Sets", "Recall", "±1 rep", "Exact reps", "Top 1", "Hesitant model: recall", "±1 rep", "Exact reps"]
    keys = ("set_recall", "within_1_rep", "exact_reps")
    rows, notes = [], []
    for name, runs in short.items():
        sure, hesitant = runs["sure"], runs["hesitant"]
        for kind, v in sure["sets"].items():
            cells = [*(percent(v[k]) for k in keys), percent(v["set_top1"])]
            rows.append([f"{name}, {kind}", str(v["sets"]), *cells, *(percent(hesitant["sets"][kind][k]) for k in keys)])
        if sure["one_or_two_reps"]:
            notes.append(
                f"One or two reps logged as a set: {sure['one_or_two_reps_logged']} of {sure['one_or_two_reps']}. "
                f"Swinging from the bar: shown as a set {sure['swings_shown']} of {sure['swings']} times, "
                f"logged {sure['swings_logged']} times."
            )
    return "\n".join([_table(header, rows), "", *notes])


# MARK: Real Apple Watch

# One person's gym sets with an Apple Watch SE, made by `verify_axes.py --phase-e --export`. The first real pull-ups,
# pulldowns and cable rows. All of it is validation, so it may be used for tuning and full runs may show it too. One
# person says little about everybody else, which is why it stays out of the score. Nobody labelled the time around the
# sets, so it says nothing about false alarms. Where the file and the signal disagree about the reps, they are unknown.
REAL_WATCH = {"applewatch_gym_val": ML_ROOT / "data/public/applewatch_gym/applewatch_gym_val"}
# 18 validation people of BigThree100 with an Apple Watch under a barbell, made by `phaseg_streams.py`. Private use only, so
# it is often not there, and nothing is said about it then. The 18 test people are only ever opened by `--bigthree100-test`.
PRIVATE_WATCH = {n: ML_ROOT / f"data/private_noncommercial/bigthree100_streams/{n}" for n in ("bigthree100_val", "bigthree100_val_gym")}
PRIVATE_WATCH_TEST = {n.replace("_val", "_test"): p.with_name(p.name.replace("_val", "_test")) for n, p in PRIVATE_WATCH.items()}


def score_real_watch(manifest: list[dict], reports: list[dict]) -> dict:
    """How the sets were found, counted and named, in all, by class, and by name for exercise without a class."""
    result = scoring.score_stream(manifest, reports)
    known = {"all": [s for m in manifest for s in m["sets"]]}
    for s in known["all"]:
        known.setdefault(s["slug"] or s["name"], []).append(s)
    return {k: result[k] for k in ("all", "named", "per_exercise", "unnamed", "fragments")} | {
        "sets_with_known_reps": {k: sum(s["reps"] > 0 for s in sets) for k, sets in known.items()}
    }


def real_watch_page(result: dict) -> str:
    header = ["Exercise", "Sets", "Recall", "Known reps", "Exact reps", "±1 rep", "Rep MAE", "Top 1", "Top 3", "Taken for"]
    rows = [("**all sets**", "all", result["all"]), ("**with a class**", None, result["named"])]
    rows += [(k, k, v) for k, v in result["per_exercise"].items()]
    rows += [(f"{k} (no class)", k, v) for k, v in result["unnamed"].items()]
    known = result["sets_with_known_reps"]
    lines = []
    for title, key, v in rows:
        count = sum(known[k] for k in result["per_exercise"]) if key is None else known[key]
        rates = [percent(v["exact_reps"]), percent(v["within_1_rep"]), number(v["rep_mae"])]
        names = [percent(v["set_top1"]), percent(v["set_top3"]), v.get("taken_for") or "-"]
        lines.append([title, str(v["sets"]), percent(v["set_recall"]), str(count), *rates, *names])
    return _table(header, lines)


# MARK: Leaderboard


def load_runs() -> list[dict]:
    return json.loads(LEADERBOARD.read_text()) if LEADERBOARD.exists() else []


def record_run(record: dict) -> list[dict]:
    with locked(RUNS / "leaderboard.lock"):
        runs = [*load_runs(), record]
        for path, text in ((LEADERBOARD, json.dumps(runs, indent=1) + "\n"), (LEADERBOARD_PAGE, page(runs))):
            partial = path.with_suffix(path.suffix + ".partial")
            partial.write_text(text)
            partial.replace(path)
    return runs


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def number(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows])


def _gates(r: dict) -> str:
    if r["gates_passed"]:
        return "pass"
    bad = [k for k, v in r["gates"].items() if v is False]
    return "FAIL " + ", ".join(bad) if bad else "not run: " + ", ".join(k for k, v in r["gates"].items() if v is None)


def page(runs: list[dict]) -> str:
    parts = [
        "# Kinetix hillclimb leaderboard",
        "",
        "Written by `eval_e2e.py`. Do not edit by hand. What the columns mean is in [README.md](README.md).",
        "",
        "## Full benchmark",
        "",
    ]
    full, val = scoring.rank(runs, scoring.FULL), scoring.rank(runs, scoring.VAL)

    def rows(ranked: list[dict], mode: str) -> list[list[str]]:
        result = []
        for place, r in enumerate(ranked, 1):
            p, s = r["parts"], r["streams"]
            cells = [str(place), r["tag"], f"**{r['composite_score']:.2f}**", percent(r["coverage"]), _gates(r)]
            if mode == scoring.FULL:
                keys = ("mmfit_set_recall", "mmfit_within_1_rep", "mmfit_set_top1", "mmfit_pushup_top1")
                cells += [percent(p[k]) for k in keys]
            keys = ("recofit_e2e", "vgym_all31_set_top1", "strict_fixed_hand_recall", "strict_fixed_hand_within_1_rep")
            cells += [percent(p.get(k)) for k in keys]
            roles = scoring.ROLES[mode]
            alarms = [s[roles[x]]["false_per_hour"] for x in scoring.FALSE_ALARM_ROLES if roles.get(x) in s]
            cells += [
                " / ".join(number(a) for a in alarms),
                percent(s["strict"]["hold_false_open_rate"]) if "strict" in s else "-",
                percent(scoring.composite(p)["components"]["few_shot"]),
                f"{r['package']['megabytes']:.2f} / {r['latency']['inferMedian']:.2f}",
                r["created_at"][:16].replace("T", " "),
                r["notes"].replace("|", "/") or "-",
            ]
            result.append(cells)
        return result

    common = ["RecoFit E2E", "VGym 31 top 1", "Strict recall", "Strict ±1 rep"]
    tail = ["Holds opened", "Few-shot", "MB / ms", "Date (UTC)", "Notes"]
    mmfit = ["MM-Fit recall", "±1 rep", "Top 1", "Push-up top 1"]
    start = ["#", "Tag", "Score", "Coverage", "Gates"]
    if full:
        header = [*start, *mmfit, *common, "False/h MM-Fit / RecoFit / everyday", *tail]
        parts.append(_table(header, rows(full, scoring.FULL)))
    else:
        parts.append("No runs yet.")
    parts += ["", "## Validation only", "", "For tuning. These runs never opened a test stream.", ""]
    if val:
        parts.append(_table([*start, *common, "False/h RecoFit / everyday", *tail], rows(val, scoring.VAL)))
    else:
        parts.append("No runs yet.")

    best = scoring.champion(runs, scoring.FULL) or (full[0] if full else None)
    if best:
        parts += ["", f"## Breakdown of {best['tag']}", "", breakdown(best)]
    return "\n".join(parts) + "\n"


def breakdown(r: dict) -> str:
    header = ["Stream", "Sets", "Recall", "Exact reps", "±1 rep", "Rep MAE", "Top 1", "Top 3", "False alarms", "False/h"]
    rows = []
    for name, s in r["streams"].items():
        for kind in ("named", "all"):
            v = s[kind]
            if kind == "all" and v["sets"] == s["named"]["sets"]:
                continue
            title = name if kind == "named" else f"{name}, with unknown exercises"
            alarms = [f"{s['false_alarms']} in {s['free_hours']:.1f} h", number(s["false_per_hour"])]
            rates = [percent(v[k]) for k in ("set_recall", "exact_reps", "within_1_rep")]
            names = [percent(v["set_top1"]), percent(v["set_top3"])]
            shown = alarms if kind == "named" else ["", ""]
            rows.append([title, str(v["sets"]), *rates, number(v["rep_mae"]), *names, *shown])
    text = [_table(header, rows)]
    for name in ("mmfit", "recofit_test", "recofit_val", "vgym_test", "vgym_val", "strict"):
        table = r["streams"].get(name, {}).get("per_exercise")
        if not table:
            continue
        lines = [
            [slug, str(v["sets"]), *(percent(v[k]) for k in ("set_recall", "within_1_rep", "set_top1", "set_top3")),
             v["taken_for"] or "-"]
            for slug, v in table.items()
        ]
        header = ["Exercise", "Sets", "Recall", "±1 rep", "Top 1", "Top 3", "Most often taken for"]
        text += ["", f"### {name}", "", _table(header, lines)]
    for name in ("openreal_test", "openreal_val", "recofit_null"):
        table = r["streams"].get(name, {}).get("activities", {})
        lines = [
            [k, str(v["bouts"]), str(v["reported"]), f"{v['hours']:.2f}", "yes" if v["in_rate"] else "no"]
            for k, v in table.items()
            if v["reported"]
        ]
        if lines:
            header = ["Activity", "Bouts", "Taken for a set", "Hours", "In the hourly rate"]
            text += ["", f"### {name}: what was taken for a set", "", _table(header, lines)]
    if short := r.get("short_sets"):
        text += ["", "### Short sets (3 to 6 reps, not in the score)", "", short_page(short)]
    for name, result in r.get("real_watch", {}).items():
        who = "one person" if name in REAL_WATCH else "18 people, private use only,"
        text += ["", f"### {name} ({who} with a real Apple Watch, not in the score)", "", real_watch_page(result)]
    return "\n".join(text)


# MARK: Run


def evaluate(args: argparse.Namespace) -> dict:
    mode = scoring.VAL if args.val_only else scoring.FULL
    started, now = time.monotonic(), datetime.now(UTC)
    run_id = f"{now:%Y%m%d-%H%M%S}-{args.tag}"
    out = RUNS / run_id

    def say(text: str) -> None:
        print(f"[{time.monotonic() - started:4.0f} s] {text}", flush=True)

    # Only the streams this kind of run may open.
    wanted = {*scoring.ROLES[mode].values(), *EXTRA_STREAMS[mode]}
    for name, items in builders().items():
        if name in wanted:
            build(name, items)
    for name, items in SHORT_STREAMS.items():
        if name == "short" or exists(STREAMS / "recofit_val"):
            build(name, items)
    paths = stream_paths(mode)
    if "strict" not in paths:
        raise SystemExit("The strict stream is missing. Run prepare_streams.py.")
    absent = sorted(wanted - set(paths) - {scoring.ROLES[mode]["strengthsense"]})
    say(f"{mode} run on {', '.join(paths)}" + (f". Not there: {', '.join(absent)}" if absent else ""))

    model, checkpoint = load_checkpoint(args.checkpoint)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="kinetix-eval-") as folder:
        scratch = Path(folder)
        package, labels = package_model(args.mlpackage, model, checkpoint, scratch)
        megabytes = sum(f.stat().st_size for f in package.rglob("*") if f.is_file()) / 1e6
        compiled = compile_model(package, scratch / "compiled")
        # Real and made-up motion that every run may see.
        probe = stream_windows(STREAMS / "strict").model_input
        probe = probe[np.linspace(0, len(probe) - 1, 256).astype(int)]
        differences, problem = compare_with_pytorch(model, package, probe)
        shared_core = args.sharedcore.resolve()
        replay = build_replay(shared_core, scratch / "bin")
        say(f"built the replay against {shared_core}")

        base = [replay, "--model", compiled, "--labels", labels]
        # Results do not depend on how many recordings are replayed at once.
        jobs = ["--jobs", str(args.jobs)] if getattr(args, "jobs", None) else []
        # The quickest of three, because other work on this Mac can only slow it down.
        trials = [
            json.loads(run([*base, "--stream", STREAMS / "strict", "--bench-latency", "1000"], "Timing the model"))
            for _ in range(3)
        ]
        latency = min(trials, key=lambda t: t["inferMedian"])

        streams = {}
        for name, prefix in paths.items():
            run([*base, *jobs, "--stream", prefix, "--out", out / f"{name}.jsonl"], f"Replaying {name}")
            reports = [json.loads(line) for line in (out / f"{name}.jsonl").read_text().splitlines()]
            streams[name] = scoring.score_stream(read_manifest(prefix), reports)
            streams[name]["fingerprint"] = fingerprint(prefix)
        short: dict[str, dict] = {}
        for name in SHORT_STREAMS:
            if not exists(STREAMS / name):
                continue
            short[name] = {"fingerprint": fingerprint(STREAMS / name)}
            for kind, doubt in (("sure", 0.0), ("hesitant", DOUBT)):
                log = out / f"{name}-{kind}.jsonl"
                run([*base, *jobs, "--stream", STREAMS / name, "--out", log, "--doubt", str(doubt)], f"Replaying {name}")
                reports = [json.loads(line) for line in log.read_text().splitlines()]
                short[name][kind] = score_short(read_manifest(STREAMS / name), reports)
        real_watch: dict[str, dict] = {}
        private = PRIVATE_WATCH | (PRIVATE_WATCH_TEST if getattr(args, "bigthree100_test", False) else {})
        for name, prefix in (REAL_WATCH | {n: p for n, p in private.items() if exists(p)}).items():
            if not exists(prefix):
                say(f"{name} is not there. Run verify_axes.py --phase-e --export.")
                continue
            log = out / f"{name}.jsonl"
            run([*base, *jobs, "--stream", prefix, "--out", log], f"Replaying {name}")
            reports = [json.loads(line) for line in log.read_text().splitlines()]
            real_watch[name] = score_real_watch(read_manifest(prefix), reports) | {"fingerprint": fingerprint(prefix)}
        say("replayed every stream")
        package_hash = fingerprint_tree(package, ("*",))

    model.to(default_device())  # PyTorch is hundreds of times slower at these convolutions on the CPU
    windows, prototypes = window_scores(model, paths)
    wrist = benchmark.run(model)
    say("scored windows and prototypes")

    swift_tests = python_tests = None
    test_notes = {}
    if not args.skip_tests:
        swift_tests, test_notes["swift"] = test_shared_core(shared_core)
        python_tests, test_notes["python"] = test_python()
        say(f"tests: {test_notes}")

    leaks = training_leaks(checkpoint["data"])
    parts = scoring.collect_parts(streams, prototypes, mode)
    result = scoring.composite(parts)
    worst = max(differences.values(), default=float("inf"))
    gates = scoring.check_gates(
        megabytes, latency["inferMedian"], worst, problem is None, not leaks, swift_tests, python_tests
    )
    return {
        "run_id": run_id,
        "tag": args.tag,
        "mode": mode,
        "created_at": now.isoformat(timespec="seconds"),
        "notes": args.notes,
        "composite_score": result["score"],
        "coverage": result["coverage"],
        "missing_parts": result["missing"],
        "components": result["components"],
        "parts": parts,
        "gates_passed": scoring.gates_passed(gates),
        "gates": gates,
        "gate_notes": {"interface": problem, "leaks": leaks, "tests": test_notes},
        "package": {"megabytes": megabytes, "sha256": package_hash},
        "pytorch_coreml_difference": differences,
        "latency": latency,
        "streams": streams,
        "short_sets": short,
        "real_watch": real_watch,
        "windows": windows,
        "wrist_benchmark": wrist,
        "provenance": {
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()[:16],
            "trained_on": checkpoint["data"],
            "shared_core": str(shared_core),
            "shared_core_sha256": fingerprint_tree(shared_core / "Sources", ("*.swift", "*.json")),
        },
        "seconds": round(time.monotonic() - started),
    }


def summary(record: dict, previous: list[dict]) -> str:
    lines = [
        "",
        f"{record['tag']} ({record['mode']}): {record['composite_score']:.2f} of 100, "
        f"with data behind {percent(record['coverage'])} of what a {record['mode']} run scores",
        "  " + ", ".join(f"{k} {number(100 * v, 1)}" for k, v in record["components"].items() if v is not None),
        f"  gates: {_gates(record)}",
        *(f"  {k} tests: {v}" for k, v in record["gate_notes"]["tests"].items() if record["gates"][f"{k}_tests"] is False),
        f"  {record['package']['megabytes']:.2f} MB, {record['latency']['inferMedian']:.3f} ms a window, "
        f"at most {max(record['pytorch_coreml_difference'].values(), default=float('nan')):.4f} from PyTorch",
        "",
        breakdown(record),
    ]
    if record["missing_parts"]:
        lines.insert(3, f"  no data yet for {', '.join(record['missing_parts'])}")
    ranked = scoring.rank(previous, record["mode"])
    best = scoring.champion(previous, record["mode"]) or (ranked[0] if ranked else None)
    if best is None:
        return "\n".join([*lines, "", "The first run of its kind, so there is nothing to compare with."])
    versus = scoring.compare(record, best)
    if versus["score"] is None or versus["other_score"] is None:
        return "\n".join([*lines, "", f"Shares no part of the score with {best['tag']}."])
    change = versus["score"] - versus["other_score"]
    lines += ["", f"Against the best so far, {best['tag']}, on what both have: "
              f"{versus['score']:.2f} against {versus['other_score']:.2f} ({change:+.2f})"]
    for part, (mine, theirs) in versus["parts"].items():
        if abs(mine - theirs) >= 0.0005:
            lines.append(f"  {part:32s} {percent(theirs):>7s} -> {percent(mine):>7s}  ({100 * (mine - theirs):+.1f})")
    if versus["changed_streams"]:
        lines.append(f"  NOT A FAIR COMPARISON: the recordings changed in {', '.join(versus['changed_streams'])}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True, help="short name of the idea, such as round1-wider-net")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--mlpackage",
        default=str(WATCH_RESOURCES / "ExerciseEncoder.mlpackage"),
        help='the package to score, or "auto" to convert the checkpoint without touching the app',
    )
    parser.add_argument("--sharedcore", type=Path, default=SHARED_CORE, help="another copy of Packages/SharedCore")
    parser.add_argument("--val-only", action="store_true", help="validation streams only, never MM-Fit or a test stream")
    parser.add_argument("--skip-tests", action="store_true", help="faster, but a full run then cannot become champion")
    parser.add_argument("--no-record", action="store_true", help="leave the leaderboard alone")
    parser.add_argument("--jobs", type=int, help="recordings to replay at once. All cores unless given")
    parser.add_argument("--bigthree100-test", action="store_true", help="also the blind people of BigThree100. Once, for a locked model")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()
    if not args.tag.replace("-", "").replace("_", "").replace(".", "").isalnum():
        parser.error("--tag may hold letters, digits, dots, dashes and underscores")
    if not (args.sharedcore / "Package.swift").exists():
        parser.error(f"{args.sharedcore} is not a Swift package")

    record = evaluate(args)
    (RUNS / record["run_id"] / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    print(summary(record, load_runs()))
    if not args.no_record:
        runs = record_run(record)
        place = [r["run_id"] for r in scoring.rank(runs, record["mode"])].index(record["run_id"]) + 1
        print(f"\nPlace {place} of {len(scoring.rank(runs, record['mode']))}. Wrote {LEADERBOARD_PAGE}")


if __name__ == "__main__":
    main()
