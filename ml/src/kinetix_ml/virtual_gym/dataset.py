"""Fills a gym with virtual lifters, saves what their watches recorded, and reads it back.

A cache folder holds one `signals_<split>.f32` per split, plain little-endian float32 rows of nine channels, and
one `index.json` that says what each stretch of it is. Lifters never move between splits.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ..datasets import CHANNELS, HOP, SAMPLE_RATE, WINDOW, Recording
from ..labels import CLASS_LABELS, NULL_INDEX, index_of

SPLITS = ("train", "val", "test")
VERSION = 1
INDEX = "index.json"

# Sets per lifter. Lifts with the hand in place get more, because they come in the most ways and are the hardest.
TRAIN_SETS = {"push-up": 2, "pull-up": 2, "tricep-dip": 1}
HELD_OUT_SETS = {"push-up": 4, "pull-up": 4, "tricep-dip": 2}
TRAIN_LIFTS, TRAIN_HOLDS, TRAIN_ACTIVITIES = 12, 4, 9
ATTEMPTS = 6


def lifter_group(number: int) -> str:
    return f"vgym-lifter-{number:04d}"


def split_lifters(lifters: int, seed: int) -> dict[str, list[int]]:
    """80, 10 and 10 percent of the lifters, with at least one in each part."""
    if lifters < 3:
        raise ValueError("a virtual gym needs at least three lifters, one for each split")
    order = np.random.default_rng([seed, 1]).permutation(lifters)
    held_out = max(1, round(0.1 * lifters))
    parts = {"val": order[:held_out], "test": order[held_out : 2 * held_out], "train": order[2 * held_out :]}
    return {split: sorted(int(i) for i in parts[split]) for split in SPLITS}


def program(split: str, position: int, rng: np.random.Generator) -> list[tuple[str, bool]]:
    """What one lifter does, as (name, whether it is a lift).

    Lifters held back for testing do everything. The others take turns, so that all lifts come up equally often.
    """
    from .daily import ACTIVITIES
    from .episode import HOLDS
    from .lifts import LIFTS, SUPPORTED

    others = [slug for slug in LIFTS if slug not in SUPPORTED]
    if split == "train":
        offset = position * TRAIN_LIFTS
        lifts = [others[(offset + k) % len(others)] for k in range(TRAIN_LIFTS)]
        sets = TRAIN_SETS
        holds = [str(n) for n in rng.choice(list(HOLDS), TRAIN_HOLDS, replace=False)]
        busy = list(ACTIVITIES)
        activities = [busy[(position * TRAIN_ACTIVITIES + k) % len(busy)] for k in range(TRAIN_ACTIVITIES)]
    else:
        lifts, sets, holds, activities = others, HELD_OUT_SETS, list(HOLDS), list(ACTIVITIES)
    done = [(slug, True) for slug in lifts] + [(slug, True) for slug, n in sets.items() for _ in range(n)]
    done += [(name, False) for name in (*holds, *activities)]
    return [done[i] for i in rng.permutation(len(done))]


def _simulate_lifter(job: tuple[int, int, str, int]) -> tuple[int, list[dict], list[np.ndarray], int]:
    """Everything one lifter does. The result depends only on the job, not on which worker runs it."""
    from .anthropometry import Lifter
    from .episode import plan_lift, plan_null, record
    from .physics import Unstable

    seed, number, split, position = job
    rng = np.random.default_rng([seed, 2, number])
    lifter = Lifter.random(rng)
    entries, signals, redrawn, seen = [], [], 0, Counter()
    for index, (name, is_lift) in enumerate(program(split, position, rng)):
        for attempt in range(ATTEMPTS):
            own = np.random.default_rng([seed, 3, number, index, attempt])
            try:
                episode = plan_lift(lifter, name, own) if is_lift else plan_null(lifter, name, own)
                r = record(episode, lifter, own)
                break
            except Unstable:
                redrawn += 1
        else:
            continue
        seen[name] += 1
        entries.append(
            {
                "name": name,
                "variant": r.variant,
                "is_lift": is_lift,
                "number": seen[name],
                "group": lifter_group(number),
                "wrist": lifter.wrist,
                "count": len(r.channels),
                "start": round(r.start, 3),
                "stop": round(r.stop, 3),
                "reps": r.reps,
                **episode.options,
            }
        )
        signals.append(r.channels.astype("<f4"))
    return number, entries, signals, redrawn


def _quiet_worker() -> None:
    """Workers run one simulation each. Letting NumPy start threads of its own only slows them all down."""
    for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"


def generate_virtual_gym_dataset(out_dir: Path, lifters: int = 600, seed: int = 42, workers: int | None = None) -> dict:
    """Simulates `lifters` people and saves their recordings in `out_dir`. Returns a summary of what is there.

    The same arguments always give the same data, whatever the number of workers.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    split_of = {
        number: (split, position)
        for split, numbers in split_lifters(lifters, seed).items()
        for position, number in enumerate(numbers)
    }
    jobs = [(seed, number, *split_of[number]) for number in range(lifters)]
    workers = min(workers or os.cpu_count() or 1, len(jobs))

    entries, offsets, redrawn = [], dict.fromkeys(SPLITS, 0), 0
    files = {split: (out_dir / f"signals_{split}.f32.part").open("wb") for split in SPLITS}
    try:

        def collect(results: Iterable) -> None:
            nonlocal redrawn
            for done, (number, found, signals, again) in enumerate(results, 1):
                split = split_of[number][0]
                redrawn += again
                for entry, signal in zip(found, signals, strict=True):
                    signal.tofile(files[split])
                    entries.append({**entry, "split": split, "offset": offsets[split]})
                    offsets[split] += len(signal)
                if done % 25 == 0 or done == len(jobs):
                    print(f"{done}/{len(jobs)} lifters, {time.perf_counter() - began:.0f} s", flush=True)

        if workers == 1:
            collect(map(_simulate_lifter, jobs))
        else:
            _quiet_worker()
            with multiprocessing.get_context("spawn").Pool(workers, initializer=_quiet_worker) as pool:
                collect(pool.imap(_simulate_lifter, jobs, chunksize=1))
    finally:
        for f in files.values():
            f.close()
    for split in SPLITS:
        (out_dir / f"signals_{split}.f32.part").replace(out_dir / f"signals_{split}.f32")

    summary = _summarise(entries, time.perf_counter() - began, workers, redrawn)
    index = {
        "version": VERSION,
        "seed": seed,
        "lifters": lifters,
        "channels": CHANNELS,
        "summary": summary,
        "recordings": entries,
    }
    (out_dir / INDEX).write_text(json.dumps(index))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _summarise(entries: list[dict], seconds: float, workers: int, redrawn: int) -> dict:
    def stats(of: list[dict]) -> dict:
        samples = [e["count"] for e in of]
        return {
            "lifters": len({e["group"] for e in of}),
            "recordings": len(of),
            "sets": sum(e["is_lift"] for e in of),
            "null_recordings": sum(not e["is_lift"] for e in of),
            "hours": round(sum(samples) / SAMPLE_RATE / 3600, 2),
            "windows": sum(max((n - WINDOW) // HOP + 1, 0) for n in samples),
        }

    hours = sum(e["count"] for e in entries) / SAMPLE_RATE / 3600
    return {
        **stats(entries),
        "classes": len({e["name"] for e in entries if e["is_lift"]}),
        "null_activities": len({e["name"] for e in entries if not e["is_lift"]}),
        "splits": {split: stats([e for e in entries if e["split"] == split]) for split in SPLITS},
        "sets_per_class": dict(sorted(Counter(e["name"] for e in entries if e["is_lift"]).items())),
        "recordings_per_null_activity": dict(sorted(Counter(e["name"] for e in entries if not e["is_lift"]).items())),
        "wrists": dict(Counter(e["wrist"] for e in {e["group"]: e for e in entries}.values())),
        "redrawn_episodes": redrawn,
        "generation_seconds": round(seconds, 1),
        "workers": workers,
        "times_real_time": round(hours * 3600 / max(seconds, 1e-9)),
    }


def _read_index(cache_dir: Path) -> dict:
    path = Path(cache_dir) / INDEX
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `uv run python -m kinetix_ml.virtual_gym` first")
    index = json.loads(path.read_text())
    if index["version"] != VERSION:
        raise ValueError(
            f"{path} is version {index['version']}, but this code reads version {VERSION}. Generate it again"
        )
    return index


def _signals(cache_dir: Path, split: str) -> np.ndarray:
    return np.memmap(Path(cache_dir) / f"signals_{split}.f32", dtype="<f4", mode="r").reshape(-1, len(CHANNELS))


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")


def load_virtual_gym_recordings(cache_dir: Path, split: str | None = None) -> list[Recording]:
    """The cached recordings of one split, or of all of them. Signals stay on disk until they are used."""
    if split is not None:
        _check_split(split)
    index, recordings = _read_index(cache_dir), []
    for part in SPLITS if split is None else (split,):
        signals = _signals(cache_dir, part)
        for e in (e for e in index["recordings"] if e["split"] == part):
            channels = np.asarray(signals[e["offset"] : e["offset"] + e["count"]])
            active = np.zeros(e["count"], bool)
            if e["is_lift"]:
                active[max(round(e["start"] * SAMPLE_RATE), 0) : round(e["stop"] * SAMPLE_RATE)] = True
            label = np.where(active, index_of(e["name"]) if e["is_lift"] else NULL_INDEX, NULL_INDEX)
            recordings.append(Recording(channels, label, active, e["group"], "vgym"))
    return recordings


def export_virtual_gym_replay_streams(cache_dir: Path, out_prefix: Path, split: str = "test") -> Path:
    """Writes `<out_prefix>.f32` and `<out_prefix>.json` for the Swift replay runner. Returns the JSON's path.

    The JSON is a list of streams with `name`, `offset` in floats, `count` in samples, and `sets` with `start` and
    `end` in seconds, `reps` and `name`. Streams without a set are there to catch false alarms. `holds` says when a
    plank or a hang lasts, `doing` names what someone does instead of a set, and the rest helps to score by variant.
    """
    _check_split(split)
    index, signals = _read_index(cache_dir), _signals(cache_dir, split)
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    streams, offset = [], 0
    with out_prefix.with_name(out_prefix.name + ".f32").open("wb") as f:
        for e in (e for e in index["recordings"] if e["split"] == split):
            np.asarray(signals[e["offset"] : e["offset"] + e["count"]]).tofile(f)
            held = not e["is_lift"] and e["stop"] > e["start"] > 0
            truth = {"start": e["start"], "end": e["stop"], "reps": e["reps"], "name": e["name"]}
            streams.append(
                {
                    "name": f"{'' if e['is_lift'] else 'null-'}{e['name']}#{e['group']}-{e['number']}",
                    "offset": offset,
                    "count": e["count"],
                    "sets": [truth] if e["is_lift"] else [],
                    "kind": "lift" if e["is_lift"] else "null",
                    "activity": e["name"],
                    "variant": e["variant"],
                    "group": e["group"],
                    "holds": [{"start": e["start"], "end": e["stop"], "name": e["name"]}] if held else [],
                    "doing": []
                    if e["is_lift"]
                    else [{"start": 0.0, "end": e["count"] / SAMPLE_RATE, "name": e["name"]}],
                    **({"tiltDegrees": round(e["tilt"], 1)} if "tilt" in e else {}),
                }
            )
            offset += e["count"] * len(CHANNELS)
    path = out_prefix.with_name(out_prefix.name + ".json")
    path.write_text(json.dumps(streams))
    return path


assert set(TRAIN_SETS) == set(HELD_OUT_SETS) <= set(CLASS_LABELS)
