"""BigThree100: 101 people who squat, bench and deadlift with an Apple Watch on the right wrist. PRIVATE USE ONLY.

    uv run python -I -m kinetix_ml.bigthree100            # converts the CSV files once, to 50 Hz, about a minute
    uv run python -I -m kinetix_ml.bigthree100 --summary  # who is where, and how many sets of what

**Not for commercial use.** The terms on the website and in the codebook: "free to use for non-commercial research and
private purposes. Commercial use is not permitted without prior written permission." A model that learned from these
people falls under that as well. So nothing here runs by accident: `real_datasets.load_bigthree100` refuses unless it is
told `allow_noncommercial=True`, no other loader knows of the dataset, and it lives in `data/private_noncommercial`.
Cite the dataset paper, https://doi.org/10.1007/978-981-92-3792-0_5, and the dissertation, https://doi.org/10.26092/elib/6434.

What the files are, checked on all of them:

- Core Motion's own channels at 100 Hz: user acceleration and gravity in g, rotation in rad/s. Gravity is 1 g long and
  points against the Z of the quaternion's frame, which is Core Motion's convention and not Android's.
- Every watch sat on the right wrist with the crown to the elbow. An arm that hangs reads -1 g along X for all 98
  people. Mirroring X puts it on the left wrist, crown to the hand (`WORN`).
- One file is one set, with some seconds before the first rep and after the last. Nobody labelled where the reps begin,
  only how many there are, so `set_envelope` looks for that many in the signal.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .datasets import SAMPLE_RATE, Recording
from .labels import ML_ROOT, NULL_INDEX, UNKNOWN_EXERCISE, index_of

FOLDER = ML_ROOT / "data/private_noncommercial/bigthree100"
CACHE = ML_ROOT / "data/private_noncommercial/bigthree100_50hz.npz"
NATIVE_RATE = 100.0
SOURCE = "bigthree100"

# MARK: People

PEOPLE = range(1, 102)
# People, not sets. The order comes from seed 0 and was drawn once, before anybody looked at a recording.
SPLIT_SIZES = {"train": 65, "val": 18, "test": 18}


@cache
def _split_table() -> dict[int, str]:
    people = np.array(PEOPLE)
    np.random.default_rng(0).shuffle(people)
    parts = np.split(people, np.cumsum(list(SPLIT_SIZES.values()))[:-1])
    return {int(p): split for split, part in zip(SPLIT_SIZES, parts, strict=True) for p in part}


def split_of(person: int) -> str:
    """"train", "val" or "test". It never depends on which files exist."""
    return _split_table()[person]


def group_of(person: int) -> str:
    return f"{SOURCE}-{person}"


# MARK: Files

COLUMNS = (
    "time,seconds_elapsed,rotationRateX,rotationRateY,rotationRateZ,gravityX,gravityY,gravityZ,"
    "accelerationX,accelerationY,accelerationZ,quaternionW,quaternionX,quaternionY,quaternionZ"
)
# From a right wrist, crown to the elbow, to the left wrist, crown to the hand. Rotation is a pseudovector.
WORN = np.array([-1.0, 1.0, 1.0])
CANONICAL = np.concatenate([WORN, np.prod(WORN) * WORN, WORN])  # acceleration, rotation, gravity
LONGEST_GAP = 0.05  # seconds


def read_raw(path: Path) -> np.ndarray:
    """`[T, 14]` elapsed seconds, rotation, gravity, acceleration and quaternion, as they are in the file.

    Somebody trimmed these files by hand. In nine of them the first row is glued to the header, and one ends or breaks
    off within a row. Such rows are left out. The order of the columns is the same everywhere.
    """
    with path.open(encoding="utf-8-sig") as f:
        header = f.readline()
        if not header.startswith(COLUMNS):
            raise ValueError(f"{path.name} has other columns: {header[:200]}")
        rows = [line for line in f if line.count(",") == COLUMNS.count(",")]
    if not rows:
        return np.empty((0, 14))
    table = np.loadtxt(rows, delimiter=",", usecols=range(1, 15), ndmin=2)
    table = table[np.isfinite(table).all(axis=1)]
    return table[np.unique(table[:, 0], return_index=True)[1]]


def to_channels(table: np.ndarray) -> np.ndarray:
    """`[T, 9]` float32 at 50 Hz on the canonical wrist: acceleration, rotation, gravity.

    A recording with a hole in it keeps the longer side.
    """
    seconds = table[:, 0]
    holes = np.flatnonzero(np.diff(seconds) > LONGEST_GAP) + 1
    if len(holes):
        table = max(np.split(table, holes), key=len)
        seconds = table[:, 0]
    values = table[:, [7, 8, 9, 1, 2, 3, 4, 5, 6]] * CANONICAL
    clock = np.arange(seconds[0], seconds[-1], 1 / NATIVE_RATE)
    even = np.stack([np.interp(clock, seconds, v) for v in values.T], axis=1)
    channels = resample_poly(even, 1, round(NATIVE_RATE / SAMPLE_RATE), padtype="line")
    channels[:, 6:9] /= np.linalg.norm(channels[:, 6:9], axis=1, keepdims=True)
    return channels.astype(np.float32)


def core_motion_facing(table: np.ndarray) -> float:
    """Cosine between gravity and the quaternion's Z. -1 is Core Motion's convention, +1 would be Android's."""
    w, x, y, z = table[:, 10:14].T
    up = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1)
    return float((table[:, 4:7] * up).sum(axis=1).mean())


# MARK: Where the reps are

GRAVITY = 9.80665


def height(channels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Metres and metres per second upwards, without anything slower than 8 s, which is where drift lives."""
    sos = butter(2, [0.12, 4], "band", fs=SAMPLE_RATE, output="sos")

    def band(x: np.ndarray) -> np.ndarray:
        # A second of the same again, turned about its end, so that the filter does not ring at the edges.
        return sosfiltfilt(sos, x, padtype="odd", padlen=min(len(x) - 1, 400))

    # Core Motion's user acceleration has the opposite sign of the true one, and gravity points down.
    upwards = (channels[:, 0:3] * channels[:, 6:9]).sum(axis=1).astype(float) * GRAVITY
    speed = band(np.cumsum(band(upwards)) / SAMPLE_RATE)
    return band(np.cumsum(speed) / SAMPLE_RATE), speed


def turning_points(x: np.ndarray, least: float) -> tuple[np.ndarray, np.ndarray]:
    """Where `x` turns after moving by `least` or more, and +1 for a top or -1 for a bottom. They alternate."""
    at, kind = [], []
    low = high = 0
    looking = 0  # +1 for a top, -1 for a bottom, 0 before the first move
    for i, v in enumerate(x):
        if v > x[high]:
            high = i
        if v < x[low]:
            low = i
        if looking >= 0 and x[high] - v >= least:
            at.append(high)
            kind.append(1)
            looking, low = -1, i
        elif looking <= 0 and v - x[low] >= least:
            at.append(low)
            kind.append(-1)
            looking, high = 1, i
    if looking:
        at.append(high if looking > 0 else low)
        kind.append(looking)
    return np.array(at, int), np.array(kind, int)


@dataclass(frozen=True)
class Envelope:
    """The reps in a recording. `count` is how many the signal shows, which need not be what the label says."""

    start: int
    end: int
    count: int
    marks: tuple[int, ...]  # the far end of every rep
    neatness: float  # how alike the reps are, 1 is identical


# A rep of these starts at the top. In a deadlift from the floor it starts at the bottom.
FROM_THE_TOP = ("BP", "SQ", "Romanian")
THRESHOLDS = (0.75, 0.65, 0.55, 0.45, 0.35, 0.27)  # of the usual way up


def set_envelope(channels: np.ndarray, reps: int, from_the_top: bool = True) -> Envelope | None:
    """Finds `reps` cycles of the hand's height, or as many as there are, and None when there are not even two.

    Taking the bar out of the rack or off the floor and putting it back also moves the hand. So when more cycles turn
    up than somebody counted, the run of neighbours that are most alike is the set.
    """
    if len(channels) < 3 * SAMPLE_RATE:
        return None
    z, speed = height(channels)
    usual = float(np.percentile(z, 92) - np.percentile(z, 8))
    if usual < 0.02:
        return None
    best: tuple[tuple, Envelope] | None = None
    for turn in (-1, 1) if from_the_top else (1, -1):
        for share in THRESHOLDS:
            at, kind = turning_points(z, share * usual)
            middle = np.flatnonzero(kind == turn)
            if len(middle) < 2:
                continue
            found = _run_of(z, at, middle, reps)
            if found is None:
                continue
            first, last, neatness = found
            marks = at[middle[first : last + 1]]
            count = len(marks)
            start = _until_still(speed, marks[0], -1, at[middle[first] - 1] if middle[first] > 0 else 0)
            end = _until_still(speed, marks[-1], 1, at[middle[last] + 1] if middle[last] + 1 < len(at) else len(z) - 1)
            # The right number first, then the direction in which this lift is done, then the most demanding threshold.
            rank = (abs(count - reps) if reps else 0, turn != (-1 if from_the_top else 1), -neatness)
            if best is None or rank < best[0]:
                best = rank, Envelope(int(start), int(end) + 1, count, tuple(int(m) for m in marks), neatness)
    return best[1] if best else None


def _run_of(z: np.ndarray, at: np.ndarray, middle: np.ndarray, reps: int) -> tuple[int, int, float] | None:
    """First and last of the `reps` neighbouring cycles that are most alike, or all of them if there are no more."""
    size = np.array([max(abs(z[at[m]] - z[at[k]]) for k in (m - 1, m + 1) if 0 <= k < len(at)) for m in middle])
    count = min(reps, len(middle)) if reps else len(middle)

    def neatness(first: int) -> float:
        mine, gaps = size[first : first + count], np.diff(at[middle[first : first + count]])
        spread = mine.std() / mine.mean()
        return float(1 / (1 + spread + (gaps.std() / gaps.mean() if len(gaps) > 1 else 0)))

    scores = [neatness(first) for first in range(len(middle) - count + 1)]
    first = int(np.argmax(scores))
    return first, first + count - 1, scores[first]


def _until_still(speed: np.ndarray, mark: int, step: int, turn: int) -> int:
    """From the far end of a rep to where the hand is back and has all but stopped, a little beyond `turn` at most."""
    low, high = sorted((mark, turn))
    way = np.abs(speed[low : high + 1])
    if len(way) < 3:
        return turn
    peak = low + int(way.argmax())
    slow = 0.12 * way.max()
    i = peak
    while 0 < i < len(speed) - 1 and (i - turn) * step < 0 and abs(speed[i]) > slow:
        i += step
    return int(np.clip(i, 0, len(speed) - 1))


# MARK: Labels

TABLES = {"BP": "Bench Press", "SQ": "Squats", "DL": "Deadlifts"}
BAR_KG = 7.0
# "Mixed" switches between the two deadlifts within a set, so it is lifting without a name.
DEADLIFTS = {
    "Standard": "barbell-deadlift",
    "Sumo": "barbell-deadlift",
    "Romanian": "barbell-romanian-deadlift",
    "Mixed": None,
}


def slug_of(lift: str, classification: str) -> str | None:
    if lift == "DL":
        return DEADLIFTS[classification]
    return {"BP": "barbell-bench-press", "SQ": "barbell-back-squat"}[lift]


def _number(text: str) -> float:
    """NaN for what the codebook calls missing, which is never the same as 0."""
    text = text.strip()
    return float(text) if re.fullmatch(r"\d+(\.\d+)?", text) else float("nan")


def read_labels(folder: Path) -> dict[str, dict]:
    """What the trainers wrote down for every set, by its id in capitals."""
    labels = {}
    for lift, name in TABLES.items():
        path = folder / f"Labels and Measurements/Participant Table - Labeling {name}.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                labels[row["SetID"].strip().upper()] = {
                    "lift": lift,
                    "reps": _number(row["#Reps"]),
                    "weight_kg": _number(row["Weight"]),  # on the bar, which weighs 7 kg more
                    "rpe": _number(row["Intensity"]),
                    "classification": row.get("Classification", "").strip(),
                }
    return labels


# MARK: Cache

SHORTEST = 4.0  # seconds. The one recording below this holds a second and a half.


def build_cache(folder: Path = FOLDER, cache_path: Path = CACHE) -> dict[str, int]:
    """Converts every recording once. Says how many were left out and why."""
    labels, rows, parts = read_labels(folder), [], []
    left_out: Counter[str] = Counter()
    files = {p.stem.upper(): p for d in sorted(folder.glob("P*")) if d.is_dir() for p in sorted(d.glob("*.csv"))}
    left_out["labelled, but never recorded"] = len(labels.keys() - files.keys())
    for name in sorted(files, key=lambda n: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", n)]):
        person, lift = re.fullmatch(r"P(\d+)(BP|SQ|DL)\d", name).groups()
        label, table = labels[name], read_raw(files[name])
        if len(table) < SHORTEST * NATIVE_RATE:
            left_out["shorter than four seconds"] += 1
            continue
        if core_motion_facing(table) > -0.95 or abs(np.median(np.linalg.norm(table[:, 4:7], axis=1)) - 1) > 0.01:
            left_out["gravity in another convention"] += 1
            continue
        if lift != "DL" and not np.isfinite(label["reps"]):
            left_out["without any label"] += 1
            continue
        channels = to_channels(table)
        reps = int(label["reps"]) if np.isfinite(label["reps"]) else 0
        from_the_top = lift in FROM_THE_TOP or label["classification"] in FROM_THE_TOP
        found = set_envelope(channels, reps, from_the_top)
        if found is None:
            left_out["no reps in the signal"] += 1
            continue
        rows.append(
            {"name": name, "person": int(person), "split": split_of(int(person)), "slug": slug_of(lift, label["classification"]) or "",
             "count": found.count, "start": found.start, "end": found.end, "neatness": found.neatness, "marks": list(found.marks),
             "rate": float(1 / np.median(np.diff(table[:, 0]))), **label, "reps": reps}
        )  # fmt: skip
        parts.append(channels)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    partial = cache_path.with_suffix(".partial.npz")
    np.savez(partial, channels=np.concatenate(parts), lengths=np.array([len(p) for p in parts]), rows=np.array(json.dumps(rows)),
             left_out=np.array(json.dumps(left_out)))  # fmt: skip
    partial.replace(cache_path)
    return dict(left_out)


@dataclass
class LiftedSet:
    """One recording and everything known about it."""

    name: str
    person: int
    split: str
    lift: str  # BP, SQ or DL
    slug: str | None
    channels: np.ndarray  # [T, 9]
    start: int  # samples, from the signal
    end: int
    reps: int  # from the trainers, 0 when they left it blank
    count: int  # from the signal
    marks: list[int]
    neatness: float
    weight_kg: float
    rpe: float
    classification: str
    rate: float

    @property
    def group(self) -> str:
        return group_of(self.person)

    @property
    def sure_reps(self) -> int:
        """The label where the signal bears it out within one rep, else 0, as for Apple Watch Gym."""
        return self.reps if abs(self.count - self.reps) <= 1 else 0

    @property
    def total_kg(self) -> float:
        return self.weight_kg + BAR_KG


def load_sets(split: str | None, cache_path: Path = CACHE) -> list[LiftedSet]:
    """The sets of one split. `None` is everybody, for checks that never look at a model."""
    if split is not None and split not in SPLIT_SIZES:
        raise ValueError(f"split must be one of {tuple(SPLIT_SIZES)} or None, not {split!r}")
    with np.load(cache_path) as f:
        rows, edges, channels = json.loads(str(f["rows"])), np.concatenate([[0], np.cumsum(f["lengths"])]), f["channels"]
    result = []
    for i, row in enumerate(rows):
        if split_of(row["person"]) != row["split"]:
            raise RuntimeError("The cache was made with another split. Build it again.")
        if split is None or row["split"] == split:
            result.append(LiftedSet(**row | {"slug": row["slug"] or None, "channels": channels[edges[i] : edges[i + 1]].copy()}))
    return result


def recordings(sets: list[LiftedSet]) -> list[Recording]:
    """For training: lifting from the first rep to the last, and no exercise in the seconds before and after."""
    result = []
    for s in sets:
        active = np.zeros(len(s.channels), bool)
        active[s.start : s.end] = True
        label = np.where(active, index_of(s.slug) if s.slug else UNKNOWN_EXERCISE, NULL_INDEX)
        result.append(Recording(s.channels, label, active, s.group, SOURCE))
    return result


def summary(sets: list[LiftedSet]) -> dict[str, dict]:
    result = {}
    for split in SPLIT_SIZES:
        mine = [s for s in sets if s.split == split]
        result[split] = {
            "people": len({s.person for s in mine}),
            "sets": len(mine),
            "hours": round(sum(len(s.channels) for s in mine) / SAMPLE_RATE / 3600, 2),
            "by_class": dict(sorted(Counter(s.slug or "no class (mixed deadlift)" for s in mine).items())),
            "reps_agree_exactly": sum(bool(s.count == s.reps) for s in mine),
            "reps_agree_within_1": sum(s.sure_reps > 0 for s in mine),
            "with_rpe": sum(bool(np.isfinite(s.rpe)) for s in mine),
            "rpe_8_or_more": sum(s.rpe >= 8 for s in mine),
            "rpe_9_or_more": sum(s.rpe >= 9 for s in mine),
            "seconds_before_first_rep": round(float(np.median([s.start for s in mine])) / SAMPLE_RATE, 2),
            "seconds_after_last_rep": round(float(np.median([len(s.channels) - s.end for s in mine])) / SAMPLE_RATE, 2),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", action="store_true", help="only say what the cache holds")
    args = parser.parse_args()
    if not args.summary:
        began = time.monotonic()
        print("left out:", build_cache(), f"{time.monotonic() - began:.0f} s, {CACHE.stat().st_size / 1e6:.0f} MB")
    print(json.dumps(summary(load_sets(None)), indent=1))


if __name__ == "__main__":
    main()
