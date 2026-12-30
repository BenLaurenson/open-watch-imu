"""Real wrist recordings with a licence that allows training a shipped model: everyday life, sport, warm-ups and lifts.

| Dataset         | Licence   | Source                                    | What is in it                              |
|-----------------|-----------|-------------------------------------------|--------------------------------------------|
| WISDM           | CC BY 4.0 | https://doi.org/10.24432/C5HK59 (UCI 507) | 51 people, Wear OS watch, 18 daily tasks   |
| RealDISP        | CC BY 4.0 | https://doi.org/10.24432/C5GP6D (UCI 305) | 17 people, both forearms, 33 warm-up and cardio activities |
| Apple Watch Gym | MIT       | Kaggle, see `APPLEWATCH_GYM`              | 1 person, Apple Watch SE, 164 files of 21 lifts |

Attribution, as CC BY asks: G. Weiss, "WISDM Smartphone and Smartwatch Activity and Biometrics Dataset", 2019.
O. Banos, M. Toth and O. Amft, "REALDISP Activity Recognition Dataset", 2014. And for the MIT licence: Shakthi Sairam,
"Gym Workout IMU Dataset", 2025.

Both CC BY statements were read on the UCI pages on 2026-12-24: "sharing and adaptation of the datasets for any
purpose, provided that the appropriate credit is given". Neither dataset ships terms that say otherwise.

`LIFTING_AUDIT` has the licence, provenance and evidence for every lifting dataset looked at, taken or not.

Looked at and left out:

- **BigThree100** (Bremen) is not CC BY 4.0. That licence on its website belongs to the abstract of a dissertation.
  The terms of use and the codebook inside the archive both forbid commercial use. See `load_bigthree100`. Since Phase G
  it is used for a private model all the same, from outside this folder and only on request.
- **Biceps fatigue** (Zenodo 3698242, CC BY 4.0) holds four recordings, not ten people. The other six sheets are the
  same samples times a constant, so no split by person can be honest.
- **uLift** (GitHub) and Soro et al.'s **CrossFit** watches (Google Drive) state no licence for the data.

- **StrengthSense** (Zenodo 17424677) is tagged CC BY 4.0, but its description and its Data Use Agreement allow
  non-commercial research inside Europe only and forbid redistribution. See `load_strengthsense`.
- **PAMAP2** (UCI 231) is tagged CC BY 4.0, but its own readme offers it "for academic research". The two datasets
  above cover the same activities without that doubt.
- **RecGym** (UCI 1128, CC BY 4.0): the archive on UCI is damaged, its first 60 MB are zeros. The copy on Hugging Face
  is whole, but its acceleration came with gravity already subtracted. See `load_recgym`.
- **Tracking Barbell Exercises** and **LEAN** (GitHub) state no licence.
- **MM-Fit** is the blind test. Nothing in this module may ever read it.

WISDM and RealDISP have no weighted lifts. They teach the model what is *not* a set, which is what the wrist does all
day. Apple Watch Gym has nothing but lifts, by one person, and is kept for validation. See `SOLO_SPLITS`.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, resample_poly

from .datasets import SAMPLE_RATE, STANDARD_GRAVITY, WINDOW, Recording, split_gravity
from .labels import NULL_INDEX, UNKNOWN_EXERCISE, index_of

SPLITS = ("train", "val", "test")
SPLIT_SHARES = (0.65, 0.15, 0.20)
# Everybody each dataset has, including people whose recordings turn out to be unusable.
PEOPLE = {"wisdm": range(1600, 1651), "realdisp": range(1, 18)}
# One person cannot be divided. Everything they lifted goes to one split, and validation is the choice that can still be
# changed: people once trained on can never be held out again.
SOLO_SPLITS = {"applewatch-gym-1": "val"}

LEFT, RIGHT = "left", "right"


@dataclass
class Session:
    """An unbroken recording of one wrist in the canonical frame, with what the person did."""

    name: str
    group: str
    source: str
    channels: np.ndarray  # [T, 9] float32
    # First and last sample + 1, activity, and class index. None marks activities with no safe label.
    spans: list[tuple[int, int, str, int | None]] = field(default_factory=list)
    reps: int = 0  # in the one set of a lifting session, 0 when the label cannot be trusted


class DatasetTermsError(RuntimeError):
    """The dataset's terms do not allow what Kinetix would do with it."""


class DatasetSignalError(RuntimeError):
    """The recordings lack something that no processing can bring back."""


# MARK: Splits


@cache
def _split_table() -> dict[str, str]:
    table = {}
    for dataset, people in PEOPLE.items():
        groups = np.array([f"{dataset}-{person}" for person in people])
        np.random.default_rng(0).shuffle(groups)
        edges = np.round(np.cumsum(SPLIT_SHARES)[:-1] * len(groups)).astype(int)
        for split, part in zip(SPLITS, np.split(groups, edges), strict=True):
            table |= dict.fromkeys(part.tolist(), split)
    return table | SOLO_SPLITS


def split_of(group: str) -> str:
    """Which split a person belongs to.

    The answer never depends on what else is loaded. `split_by_group` shuffles the people it is given, so adding a
    dataset or skipping a file would move people between its parts, and a held-out person could be trained on.
    """
    return _split_table()[group]


# MARK: Canonical frame


def to_canonical(accel: np.ndarray, gyro: np.ndarray, side: str, y_to_thumb: bool) -> tuple[np.ndarray, np.ndarray]:
    """Total acceleration in g with Core Motion's sign, and rotation rate, in the left-wrist frame.

    Args:
        accel: `[T, 3]` m/s², as research sensors and Android report it: +1 g upwards when still.
        gyro: `[T, 3]` rad/s.
        side: The wrist it was worn on.
        y_to_thumb: How a right-wrist sensor faces. A sensor obeys the right-hand rule on either arm, so on the
            right it has either X toward the elbow, as a watch does, or Y toward the thumb, as a sensor does
            whose X points to the hand on both arms.
    """
    if side == LEFT:
        vector = spin = np.array([1.0, 1.0, 1.0])
    elif y_to_thumb:
        vector, spin = np.array([1.0, -1.0, 1.0]), np.array([-1.0, 1.0, -1.0])
    else:
        vector, spin = np.array([-1.0, 1.0, 1.0]), np.array([1.0, -1.0, -1.0])
    return -accel / STANDARD_GRAVITY * vector, gyro * spin


def _with_gravity(sessions: list[Session], totals: list[np.ndarray], gyros: list[np.ndarray]) -> list[Session]:
    for session, channels in zip(sessions, split_gravity(totals, gyros), strict=True):
        session.channels = channels
    return sessions


def _runs(keys: np.ndarray) -> Iterator[tuple[int, int]]:
    """Start and end of every stretch of equal values."""
    if len(keys):
        edges = np.flatnonzero(keys[1:] != keys[:-1]) + 1
        yield from zip([0, *edges], [*edges, len(keys)], strict=True)


# MARK: WISDM
# LG G Watch on the dominant hand, 20 Hz, m/s² and rad/s. People wore it on either wrist and either way up, and
# four recordings use other axes altogether.

WISDM_ACTIVITIES = {
    "A": "walking",
    "B": "jogging",
    "C": "stairs",
    "D": "sitting",
    "E": "standing",
    "F": "typing",
    "G": "brushing teeth",
    "H": "eating soup",
    "I": "eating chips",
    "J": "eating pasta",
    "K": "drinking",
    "L": "eating a sandwich",
    "M": "kicking a ball",
    "O": "playing catch",
    "P": "dribbling a ball",
    "Q": "writing",
    "R": "clapping",
    "S": "folding clothes",
}
WISDM_RATE = 20.0
WISDM_MAX_GAP = 0.5


@dataclass(frozen=True)
class Wearing:
    side: str
    upside_down: bool


def wisdm_wearing(mean_accel: dict[str, np.ndarray]) -> Wearing | None:
    """Works out how somebody wore the watch, or None when the recording does not say.

    When the arm hangs, the pull on X tells which way the hand is. With the palm down on a desk the little-finger
    side is always the lower one, so the sign of Y tells which way up the watch is.

    Args:
        mean_accel: Mean raw acceleration in g for each activity letter.
    """
    hanging = [mean_accel[k] for k in "AE" if k in mean_accel]
    desk = [mean_accel[k][1] for k in "FQ" if k in mean_accel]
    if len(hanging) < 2 or not desk:
        return None
    if any(abs(v[0]) > 0.5 and v[0] * hanging[0][0] < 0 for v in hanging):
        return None  # changed wrists or turned the watch part way through
    x, y, _ = np.mean(hanging, axis=0)
    # Below this the arm did not hang along X, so the axes are not the watch's.
    if abs(x) < 0.4 or abs(x) < 1.1 * abs(y) or abs(np.mean(desk)) < 0.05:
        return None
    upside_down = bool(np.mean(desk) > 0)
    # A right wrist worn normally reads +1 g along X.
    return Wearing(RIGHT if (x > 0) != upside_down else LEFT, upside_down)


def _wisdm_table(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Activity letters `[N]` and `[N, 4]` nanoseconds, x, y, z."""
    text = io.StringIO(raw.decode().replace(";", ""))
    row = np.dtype([("who", "i8"), ("activity", "U1"), ("t", "f8"), ("x", "f8"), ("y", "f8"), ("z", "f8")])
    table = np.atleast_1d(np.loadtxt(text, delimiter=",", dtype=row))
    return table["activity"], np.stack([table[c] for c in ("t", "x", "y", "z")], axis=1)


def _wisdm_archive(path: Path) -> zipfile.ZipFile:
    outer = zipfile.ZipFile(path / "wisdm.zip" if path.is_dir() else path)
    inner = next((n for n in outer.namelist() if n.endswith("wisdm-dataset.zip")), None)
    return zipfile.ZipFile(io.BytesIO(outer.read(inner))) if inner else outer


def wisdm_sessions(path: Path) -> list[Session]:
    """Every activity of everybody whose watch orientation is known. `path` is the zip from UCI or its folder."""
    archive = _wisdm_archive(path)
    names = {Path(n).name: n for n in archive.namelist() if "/raw/watch/" in n and n.endswith(".txt")}
    sessions, totals, gyros = [], [], []
    for accel_name in sorted(n for n in names if "_accel_" in n):
        person = accel_name.split("_")[1]
        gyro_name = accel_name.replace("accel", "gyro")
        if gyro_name not in names:
            continue
        accel_label, accel = _wisdm_table(archive.read(names[accel_name]))
        gyro_label, gyro = _wisdm_table(archive.read(names[gyro_name]))
        means = {k: accel[accel_label == k, 1:].mean(axis=0) / STANDARD_GRAVITY for k in np.unique(accel_label)}
        wearing = wisdm_wearing(means)
        if wearing is None:
            continue
        turn = np.array([-1.0, -1.0, 1.0]) if wearing.upside_down else np.ones(3)
        for letter, activity in WISDM_ACTIVITIES.items():
            a, w = accel[accel_label == letter], gyro[gyro_label == letter]
            for number, (acc, rate) in enumerate(_wisdm_pieces(a, w)):
                total, spin = to_canonical(acc * turn, rate * turn, wearing.side, y_to_thumb=False)
                if len(total) < 2 * WINDOW:
                    continue
                sessions.append(
                    Session(
                        f"wisdm-{person} {activity} {number}",
                        f"wisdm-{person}",
                        "wisdm",
                        np.empty(0),
                        [(0, len(total), activity, NULL_INDEX)],
                    )
                )
                totals.append(total)
                gyros.append(spin)
    return _with_gravity(sessions, totals, gyros)


def _wisdm_pieces(accel: np.ndarray, gyro: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Acceleration and rotation on one 50 Hz clock, cut where either sensor stopped.

    The two sensors tick apart. Filtering up from 20 Hz keeps the signal smooth, where straight lines between
    samples would leave corners that no watch produces and that a model could learn to spot.
    """
    if not len(accel) or not len(gyro):
        return
    accel, gyro = (np.unique(x, axis=0) for x in (accel, gyro))
    accel, gyro = (x[np.concatenate([[True], np.diff(x[:, 0]) > 0])] for x in (accel, gyro))
    start, end = max(accel[0, 0], gyro[0, 0]), min(accel[-1, 0], gyro[-1, 0])
    breaks = [start]
    for x in (accel, gyro):
        for i in np.flatnonzero(np.diff(x[:, 0]) > WISDM_MAX_GAP * 1e9):
            breaks += [x[i, 0], x[i + 1, 0]]
    breaks = sorted({b for b in breaks if start <= b < end} | {end})
    for a, b in zip(breaks, breaks[1:], strict=False):
        clock = np.arange(a, b, 1e9 / WISDM_RATE)
        middle = (a + b) / 2
        inside = all(
            x[np.searchsorted(x[:, 0], middle), 0] - x[np.searchsorted(x[:, 0], middle) - 1, 0] <= WISDM_MAX_GAP * 1e9
            for x in (accel, gyro)
        )
        if not inside or len(clock) < 2 * WINDOW * WISDM_RATE / SAMPLE_RATE:
            continue
        yield tuple(
            resample_poly(
                np.stack([np.interp(clock, x[:, 0], x[:, c]) for c in (1, 2, 3)], axis=1), 5, 2, padtype="line"
            )
            for x in (accel, gyro)
        )


# MARK: RealDISP
# Xsens units on both forearms near the wrist, 50 Hz, m/s² and rad/s, X toward the hand on both arms.

REALDISP_ACTIVITIES = {
    1: "walking",
    2: "jogging",
    3: "running",
    4: "jump up",
    5: "jump front and back",
    6: "jump sideways",
    7: "jumping jacks",
    8: "jump rope",
    9: "trunk twist, arms stretched",
    10: "trunk twist, elbows bent",
    11: "waist bends forward",
    12: "waist rotation",
    13: "waist bends, opposite foot",
    14: "reach heels backwards",
    15: "lateral bend",
    16: "lateral bend, arm up",
    17: "forward stretching",
    18: "upper and lower body twist",
    19: "arms lateral elevation",
    20: "arms frontal elevation",
    21: "frontal hand claps",
    22: "arms frontal crossing",
    23: "shoulder rotation, high",
    24: "shoulder rotation, low",
    25: "arms inner rotation",
    26: "knees to the breast",
    27: "heels to the backside",
    28: "crouching",
    29: "knees bend forward",
    30: "rotation on the knees",
    31: "rowing machine",
    32: "elliptical",
    33: "cycling",
}
# The same rules as for RecoFit. Bodyweight exercise trains the active head only, and that includes raising the
# arms without weights, which looks like a raise but goes higher and faster than anybody lifts.
REALDISP_UNKNOWN = {4, 5, 6, 7, 19, 20, 28, 29}
# Warm-up drills. Null, like RecoFit's stretches, because nobody wants them logged as sets.
REALDISP_WARM_UP = {*range(9, 19), *range(21, 26), 30}
# Neither clearly a warm-up nor clearly exercise. Not used at all.
REALDISP_SKIPPED = {26, 27}

# Forearm sensors in columns 3 to 119: right lower arm first, left lower arm fifth, thirteen columns each.
_REALDISP_COLUMNS = {RIGHT: range(2, 8), LEFT: range(54, 60)}
# Mean gravity while walking with a watch on, in the canonical frame. A sensor that people strapped on themselves
# and that disagrees by more than 30 degrees sits turned on the arm.
WALKING_GRAVITY = np.array([0.91, 0.32, -0.12])
REALDISP_LEAST_ALIGNMENT = 0.87


def realdisp_label(activity: int) -> int | None:
    if activity in REALDISP_SKIPPED or activity not in REALDISP_ACTIVITIES:
        return None
    return UNKNOWN_EXERCISE if activity in REALDISP_UNKNOWN else NULL_INDEX


def alignment(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine between two directions."""
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))


def realdisp_sessions(path: Path) -> list[Session]:
    """Both forearms of everybody. `path` is the zip from UCI or its folder.

    Leaves out the "mutual" recordings, whose sensors were turned on purpose, and sensors that turn out to sit
    crooked. Time between two exercises has no label in the dataset, so its spans have none either.
    """
    archive = zipfile.ZipFile(path / "realdisp.zip" if path.is_dir() else path)
    sessions, totals, gyros = [], [], []
    for name in sorted(n for n in archive.namelist() if n.endswith(("_ideal.log", "_self.log"))):
        person = "".join(filter(str.isdigit, Path(name).stem.split("_")[0]))
        columns = [0, 1, *_REALDISP_COLUMNS[RIGHT], *_REALDISP_COLUMNS[LEFT], 119]
        with archive.open(name) as f:
            table = np.loadtxt(io.TextIOWrapper(f), usecols=columns, ndmin=2)
        seconds, activity = table[:, 0] + table[:, 1] * 1e-6, table[:, -1].astype(int)
        # Recordings that were paused and carried on start their clock again.
        jump = np.diff(seconds)
        cuts = np.flatnonzero((jump < 0) | (jump > 0.25)) + 1
        for side, first in ((RIGHT, 2), (LEFT, 8)):
            total, spin = to_canonical(table[:, first : first + 3], table[:, first + 3 : first + 6], side, True)
            walking = total[activity == 1]
            if not len(walking) or alignment(walking.mean(axis=0), WALKING_GRAVITY) < REALDISP_LEAST_ALIGNMENT:
                continue
            for number, (start, end) in enumerate(zip([0, *cuts], [*cuts, len(table)], strict=True)):
                if end - start < 2 * WINDOW:
                    continue
                spans = [
                    (a, b, REALDISP_ACTIVITIES.get(k, "unlabelled"), realdisp_label(k))
                    for a, b in _runs(activity[start:end])
                    for k in [int(activity[start + a])]
                ]
                title = f"{Path(name).stem.replace('subject', 'realdisp-')} {side} {number}"
                sessions.append(Session(title, f"realdisp-{person}", "realdisp", np.empty(0), spans))
                totals.append(total[start:end])
                gyros.append(spin[start:end])
    return _with_gravity(sessions, totals, gyros)


# MARK: Apple Watch Gym
# Apple Watch SE on the left wrist, 100 Hz, recorded with the Sensor Logger app. One file for each set, named after
# date, exercise, weight, set and reps. Core Motion's own fused channels, so nothing has to be rebuilt.

APPLEWATCH_GYM = "https://www.kaggle.com/datasets/shakthisairam123/gym-workout-imu-dataset"
APPLEWATCH_DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/shakthisairam123/gym-workout-imu-dataset"
APPLEWATCH_SHA256 = "acf2fbf6d10f6dc7cfff7441116e90fb01d3294b81b9359f5ea3372f881341e8"
APPLEWATCH_CACHE = "sessions.npz"
APPLEWATCH_RATE = 100.0

# A lift counts as one of our classes when a lifter would log it under that name and no class describes it better. An
# assisted pull-up is a pull-up to the wrist, as RecoFit's knee push-up is a push-up. An incline dumbbell press is not
# a flat one, because the classes tell the two apart for the barbell. None trains the active head only.
APPLEWATCH_EXERCISES: dict[str, tuple[str, str | None]] = {
    "SBLP": ("Straight Bar Lat Pulldown", "lat-pulldown"),
    "CGCR": ("Close grip Cable Row", "seated-cable-row"),
    "NGCR": ("Neutral Grip Cable Row", "seated-cable-row"),
    "MGTBR": ("Mid Grip T bar rows", None),
    "AIDBC": ("Alternating Incline Dumbbell Bicep Curl", "dumbbell-bicep-curl"),
    "IDBC": ("Incline Dumbbell Bicep Curl", "dumbbell-bicep-curl"),
    "PREC": ("Preacher Curls", None),
    "DWC": ("Dumbbell Wrist Curl", None),
    "30BP": ("30deg Incline Bench Press", "barbell-incline-bench-press"),
    "30DBP": ("30 Incline Dumbbell Bench Press", None),
    "45DBP": ("45 Incline Dumbbell Bench Press", None),
    "MIBP": ("Machine Incline Bench Press", None),
    "DSP": ("75 deg Dumbbell Shoulder Press", "dumbbell-shoulder-press"),
    "MSP": ("Machine Shoulder Press", None),
    "DLR": ("Dumbbell Lateral Raise", "dumbbell-lateral-raise"),
    "SACLR": ("Single Arm Cable Lateral Raise", None),
    "MTE": ("Machine Tricep Extension", None),
    "SAODTE": ("Single Arm Overhead Dumbbell Tricep Ext", "dumbbell-overhead-tricep-extension"),
    "SAOCTE": ("Single Arm Overhead Cable Tricep Ext", None),
    "CGOCTE": ("Close Grip Overhead Cable Tricep Ext", None),
    "APULL": ("Assisted Pullup", "pull-up"),
}

_APPLEWATCH_COLUMNS = [
    "secondsElapsed",
    *(f"wristMotion_rotationRate{a}" for a in "XYZ"),
    *(f"wristMotion_gravity{a}" for a in "XYZ"),
    *(f"wristMotion_acceleration{a}" for a in "XYZ"),
    *(f"wristMotion_quaternion{a}" for a in "WXYZ"),
]
# The author's own advice: the sensor lags at the start, and the watch is tapped at both ends.
APPLEWATCH_TRIM = 1.5

# The other arm did the work when this one moved by less than this share of what the exercise usually takes.
IDLE_ARM = 0.4
# How far the reps in the signal may be from the label before the set is not used at all.
REPS_SHARE = (0.6, 1.5)


def applewatch_channels(raw: bytes) -> tuple[np.ndarray, float, float]:
    """One file as `[T, 9]` at 50 Hz, the length its gravity had, and which way that pointed.

    Three files were exported in Android's convention, m/s² with gravity upwards, and nothing in them says so. The
    orientation quaternion does: its reference frame has Z upwards, which Core Motion's gravity opposes. The direction
    is the cosine between the two, so -1 is Core Motion and +1 is Android. Rotation rate is the same in both.
    """
    header, _, body = raw.partition(b"\n")
    names = header.decode().strip().split(",")
    columns = [names.index(c) for c in _APPLEWATCH_COLUMNS]
    table = np.genfromtxt(io.BytesIO(body), delimiter=",", usecols=columns)
    table = table[np.isfinite(table).all(axis=1)]  # blank until the sensor starts, and never after that
    spin, gravity, accel, (w, x, y, z) = table[:, 1:4], table[:, 4:7], table[:, 7:10], table[:, 10:14].T
    unit = float(np.median(np.linalg.norm(gravity, axis=1)))
    up = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1)
    facing = float((gravity / unit * up).sum(axis=1).mean())
    core_motion = abs(unit - 1) < 0.01 and facing < -0.95
    android = abs(unit / STANDARD_GRAVITY - 1) < 0.01 and facing > 0.95
    if not (core_motion or android):
        raise DatasetSignalError(f"gravity of length {unit:.3f} at {facing:+.2f} to the quaternion fits no known export")
    scale = (1 if core_motion else -1) / unit
    trim = int(APPLEWATCH_TRIM * APPLEWATCH_RATE)
    channels = np.concatenate([accel * scale, spin, gravity * scale], axis=1)[trim:-trim]
    # Filters below 25 Hz before it drops every second sample.
    channels = resample_poly(channels, 1, round(APPLEWATCH_RATE / SAMPLE_RATE), padtype="line")
    channels[:, 6:9] /= np.linalg.norm(channels[:, 6:9], axis=1, keepdims=True)
    return channels.astype(np.float32), unit, facing


@dataclass(frozen=True)
class Reps:
    """The regular stretch of a recording."""

    start: int
    end: int
    count: int
    swing: float  # how far gravity moves over a rep, RMS in g


def _likeness(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = (a * b).sum(axis=(-2, -1))
    return dot / np.maximum(np.sqrt((a**2).sum(axis=(-2, -1)) * (b**2).sum(axis=(-2, -1))), 1e-9)


def _cycles(gravity: np.ndarray, peaks: np.ndarray, points: int = 24) -> np.ndarray:
    """`[peaks - 1, points, 3]`: how gravity moves from each peak to the next, without its mean."""
    clock = np.arange(len(gravity))
    at = np.linspace(peaks[:-1], peaks[1:], points, axis=1)
    cycles = np.stack([np.interp(at, clock, g) for g in gravity.T], axis=2)
    return cycles - cycles.mean(axis=1, keepdims=True)


def find_reps(gravity: np.ndarray) -> Reps | None:
    """Finds the set in `[T, 3]` gravity at 50 Hz, or None when nothing repeats at least four times.

    Peaks of one axis cut the recording into cycles, and a set is a stretch in which each cycle looks like the one
    before on all three axes. That is tried for every axis, direction and size of peak. The stretch that covers the
    most time with the best likeness wins, so cutting a rep in two gains nothing. When somebody forgot to stop the
    watch, later sets of something else follow, so the earliest good stretch is taken.
    """
    smooth = gaussian_filter1d(gravity.astype(float), 0.15 * SAMPLE_RATE, axis=0)
    found: list[tuple[float, Reps]] = []
    for axis in range(3):
        for signal in (smooth[:, axis], -smooth[:, axis]):
            for prominence in (0.04, 0.08, 0.15, 0.3, 0.6):
                peaks, _ = find_peaks(signal, prominence=prominence, distance=SAMPLE_RATE)
                if len(peaks) >= 4:
                    found += _regular_stretches(smooth, signal, peaks)
    if not found:
        return None
    good = [(score, r) for score, r in found if score >= 0.6 * max(s for s, _ in found)]
    earliest = min((r for _, r in good), key=lambda r: r.start)
    middle = (earliest.start + earliest.end) / 2
    return max((g for g in good if g[1].start < middle), key=lambda g: g[0])[1]


def _regular_stretches(gravity: np.ndarray, signal: np.ndarray, peaks: np.ndarray) -> Iterator[tuple[float, Reps]]:
    cycles, length = _cycles(gravity, peaks), np.diff(peaks)
    size = np.sqrt((cycles**2).mean(axis=1).sum(axis=1))

    def ratio(x: np.ndarray) -> np.ndarray:
        return np.maximum(x[1:] / x[:-1], x[:-1] / x[1:])

    alike = (_likeness(cycles[1:], cycles[:-1]) > 0.75) & (ratio(length) < 2) & (ratio(size) < 2)
    for a, b in _runs(alike):
        if not alike[a] or b - a < 2:
            continue
        core = slice(a, b + 1)
        typical = np.median(cycles[core], axis=0)
        usual_length, usual_size = np.median(length[core]), np.median(size[core])
        fit = _likeness(cycles, typical)
        lengths, sizes = length / usual_length, size / usual_size
        close = (fit > 0.6) & (lengths > 0.4) & (lengths < 2.5) & (sizes > 0.4) & (sizes < 2.5)
        neat = (fit > 0.8) & (lengths > 0.5) & (lengths < 2) & (sizes > 0.6) & (sizes < 1.6)
        first, last = a, b
        # Reach outwards over reps that are less alike, and over one that is not alike at all.
        while True:
            if first > 0 and close[first - 1]:
                first -= 1
            elif first > 1 and close[first - 2] and lengths[first - 1] < 3:
                first -= 2
            elif last < len(close) - 1 and close[last + 1]:
                last += 1
            elif last < len(close) - 2 and close[last + 2] and lengths[last + 1] < 3:
                last += 2
            else:
                break
        # Picking the weight up is no rep, so the outermost ones have to be good.
        while first < a and not neat[first]:
            first += 1
        while last > b and not neat[last]:
            last -= 1

        score = float((length[first : last + 1] * (np.clip(fit[first : last + 1], 0, 1) - 0.5)).sum())
        start, end = peaks[first], peaks[last + 1]
        tops = signal[peaks[first : last + 2]]
        lows = [signal[i:j].min() for i, j in zip(peaks[first : last + 1], peaks[first + 1 : last + 2], strict=True)]
        rests_at_peak = (signal[start:end] > (np.median(tops) + np.median(lows)) / 2).mean() > 0.5
        count = last - first + 2
        if rests_at_peak:
            count -= 1  # n reps lie between n + 1 rests
        else:
            start, end = max(start - usual_length / 2, 0), min(end + usual_length / 2, len(signal))
        yield score * count**0.25, Reps(int(start), int(end), int(count), float(usual_size))


def _applewatch_name(name: str) -> tuple[str, int]:
    """Exercise code and reps from "011224_APULL_W61_S1_R12-2024-12-01_07-36-28.csv". Some lack the R."""
    match = re.fullmatch(r"\d{6}_([A-Z0-9]+)_W[\d_]+_S\d+_R?(\d+)-[\d_-]+\.csv", name)
    if not match:
        raise ValueError(f"{name!r} is not named like the others")
    return match[1], int(match[2])


def build_applewatch_cache(archive: Path, cache: Path) -> None:
    """Converts the archive from Kaggle once. It can be deleted afterwards."""
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    names, parts, rows = [], [], []
    with zipfile.ZipFile(archive) as z:
        for path in sorted(n for n in z.namelist() if n.endswith(".csv")):
            channels, unit, facing = applewatch_channels(z.read(path))
            reps = find_reps(channels[:, 6:9])
            names.append(Path(path).name)
            parts.append(channels)
            rows.append([unit, facing, *((reps.start, reps.end, reps.count, reps.swing) if reps else [0] * 4)])
    partial = cache.with_suffix(".partial.npz")
    np.savez_compressed(
        partial,
        names=np.array(names),
        lengths=np.array([len(p) for p in parts]),
        channels=np.concatenate(parts),
        table=np.array(rows, dtype=np.float64),
        sha256=np.array(digest),
    )
    partial.replace(cache)


def applewatch_gym_table(path: Path) -> dict[str, np.ndarray]:
    """What the cache holds. `table` has a row for each file: length and direction of its raw gravity, then first and
    last sample + 1, reps and swing of the set in it."""
    if not (path / APPLEWATCH_CACHE).exists():
        build_applewatch_cache(path / "raw.zip", path / APPLEWATCH_CACHE)
    with np.load(path / APPLEWATCH_CACHE, allow_pickle=False) as cache:
        return dict(cache)


def applewatch_gym_sessions(path: Path) -> list[Session]:
    """Every file, with a labelled span for the set in it and spans without a label for the time around it.

    The files label everything in them as the exercise, including up to four minutes of walking around and of other
    exercises. So the set is looked for in the signal, without looking at the label, and the two are compared. A label
    within one rep is believed. Further off, `reps` is 0. Far off, or when the watch arm hardly moved, there is no set.
    """
    cache = applewatch_gym_table(path)
    keys = [_applewatch_name(n) for n in cache["names"].tolist()]
    codes, swing = np.array([code for code, _ in keys]), cache["table"][:, 5]
    usual = {code: np.median(swing[(codes == code) & (swing > 0)]) for code in set(codes.tolist())}
    sessions = []
    edges = np.concatenate([[0], np.cumsum(cache["lengths"])])
    for i, (code, labelled) in enumerate(keys):
        channels = cache["channels"][edges[i] : edges[i + 1]]
        start, end, count = (int(v) for v in cache["table"][i, 2:5])
        title, slug = APPLEWATCH_EXERCISES[code]
        close = abs(count - labelled) <= 1
        plausible = close or REPS_SHARE[0] * labelled <= count <= REPS_SHARE[1] * labelled
        found = count > 0 and plausible and swing[i] >= IDLE_ARM * usual[code]
        around = f"around {title}"
        spans = [(0, len(channels), around, None)]
        if found:
            label = index_of(slug) if slug else UNKNOWN_EXERCISE
            spans = [(0, start, around, None), (start, end, title, label), (end, len(channels), around, None)]
        name = f"applewatch-gym {Path(cache['names'][i]).stem}"
        spans = [s for s in spans if s[1] > s[0]]
        reps = labelled if found and close else 0
        sessions.append(Session(name, "applewatch-gym-1", "applewatch-gym", channels, spans, reps))
    return sessions


# MARK: Refused


def load_bigthree100(public_dir: Path, split: str | None = "train", allow_noncommercial: bool = False) -> list[Recording]:
    """Raises unless told that the use is private and non-commercial. 101 people squat, bench and deadlift with an Apple Watch.

    The website's terms of use, shown before the download, read: "The BigThree100 dataset is free to use for
    non-commercial research and private purposes. Commercial use is not permitted without prior written permission."
    BigThree100-Codebook.md inside the archive says the same. The CC BY 4.0 on the "About" page is the licence of the
    dissertation whose abstract is quoted there. Written permission would have to come from daenekba@uni-bremen.de.

    Args:
        allow_noncommercial: Whoever sets this says that nobody will sell what comes out, and that includes every model
            trained on it. Nothing in Kinetix sets it by default, and `load_all_lifting` never does.
    """
    if not allow_noncommercial:
        raise DatasetTermsError("BigThree100 may not be used here: its terms forbid commercial use without permission.")
    from . import bigthree100

    cache = Path(public_dir).parent / bigthree100.CACHE.relative_to(bigthree100.CACHE.parents[1])
    return bigthree100.recordings(bigthree100.load_sets(split, cache))


def load_recgym(public_dir: Path, split: str | None = "train") -> list[Recording]:
    """Always raises. The licence is fine, the signal is not.

    The model needs gravity, and RecGym's acceleration came without it. Held still, the wrist reads nothing instead of
    1 g, and no direction that turns with the gyro explains any of the signal, whatever the gyro's scale. The same test
    finds 1.00 g in Apple Watch Gym. Gyro and gravity-free acceleration do not say which way is down, so gravity could
    only be made up. The paper also does not say which way the sensor faced, and without gravity nothing can tell.
    """
    raise DatasetSignalError("RecGym cannot be used: its acceleration has no gravity in it, and none can be rebuilt.")


# MARK: Audit

# Every lifting dataset looked at on 2026-12-25. `verify_axes.py --phase-e` copies it into axis_report_phase_e.json.
LIFTING_AUDIT: dict[str, dict[str, object]] = {
    "applewatch-gym": {
        "used": True,
        "url": APPLEWATCH_GYM,
        "sha256": APPLEWATCH_SHA256,
        "licence": "MIT, set by the author who recorded it (Shakthi Sairam, 2025-01-18)",
        "sensor": "Apple Watch SE, Core Motion device motion through the Sensor Logger app",
        "placement": "left wrist for all exercises, crown towards the hand",
        "native_rate_hz": 100,
        "people": 1,
        "people_note": "The page describes one recording person and the files name nobody, so all of it is one group.",
    },
    "bigthree100": {
        "used": False,
        "why": "Terms of use and codebook allow non-commercial use only. Not CC BY 4.0.",
        "private_use": "Since 2026-12-27 a private, non-commercial model trains on it (kinetix_ml/bigthree100.py, Phase G). "
        "No model that did may be sold or shipped to customers.",
        "url": "https://digital-media-lab.uni-bremen.de/BigThree100/",
        "archive": "https://digital-media-lab.uni-bremen.de/BigThree100/data/full-dataset.zip (26.6 GB)",
        "licence": "The BigThree100 dataset is free to use for non-commercial research and private purposes. Commercial "
        "use is not permitted without prior written permission.",
        "licence_in_archive": "The dataset is available for non-commercial use. [...] Commercial use requires prior "
        "written permission. (BigThree100-Codebook.md)",
        "sensor": "Apple Watch",
        "placement": "right wrist",
        "people": 101,
        "sets": 1209,
    },
    "recgym": {
        "used": False,
        "why": "Acceleration was published without gravity, which the model needs and which cannot be rebuilt.",
        "url": "https://doi.org/10.24432/C5PW4K",
        "copy_tested": "https://huggingface.co/datasets/yonful/gem-analysis-recgym (RecGym.csv)",
        "sha256": "2031c077a57e93d6b5c39da198470cb6c9b1a3c0652ab57cfc5d6a39bfa840e9",
        "licence": "CC BY 4.0 (UCI and the authors' page). The MIT tag on Hugging Face is the uploader's.",
        "placement": "wrist, side and direction not stated",
        "native_rate_hz": 20,
        "people": 10,
        # Medians over 120 bouts of 2 s windows for each exercise and gyro range (250 to 2000 deg/s at full scale).
        "gravity_explains": {"best_of_all": 0.0, "ArmCurl": -0.1, "BenchPress": 0.0, "Squat": -0.02, "Null": 0.0},
        "gravity_explains_control": {"apple watch, total acceleration": 0.69, "apple watch, without gravity": -0.03},
    },
    "biceps-fatigue": {
        "used": False,
        "why": "Ten sheets hold four recordings. Six are copies multiplied by a constant, passed off as other people.",
        "url": "https://doi.org/10.5281/zenodo.3698242",
        "licence": "CC BY 4.0",
        # Correlation of all six channels is above 0.99999 and 99.5% of the samples share the exact ratio.
        "copies": {
            "P0": "0.90253 x P6",
            "P2": "P0",
            "P8": "0.81456 x P6",
            "P7": "0.84320 x P4",
            "P5": "0.91230 x P3",
            "P9": "P5",
        },
        "people": 4,
    },
    "soro-crossfit": {
        "used": False,
        "why": "No licence for the data. CC BY 4.0 is the paper's.",
        "url": "https://doi.org/10.3390/s19030714",
        "people": 54,
    },
    "ulift": {
        "used": False,
        "why": "No licence, and no gyro.",
        "url": "https://github.com/JeiKeiLim/uLift-dataset",
    },
}


# MARK: Loaders


def cut(sessions: list[Session], piece_seconds: float = 60, max_pieces: int = 3) -> list[Recording]:
    """Turns labelled spans into recordings, like `load_recofit`: short pieces, and a few from each long span."""
    piece = int(piece_seconds * SAMPLE_RATE)
    recordings = []
    for session in sessions:
        for start, end, _, label in session.spans:
            starts = np.arange(start, end - WINDOW + 1, piece)
            if label is None or not len(starts):
                continue
            if len(starts) > max_pieces:
                starts = starts[np.linspace(0, len(starts) - 1, max_pieces).round().astype(int)]
            for s in starts:
                x = session.channels[s : min(s + piece, end)]
                recordings.append(Recording.uniform(x, label, label != NULL_INDEX, session.group, session.source))
    return recordings


def load_wisdm(path: Path) -> list[Recording]:
    return cut(wisdm_sessions(path))


def load_realdisp(path: Path) -> list[Recording]:
    return cut(realdisp_sessions(path))


def load_strengthsense(path: Path) -> list[Recording]:
    """Always raises. The contract lists this dataset as CC BY 4.0, which its own terms contradict.

    Zenodo's licence field says CC BY 4.0. The description on the same page says "non-commercial research purposes
    only" and "only for users who are physically located within the European Union member states". The Data Use
    Agreement in the record adds that redistribution is not permitted and that any use means agreeing to it. The
    data was therefore never downloaded, and no axis mapping was guessed. To change this, get written permission
    from Aalto University, then write the loader against the real files.
    """
    raise DatasetTermsError(
        "StrengthSense may not be used here: its Data Use Agreement allows non-commercial research in Europe only."
    )


def extra_real_sessions(public_dir: Path) -> list[Session]:
    """Everyday life, sport and warm-ups that have been downloaded, and nothing else in the folder.

    Lifting stays out, because the `openreal` streams count every event in these sessions as a false alarm.
    `load_all_lifting` has it.
    """
    sessions = []
    if (public_dir / "wisdm/wisdm.zip").exists():
        sessions += wisdm_sessions(public_dir / "wisdm")
    if (public_dir / "realdisp/realdisp.zip").exists():
        sessions += realdisp_sessions(public_dir / "realdisp")
    return sessions


def load_all_extra_real(public_dir: Path, split: str | None = "train") -> list[Recording]:
    """Recordings from every downloaded dataset of `extra_real_sessions`, never from MM-Fit.

    Only people from the training split come back unless asked otherwise, so the benchmark's held-out people cannot
    be trained on by accident. Pass "val" to pick a checkpoint. Do not divide the result with `split_by_group`,
    because it is already divided. `None` returns everybody and is meant for inspection.
    """
    return cut(_only(extra_real_sessions(public_dir), split))


def _only(sessions: list[Session], split: str | None) -> list[Session]:
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS} or None, not {split!r}")
    return [s for s in sessions if split is None or split_of(s.group) == split]


def load_applewatch_gym(public_dir: Path, split: str | None = "train") -> list[Recording]:
    """The sets of Apple Watch Gym, without the time around them. Empty for "train" and "test", see `SOLO_SPLITS`."""
    path = public_dir / "applewatch_gym"
    there = (path / APPLEWATCH_CACHE).exists() or (path / "raw.zip").exists()
    return cut(_only(applewatch_gym_sessions(path) if there else [], split))


def load_all_lifting(public_dir: Path, split: str | None = "train") -> list[Recording]:
    """Real sets from every dataset in this module that may be used and has been downloaded."""
    return load_applewatch_gym(public_dir, split)
