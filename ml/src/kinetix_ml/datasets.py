"""Canonical 50 Hz windows from Kinetix Watch CSVs, RecoFit and MM-Fit, plus training augmentation.

Channels are `[ax, ay, az, gx, gy, gz, grav_x, grav_y, grav_z]` in the canonical wrist frame of
docs/CONTRACT_V2_MOTION_SYNC.md: left wrist, crown right, +X toward the hand, +Y toward the little finger,
+Z out of the watch face.

Signs follow Core Motion, where the raw accelerometer reads `gravity + userAcceleration`. It reads zero in
free fall, so `userAcceleration` is the *negative* of the true acceleration. Android and most research
sensors report the opposite sign for the whole vector.
"""

from __future__ import annotations

import csv
import io
import math
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from .labels import NULL_INDEX, UNKNOWN_EXERCISE, index_of

SAMPLE_RATE = 50.0
WINDOW = 128
HOP = 25
CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz", "grav_x", "grav_y", "grav_z")
CSV_COLUMNS = ("timestamp", *CHANNELS, "exercise_id", "set_id", "rep_index")

# Stored windows carry spare samples on both sides so tempo warping has real signal to stretch into.
MARGIN = 20
CONTEXT = WINDOW + 2 * MARGIN
MAX_TEMPO = CONTEXT / WINDOW

STANDARD_GRAVITY = 9.80665


@dataclass
class Recording:
    """One continuous stretch of 50 Hz signal with a label for every sample."""

    channels: np.ndarray  # [T, 9] float32
    label: np.ndarray  # [T] class index, or UNKNOWN_EXERCISE
    active: np.ndarray  # [T] bool, true while lifting
    group: str  # the person or session. Splits never divide a group.
    source: str

    @classmethod
    def uniform(cls, channels: np.ndarray, label: int, active: bool, group: str, source: str) -> Recording:
        n = len(channels)
        return cls(channels, np.full(n, label), np.full(n, active), group, source)


@dataclass
class WindowSet:
    x: np.ndarray  # [N, 9, CONTEXT] float32
    y: np.ndarray  # [N] class index, or UNKNOWN_EXERCISE
    active: np.ndarray  # [N] float32, 0 or 1
    group: np.ndarray  # [N] str
    source: np.ndarray  # [N] str
    set_id: np.ndarray  # [N] windows of the same set share a number

    def __len__(self) -> int:
        return len(self.y)

    def take(self, index: np.ndarray) -> WindowSet:
        return WindowSet(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    @property
    def model_input(self) -> np.ndarray:
        """[N, 9, 128]: exactly what the watch feeds the model."""
        return self.x[:, :, MARGIN : MARGIN + WINDOW]

    @staticmethod
    def concat(sets: Sequence[WindowSet]) -> WindowSet:
        parts, offset = [], 0
        for s in (s for s in sets if len(s)):
            parts.append((s, s.set_id + offset))
            offset += int(s.set_id.max()) + 1
        if not parts:
            return build_windows([])
        merged = {f.name: np.concatenate([getattr(s, f.name) for s, _ in parts]) for f in fields(WindowSet)}
        merged["set_id"] = np.concatenate([ids for _, ids in parts])
        return WindowSet(**merged)


# MARK: Windowing


def build_windows(
    recordings: Iterable[Recording],
    hop: int = HOP,
    max_per_recording: int | None = None,
    rng: np.random.Generator | None = None,
) -> WindowSet:
    """Slides a 128-sample window over each recording.

    A window counts as lifting when at least half of it is. Its class is then the most common one among the
    lifting samples. Recordings shorter than one window are skipped.
    """
    x, y, active, group, source, set_id = [], [], [], [], [], []
    for number, r in enumerate(recordings):
        starts = np.arange(0, len(r.channels) - WINDOW + 1, hop)
        if max_per_recording is not None and len(starts) > max_per_recording:
            rng = rng or np.random.default_rng(0)
            starts = np.sort(rng.choice(starts, max_per_recording, replace=False))
        padded = np.pad(r.channels, ((MARGIN, MARGIN), (0, 0)), mode="edge").astype(np.float32)
        for start in starts:
            span = slice(start, start + WINDOW)
            lifting = r.active[span]
            is_active = lifting.mean() >= 0.5
            if is_active:
                values, counts = np.unique(r.label[span][lifting], return_counts=True)
                label = int(values[counts.argmax()])
            else:
                label = NULL_INDEX
            x.append(padded[start : start + CONTEXT].T)
            y.append(label)
            active.append(float(is_active))
            group.append(r.group)
            source.append(r.source)
            set_id.append(number)
    return WindowSet(
        x=np.stack(x) if x else np.zeros((0, len(CHANNELS), CONTEXT), np.float32),
        y=np.asarray(y, np.int64),
        active=np.asarray(active, np.float32),
        group=np.asarray(group, dtype=str),
        source=np.asarray(source, dtype=str),
        set_id=np.asarray(set_id, np.int64),
    )


def split_by_group(
    windows: WindowSet, fractions: Sequence[float], seed: int = 0
) -> tuple[WindowSet, ...]:
    """Splits so that no person or session lands in two parts. `fractions` must sum to 1."""
    groups = np.unique(windows.group)
    np.random.default_rng(seed).shuffle(groups)
    edges = np.round(np.cumsum(fractions)[:-1] * len(groups)).astype(int)
    return tuple(windows.take(np.isin(windows.group, part)) for part in np.split(groups, edges))


# MARK: Kinetix Watch CSV


def _resample(t: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Linear interpolation onto a uniform 50 Hz grid."""
    grid = np.arange(t[0], t[-1] + 1e-6, 1 / SAMPLE_RATE)
    return np.stack([np.interp(grid, t, column) for column in values.T], axis=1).astype(np.float32)


def load_watch_csv(path: Path, max_gap: float = 0.25) -> list[Recording]:
    """Reads one Watch export, already in the canonical frame. Each set, and each stretch between sets,
    becomes its own recording. So does the signal on each side of a sensor gap."""
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in CSV_COLUMNS if c not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        rows = list(reader)
    if not rows:
        return []

    try:
        numbers = np.array([[float(row[c]) for c in CSV_COLUMNS[:10]] for row in rows])
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: sensor columns must all be numbers ({error})") from error
    keys = [((row["exercise_id"] or "").strip(), (row["set_id"] or "").strip()) for row in rows]

    keep = np.isfinite(numbers).all(axis=1)
    numbers, keys = numbers[keep], [k for k, ok in zip(keys, keep, strict=True) if ok]
    if not keys:
        return []
    t = numbers[:, 0]
    cuts = [i for i in range(1, len(t)) if keys[i] != keys[i - 1] or not 0 <= t[i] - t[i - 1] <= max_gap]
    recordings = []
    for start, end in zip([0, *cuts], [*cuts, len(t)], strict=True):
        if end - start < WINDOW // 2:
            continue
        label = index_of(keys[start][0])
        recordings.append(
            Recording.uniform(
                _resample(t[start:end], numbers[start:end, 1:]), label, label != NULL_INDEX, path.stem, "watch"
            )
        )
    return recordings


def load_watch_directory(directory: Path) -> list[Recording]:
    return [r for path in sorted(directory.rglob("*.csv")) for r in load_watch_csv(path)]


# MARK: Gravity


def split_gravity(
    totals: Sequence[np.ndarray], gyros: Sequence[np.ndarray], time_constant: float = 1.5, batch: int = 256
) -> list[np.ndarray]:
    """Rebuilds Core Motion's fused channels for sensors that only report total acceleration.

    A complementary filter turns the gravity estimate with the gyro and pulls it slowly toward the
    accelerometer, trusting the accelerometer less the further it reads from 1 g.

    Args:
        totals: `[T, 3]` arrays of `gravity + userAcceleration` in g.
        gyros: `[T, 3]` arrays in rad/s.
    """
    dt = 1 / SAMPLE_RATE
    order = np.argsort([len(t) for t in totals])
    results: list[np.ndarray] = [np.empty(0)] * len(totals)
    for chunk in (order[i : i + batch] for i in range(0, len(order), batch)):
        steps = max(len(totals[i]) for i in chunk)
        acc = np.zeros((steps, len(chunk), 3))
        gyro = np.zeros((steps, len(chunk), 3))
        for column, i in enumerate(chunk):
            acc[: len(totals[i]), column] = totals[i]
            gyro[: len(gyros[i]), column] = gyros[i]
        g = np.stack([np.median(totals[i][: int(SAMPLE_RATE)], axis=0) for i in chunk])
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
        trust = np.exp(-(((np.linalg.norm(acc, axis=2, keepdims=True) - 1) / 0.25) ** 2)) * dt / time_constant
        gravity = np.empty_like(acc)
        for k in range(steps):
            w = gyro[k] * dt
            g = g - np.stack(
                [
                    w[:, 1] * g[:, 2] - w[:, 2] * g[:, 1],
                    w[:, 2] * g[:, 0] - w[:, 0] * g[:, 2],
                    w[:, 0] * g[:, 1] - w[:, 1] * g[:, 0],
                ],
                axis=1,
            )
            g = g + trust[k] * (acc[k] - g)
            g /= np.maximum(np.sqrt((g * g).sum(axis=1, keepdims=True)), 1e-6)
            gravity[k] = g
        for column, i in enumerate(chunk):
            down = gravity[: len(totals[i]), column]
            results[i] = np.concatenate([totals[i] - down, gyros[i], down], axis=1).astype(np.float32)
    return results


def move_along_forearm(total: np.ndarray, gyro: np.ndarray, metres: float) -> np.ndarray:
    """What an accelerometer `metres` closer to the hand would read, in g.

    The forearm is rigid, so both places turn alike and only acceleration differs. With the hand on the floor
    a band near the elbow swings several times as far as a watch does.
    """
    arm = np.array([metres, 0.0, 0.0])
    w = gaussian_filter1d(gyro.astype(float), 1.5, axis=0, mode="nearest")
    turning = np.cross(np.gradient(w, 1 / SAMPLE_RATE, axis=0), arm) + np.cross(w, np.cross(w, arm))
    return total - turning / STANDARD_GRAVITY  # minus, because Core Motion reports acceleration negated


# MARK: RecoFit
# Morris et al., CHI 2014. CDLA-Permissive-2.0, which leaves trained models unrestricted.
# https://github.com/microsoft/Exercise-Recognition-from-Wearable-Sensors

# The band sits on the right upper forearm, not the wrist, so roll about the forearm is only approximate.
# This is the signed axis permutation that best lines up mean gravity with MM-Fit's wrist watches over the
# nine exercises the two datasets share. It is a proper rotation, so the gyro uses it unchanged.
RECOFIT_TO_CANONICAL = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float64)

# From the band to where a watch sits, in metres toward the hand. In RecoFit's own push-ups the point that moves
# least is 0.25 m past the band. That is the wrist joint, planted on the floor, and a watch sits about 5 cm
# short of it.
RECOFIT_BAND_TO_WATCH = 0.20

RECOFIT_EXERCISES = {
    "Chest Press (rack)": "barbell-bench-press",
    "Pushups": "push-up",
    "Pushup (knee or foot variation)": "push-up",
    "Dip": "tricep-dip",
    "Squat Rack Shoulder Press": "barbell-overhead-press",
    "Shoulder Press (dumbbell)": "dumbbell-shoulder-press",
    "Lateral Raise": "dumbbell-lateral-raise",
    "Seated Back Fly": "dumbbell-rear-delt-fly",
    "Dumbbell Row (knee on bench) (right arm)": "dumbbell-single-arm-row",
    "Two-arm Dumbbell Curl (both arms, not alternating)": "dumbbell-bicep-curl",
    "Bicep Curl": "dumbbell-bicep-curl",
    "Biceps Curl (band)": "dumbbell-bicep-curl",
    "Overhead Triceps Extension": "dumbbell-overhead-tricep-extension",
    "Triceps extension (lying down)": "ez-bar-skull-crusher",
    "Triceps Kickback (knee on bench) (right arm)": "dumbbell-tricep-kickback",
    "Squat (kettlebell / goblet)": "dumbbell-goblet-squat",
    "Lunge (alternating both legs, weight optional)": "dumbbell-lunge",
    "Walking lunge": "dumbbell-lunge",
    "Kettlebell Swing": "kettlebell-swing",
}

# Repetitive exercise without a class of its own. These train the active head only.
RECOFIT_UNKNOWN = (
    "Band Pull-Down Row",
    "Burpee",
    "Butterfly Sit-up",
    "Crunch",
    "Dumbbell Deadlift Row",
    "Dumbbell Squat (hands at side)",
    "Jumping Jacks",
    "Lawnmower (right arm)",
    "Medicine Ball Slam",
    "Russian Twist",
    "Sit-up (hands positioned behind head)",
    "Sit-ups",
    "Squat",
    "Squat (arms in front of body, parallel to ground)",
    "Squat (hands behind head)",  # not a stand-in for a barbell squat: the forearm points elsewhere
    "Squat Jump",
    "V-up",
    "Wall Ball",
)

# Cardio and holds count as null because the catalog does not auto-detect them.
RECOFIT_NULL = (
    "Arm Band Adjustment",
    "Device on Table",
    "Dynamic Stretch (at your own pace)",
    "Elliptical machine",
    "Jump Rope",
    "Non-Exercise",
    "Plank",
    "Repetitive Stretching",
    "Rest",
    "Rowing machine",
    "Running (treadmill)",
    "Side Plank Left side",
    "Side Plank Right side",
    "Static Stretch (at your own pace)",
    "Static stretch",
    "Tap Left Device",
    "Tap Right Device",
    "Walk",
    "Wall Squat",
)


def load_recofit(path: Path, piece_seconds: float = 60, max_null_pieces: int = 6) -> list[Recording]:
    """Reads `exercise_data.50.0000_singleonly.mat`. `path` is the file or the folder that holds it.

    Acceleration is moved from the band down to the wrist. Activities whose label is ambiguous for the arm
    wearing the sensor are left out. Long recordings are cut
    into pieces, and at most `max_null_pieces` are kept from any one stretch of null activity.
    """
    from scipy.io import loadmat

    if path.is_dir():
        path = path / "exercise_data.50.0000_singleonly.mat"
    labels = {name: index_of(slug) for name, slug in RECOFIT_EXERCISES.items()}
    labels |= dict.fromkeys(RECOFIT_UNKNOWN, UNKNOWN_EXERCISE) | dict.fromkeys(RECOFIT_NULL, NULL_INDEX)

    piece = int(piece_seconds * SAMPLE_RATE)
    totals, gyros, meta = [], [], []
    for cell in loadmat(path, squeeze_me=True, struct_as_record=False)["subject_data"].flat:
        for r in np.atleast_1d(cell):
            label = labels.get(getattr(r, "activityName", None))
            if label is None or r.data.accelDataMatrix.ndim != 2:
                continue
            acc = r.data.accelDataMatrix[:, 1:4] @ RECOFIT_TO_CANONICAL.T
            gyro = np.deg2rad(r.data.gyroDataMatrix[:, 1:4]) @ RECOFIT_TO_CANONICAL.T
            starts = np.arange(0, len(acc) - WINDOW + 1, piece)
            if label == NULL_INDEX and len(starts) > max_null_pieces:
                starts = starts[np.linspace(0, len(starts) - 1, max_null_pieces).round().astype(int)]
            for start in starts:
                a, w = acc[start : start + piece], gyro[start : start + piece]
                if len(a) < WINDOW or not (np.isfinite(a).all() and np.isfinite(w).all()):
                    continue
                totals.append(move_along_forearm(a, w, RECOFIT_BAND_TO_WATCH))
                gyros.append(w)
                meta.append((label, f"recofit-{int(r.subjectID)}"))
    return [
        Recording.uniform(channels, label, label != NULL_INDEX, group, "recofit")
        for channels, (label, group) in zip(split_gravity(totals, gyros), meta, strict=True)
    ]


# MARK: MM-Fit
# Strömbäck et al., IMWUT 2020. https://mmfit.github.io
# The sensor data has no stated licence, so shipped weights must not train on it without the authors' word.

MMFIT_EXERCISES = {
    "bicep_curls": "dumbbell-bicep-curl",
    "dumbbell_shoulder_press": "dumbbell-shoulder-press",
    "lateral_shoulder_raises": "dumbbell-lateral-raise",
    "lunges": "dumbbell-lunge",
    "pushups": "push-up",
    "tricep_extensions": "dumbbell-overhead-tricep-extension",
    # Two-dumbbell rows, bodyweight squats, sit-ups and jumping jacks have no class.
    "dumbbell_rows": None,
    "squats": None,
    "situps": None,
    "jumping_jacks": None,
}


def _mmfit_reader(path: Path) -> tuple[list[str], Callable[[str], bytes]]:
    """Reads from the original zip without unpacking it, or from an unpacked folder."""
    archive = path / "mm-fit.zip" if path.is_dir() and (path / "mm-fit.zip").exists() else path
    if archive.is_file():
        z = zipfile.ZipFile(archive)
        return z.namelist(), z.read
    root = path.parent if path.name == "mm-fit" else path
    return [str(p.relative_to(root)) for p in root.rglob("*.*")], lambda name: (root / name).read_bytes()


def load_mmfit(path: Path, max_rest_seconds: float = 60) -> list[Recording]:
    """Reads both wrist watches of every workout. Rest between labelled sets becomes null.

    One second either side of each set is left out, because the annotated edges are approximate.
    """
    names, read = _mmfit_reader(path)
    totals, gyros, meta = [], [], []
    for labels_name in sorted(n for n in names if n.endswith("_labels.csv")):
        workout = Path(labels_name).name.removesuffix("_labels.csv")
        sets = [
            (int(start), int(end), name)
            for start, end, _, name in csv.reader(io.StringIO(read(labels_name).decode()))
        ]
        for side in ("l", "r"):
            stem = labels_name.removesuffix("labels.csv") + f"sw_{side}_"
            if stem + "acc.npy" not in names or stem + "gyr.npy" not in names:
                continue
            # Columns are video frame, milliseconds, x, y, z.
            acc, gyro = (np.load(io.BytesIO(read(stem + kind)), allow_pickle=False) for kind in ("acc.npy", "gyr.npy"))
            # A Wear OS watch on the left wrist already uses the canonical axes. The right arm is its mirror
            # image: X flips for vectors, Y and Z for rotation rate, as in WristOrientationNormalizer.
            mirror = np.array([1, 1, 1] if side == "l" else [-1, 1, 1])
            spin = np.array([1, 1, 1] if side == "l" else [1, -1, -1])
            for start, end, label in _mmfit_spans(sets, int(acc[-1, 0]), max_rest_seconds):
                a = acc[(acc[:, 0] >= start) & (acc[:, 0] <= end)]
                w = gyro[(gyro[:, 0] >= start) & (gyro[:, 0] <= end)]
                if len(a) < 2 * WINDOW or len(w) < 2 * WINDOW:
                    continue
                t0, t1 = max(a[0, 1], w[0, 1]), min(a[-1, 1], w[-1, 1])
                grid = np.arange(t0, t1, 1000 / SAMPLE_RATE)
                if len(grid) < WINDOW:
                    continue
                a = np.stack([np.interp(grid, a[:, 1], a[:, c]) for c in (2, 3, 4)], axis=1)
                w = np.stack([np.interp(grid, w[:, 1], w[:, c]) for c in (2, 3, 4)], axis=1)
                totals.append(-a / STANDARD_GRAVITY * mirror)
                gyros.append(w * spin)
                meta.append((label, f"mmfit-{workout}"))
    return [
        Recording.uniform(channels, label, label != NULL_INDEX, group, "mmfit")
        for channels, (label, group) in zip(split_gravity(totals, gyros), meta, strict=True)
    ]


def _mmfit_spans(
    sets: list[tuple[int, int, str]], last_frame: int, max_rest_seconds: float, fps: int = 30
) -> Iterator[tuple[int, int, int]]:
    previous_end = None
    for start, end, name in sets:
        if previous_end is not None and start - previous_end > 4 * fps:
            rest_end = min(start - fps, previous_end + fps + int(max_rest_seconds * fps))
            yield previous_end + fps, rest_end, NULL_INDEX
        slug = MMFIT_EXERCISES[name]
        yield start, min(end, last_frame), index_of(slug) if slug else UNKNOWN_EXERCISE
        previous_end = end


# MARK: Augmentation


@dataclass(frozen=True)
class AugmentConfig:
    roll_deg: float = 14  # strap rotating around the forearm, standard deviation
    tilt_deg: float = 6  # the other two axes
    tempo: tuple[float, float] = (0.78, 1.28)  # above 1 is faster. Must stay below MAX_TEMPO.
    amplitude: tuple[float, float] = (0.85, 1.15)
    accel_noise: float = 0.02  # g
    gyro_noise: float = 0.03  # rad/s
    gyro_bias: float = 0.02  # rad/s
    gravity_noise: float = 0.004  # g


# RecoFit's band sits further up the arm, where the skin turns less than the wrist does.
RECOFIT_ROLL_DEG = 25


def rotation_matrices(rotvec: torch.Tensor) -> torch.Tensor:
    """Rodrigues' formula. `[B, 3]` rotation vectors in radians to `[B, 3, 3]` matrices."""
    angle = rotvec.norm(dim=1).clamp_min(1e-8)
    x, y, z = (rotvec / angle[:, None]).unbind(1)
    zero = torch.zeros_like(x)
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=1).view(-1, 3, 3)
    s, c = angle.sin()[:, None, None], angle.cos()[:, None, None]
    return torch.eye(3, device=rotvec.device) + s * k + (1 - c) * (k @ k)


def rotate_channels(x: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Turns acceleration, rotation rate and gravity together, as moving the watch on the wrist would."""
    b, _, t = x.shape
    return torch.einsum("bij,bkjt->bkit", rotation, x.view(b, 3, 3, t)).reshape(b, 9, t)


def tempo_warp(x: torch.Tensor, tempo: torch.Tensor) -> torch.Tensor:
    """Plays `[B, 9, CONTEXT]` back `tempo` times faster and returns the middle 128 samples.

    Moving faster multiplies rotation rate by the tempo and acceleration by its square.
    """
    b, c, length = x.shape
    if length != CONTEXT:
        raise ValueError(f"tempo_warp needs {CONTEXT} samples, got {length}")
    centre = (length - 1) / 2
    offsets = torch.arange(WINDOW, device=x.device) - (WINDOW - 1) / 2
    position = (centre + offsets * tempo[:, None]).clamp(0, length - 1)
    low = position.floor().long().clamp_max(length - 2)
    fraction = (position - low)[:, None]
    index = low[:, None].expand(b, c, WINDOW)
    warped = x.gather(2, index) * (1 - fraction) + x.gather(2, index + 1) * fraction
    scale = torch.stack([tempo**2] * 3 + [tempo] * 3 + [torch.ones_like(tempo)] * 3, dim=1)
    return warped * scale[:, :, None]


def augment(
    x: torch.Tensor, config: AugmentConfig = AugmentConfig(), roll_deg: torch.Tensor | None = None
) -> torch.Tensor:
    """`[B, 9, CONTEXT]` to a randomly altered `[B, 9, 128]`. `roll_deg` overrides the roll per window."""
    b, device = len(x), x.device

    def uniform(bounds: tuple[float, float]) -> torch.Tensor:
        return torch.rand(b, device=device) * (bounds[1] - bounds[0]) + bounds[0]

    x = tempo_warp(x, uniform(config.tempo))

    roll = torch.full((b,), config.roll_deg, device=device) if roll_deg is None else roll_deg
    spread = torch.stack([roll, *[torch.full((b,), config.tilt_deg, device=device)] * 2], dim=1)
    x = rotate_channels(x, rotation_matrices(torch.randn(b, 3, device=device) * spread * math.pi / 180))

    ones = torch.ones(b, device=device)
    x = x * torch.stack([uniform(config.amplitude)] * 3 + [uniform(config.amplitude)] * 3 + [ones] * 3, 1)[:, :, None]

    sigma = torch.tensor([config.accel_noise] * 3 + [config.gyro_noise] * 3 + [config.gravity_noise] * 3, device=device)
    level = torch.rand(b, 1, 1, device=device)
    x = x + torch.randn_like(x) * sigma[None, :, None] * level
    bias = torch.zeros(b, 9, 1, device=device)
    bias[:, 3:6] = torch.randn(b, 3, 1, device=device) * config.gyro_bias
    return x + bias


def summarize(windows: WindowSet) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for source in windows.source:
        counts[str(source)] += 1
    return dict(counts)
