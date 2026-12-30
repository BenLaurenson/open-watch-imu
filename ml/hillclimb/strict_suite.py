"""Strict push-ups, pull-ups and dips from standing to standing, and the holds that look like them.

Everything follows from one path of the hand and the forearm through the room, so acceleration, rotation and gravity
always agree. It shares no code with the training simulators. It carries on from Wave 6A's replay suite and adds
grips, pull-ups that tilt the forearm by 5 and 7 degrees, and holds that sway.

The suite is made up. It says that slow, clean, tiny motion gets through the whole detector, not that the detector
works on a person.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from corpus import RATE, Item, activity, labelled

GRAVITY = 9.80665
FINE = 4  # path steps per sample, for clean derivatives

STAND = 0.15  # forearm angle in radians: 0 hangs straight down, pi points straight up
FLOOR, BARS, HANG = 0.12, -0.12, np.pi - 0.15


@dataclass(frozen=True)
class Grip:
    """Where the elbow goes as the arm bends, along the watch's Y (little finger) and Z (out of the face)."""

    name: str
    elbow: tuple[float, float]


PUSH_UPS = (Grip("standard", (0.7, -0.7)), Grip("wide", (0.95, -0.3)), Grip("diamond", (-0.1, -1.0)))
PULL_UPS = (
    Grip("overhand", (0.9, -0.45)),
    Grip("chin-up", (-0.25, 1.0)),
    Grip("wide", (1.0, -0.1)),
    Grip("neutral", (1.0, 0.3)),
)
DIPS = (Grip("parallel", (1.0, 0.25)),)

# exercise, posture, seconds to get there, grips, degrees between the ends of a rep, seconds per rep, reps
SETS = (
    ("push-up", FLOOR, 1.9, PUSH_UPS, (8, 12, 18, 25), (1.8, 2.6, 3.4, 4.5), (5, 8, 12)),
    ("pull-up", HANG, 1.1, PULL_UPS, (5, 7, 11, 16), (2.4, 3.2, 4.2, 5.2), (3, 6, 10)),
    ("tricep-dip", BARS, 1.9, DIPS, (12, 17, 22, 28), (1.8, 2.6, 3.4, 4.2), (4, 8, 12)),
)


class Path:
    """The forearm through time: position of the wrist, angle in the plane of motion, and roll about its length."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng([2026, seed])
        self.parts: list[np.ndarray] = []  # [n, 4] forward, up, angle, roll
        self.now = np.array([0.0, 0.0, STAND, 0.0])

    @property
    def seconds(self) -> float:
        return sum(len(p) for p in self.parts) / RATE / FINE

    def _clock(self, seconds: float) -> np.ndarray:
        return np.arange(1, int(round(seconds * RATE)) * FINE + 1) / RATE / FINE

    def _add(self, track: np.ndarray) -> None:
        self.parts.append(track)
        self.now = track[-1].copy()

    def _swing(self, forward=0.0, up=0.0, angle=0.0, roll=0.0) -> None:
        """Adds offsets that start at zero to where the wrist is now."""
        columns = np.broadcast_arrays(forward, up, angle, roll)
        self._add(self.now + np.stack(columns, axis=1))

    def rest(self, seconds: float) -> None:
        self._swing(angle=np.zeros(len(self._clock(seconds))))

    def move(self, angle: float, roll: float, forward: float, up: float, seconds: float) -> None:
        t = self._clock(seconds) / seconds
        s = t**3 * (10 - 15 * t + 6 * t * t)  # starts and stops without a jolt
        self._swing(forward * s, up * s, (angle - self.now[2]) * s, (roll - self.now[3]) * s)

    def planted(self, lean: np.ndarray, arm: float = 0.08) -> None:
        """The forearm tilts by `lean` radians over a hand that stays put, `arm` metres from the watch."""
        a0 = self.now[2]
        a = a0 + lean
        self._swing(arm * (np.sin(a0) - np.sin(a)), arm * (np.cos(a) - np.cos(a0)), lean)

    def reps(self, tempos: np.ndarray, degrees: float) -> tuple[float, float]:
        """Leans over and back once per rep. Lowering takes 55% of it. Returns start and end."""
        start = self.seconds
        lean = [
            0.5 - 0.5 * np.cos(np.pi * np.where(p < 0.55, p / 0.55, (1 - p) / 0.45))
            for p in (self._clock(tempo) / tempo for tempo in tempos)
        ]
        self.planted(np.concatenate(lean) * np.deg2rad(degrees) * self.direction)
        return start, self.seconds

    @property
    def direction(self) -> float:
        """Which way the elbow leaves the vertical: back toward the body over a bar, forward over the floor."""
        return -1.0 if self.now[2] < 0 or self.now[2] > 2 else 1.0

    def waves(self, seconds: float, *terms: tuple[float, float]) -> np.ndarray:
        """A sum of (amplitude, period) sine waves that fades in and out."""
        t = self._clock(seconds)
        fade = np.clip(np.minimum(t, seconds - t) / 1.0, 0, 1)
        phases = self.rng.uniform(0, 2 * np.pi, len(terms))
        return fade * sum(a * np.sin(2 * np.pi * t / p + q) for (a, p), q in zip(terms, phases, strict=True))

    def walk(self, seconds: float, stride: float = 1.1) -> None:
        t = self._clock(seconds)
        phase, fade = 2 * np.pi * t / stride, np.clip(np.minimum(t, seconds - t), 0, 1)
        swing = 0.28 * np.sin(phase) * fade
        a = self.now[2] + swing
        bounce = (0.025 * (np.cos(2 * phase) - 1) + 0.003 * np.cos(4 * phase + 1)) * fade
        self._swing(0.55 * (np.sin(a) - np.sin(self.now[2])), -0.55 * (np.cos(a) - np.cos(self.now[2])) + bounce, swing)

    def record(self, wobble: float = 0.5) -> np.ndarray:
        """What the watch would report, `[T, 9]`, with unsteady hands and sensor noise."""
        track = np.concatenate(self.parts)
        t = np.arange(len(track)) / RATE / FINE
        for rhythm, share in ((0.83, 0.8), (1.37, 0.6), (2.3, 0.4)):
            phase = self.rng.uniform(0, 2 * np.pi)
            track[:, 2] += np.deg2rad(wobble) * share * np.sin(2 * np.pi * rhythm * t + phase)
        forward, up, a, roll = track.T
        sin, cos, zero = np.sin(a), np.cos(a), np.zeros(len(a))
        # Columns are the watch's axes in the room (forward, side, up) before it rolls about the forearm.
        x = np.stack([sin, zero, -cos], axis=1)
        z = np.stack([cos, zero, sin], axis=1)
        y = np.cross(z, x)
        c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
        axes = np.stack([x, c * y + s * z, c * z - s * y], axis=1)  # [T, 3 axes, 3]

        step = 1 / RATE / FINE
        velocity = np.gradient(np.stack([forward, zero, up], axis=1), step, axis=0)
        true = np.gradient(velocity, step, axis=0) / GRAVITY
        turned = np.gradient(axes, step, axis=0)
        gyro = np.stack([(turned[:, i] * axes[:, j]).sum(axis=1) for i, j in ((1, 2), (2, 0), (0, 1))], axis=1)
        user = -np.einsum("tij,tj->ti", axes, true)  # Core Motion reports acceleration negated
        gravity = -axes[:, :, 2]
        channels = np.concatenate([user, gyro, gravity], axis=1)
        # The sensor averages over the time between two samples.
        n = len(channels) // FINE
        channels = channels[: n * FINE].reshape(n, FINE, 9).mean(axis=1)
        noise = np.repeat([0.008, 0.015, 0.001], 3)
        return (channels + self.rng.normal(size=channels.shape) * noise).astype(np.float32)


def roll_for(posture: float, grip: Grip) -> float:
    """The roll that puts the elbow where the grip has it.

    Over the floor gravity leaves the forearm axis along the elbow's direction, hanging it does so against it.
    """
    y, z = grip.elbow if posture < 2 else (-grip.elbow[0], -grip.elbow[1])
    # Without roll the lean moves gravity along -Z, or +Z where the forearm leans backwards.
    side = 1.0 if posture < 0 else -1.0
    # A roll r moves (0, 1) in the watch's (Y, Z) to (sin r, cos r).
    return float(np.arctan2(side * y, side * z))


def get_into_position(path: Path, posture: float, roll: float) -> None:
    if posture > 2:
        path.move(posture, roll, 0.3, 1.4, 1.1)
    else:
        path.move(1.1, roll / 2, 0.4, -0.5, 1.0)
        path.move(posture, roll, 0.2, -0.3, 0.9)


def get_out(path: Path, posture: float) -> None:
    if posture > 2:
        path.move(0.3, 0, -0.3, -1.4, 0.9)
        path.move(STAND, 0, 0, 0, 0.5)
    else:
        path.move(1.2, 0, -0.2, 0.4, 0.9)
        path.move(STAND, 0, -0.4, 0.4, 0.9)


def strict_sets() -> list[Item]:
    """144 sets: 48 of each exercise."""
    items = []
    for slug, posture, _, grips, degrees, tempos, counts in SETS:
        for d, tilt in enumerate(degrees):
            for t, tempo in enumerate(tempos):
                for n, reps in enumerate(counts):
                    grip = grips[(d + t + n) % len(grips)]
                    path = Path(len(items))
                    path.rest(5)
                    roll = roll_for(posture, grip)
                    get_into_position(path, posture, roll)
                    path.rest(1.2)
                    drift = path.rng.uniform(-0.08, 0.08, reps) + 0.01 * np.arange(reps)
                    start, end = path.reps(tempo * (1 + drift), tilt)
                    path.rest(0.8)
                    get_out(path, posture)
                    path.rest(1)
                    path.walk(8)
                    path.rest(5)
                    name = f"{slug} {grip.name} {tilt}deg {tempo}s x{reps}"
                    items.append(Item(name, path.record(), [labelled(start, end, reps, slug, slug)], "strict"))
    return items


# A body on a bar swings forwards and backwards. That is out of the watch's face when the palm faces either way, and
# toward the little finger when the palms face each other.
SWINGS = (Grip("overhand", (0.0, 1.0)), Grip("chin-up", (0.0, 1.0)), Grip("neutral", (1.0, 0.0)))

HOLDS = (
    # name, posture, direction of the sway, (amplitude in degrees, period in seconds) of the sway
    ("plank", FLOOR, PUSH_UPS, ((0.6, 3.6),)),
    ("shifting plank", FLOOR, PUSH_UPS, ((1.5, 5.5), (0.8, 2.9))),
    ("dead hang", HANG, SWINGS, ((0.6, 3.6),)),
    ("swaying dead hang", HANG, SWINGS, ((2.4, 2.5), (0.6, 3.7))),
    ("dip support", BARS, DIPS, ((0.6, 3.6), (0.4, 1.7))),
)


def holds() -> list[Item]:
    """25 holds of 30 to 60 s, entered and left like a set."""
    items = []
    for h, (name, posture, grips, sway) in enumerate(HOLDS):
        for i in range(5):
            path = Path(1000 + 10 * h + i)
            path.rest(5)
            get_into_position(path, posture, roll_for(posture, grips[i % len(grips)]))
            start, seconds = path.seconds, 30 + 7.5 * i
            path.rest(0.5)
            scale = path.rng.uniform(0.8, 1.2)
            path.planted(np.deg2rad(scale) * path.waves(seconds, *sway) * path.direction)
            end = path.seconds
            get_out(path, posture)
            path.walk(6)
            path.rest(8)
            hold = activity(start, end, name)
            items.append(Item(f"{name} {i}", path.record(), [], "strict", holds=[hold], doing=[hold]))
    return items


def everyday() -> list[Item]:
    items = []

    def add(kind: str, seed: int, act) -> None:
        path = Path(2000 + len(items))
        path.rest(4)
        act(path, seed)
        path.rest(8)
        items.append(Item(f"{kind} {seed}", path.record(), [], "strict", doing=[activity(0, path.seconds, kind)]))

    def walking(path: Path, i: int) -> None:
        path.walk(60 + 30 * i, stride=(1.0, 1.1, 1.25)[i])

    def phone(path: Path, i: int) -> None:
        path.move((1.2, 1.35, 1.5)[i], (0.3, 0.6, 0.9)[i], 0.2, 0.25, 0.8)
        for _ in range(4):
            seconds = 14.0
            path._swing(
                forward=path.waves(seconds, (0.002, 0.9), (0.001, 0.37)),
                angle=np.deg2rad(path.waves(seconds, (2.0, 6.5), (0.6, 0.9), (0.4, 0.41))),
                roll=np.deg2rad(path.waves(seconds, (3.0, 7.7), (0.8, 1.1))),
            )
            path.rest(path.rng.uniform(1, 4))
        path.move(STAND, 0, -0.2, -0.25, 0.8)

    def glances(path: Path, i: int) -> None:
        angle, holding, breaks = (
            (1.7, (2, 3.5, 1.6, 2.8), (6, 4, 9, 5)),  # checking the time
            (2.4, (3.2, 2.1, 4.4), (5, 9, 6)),  # drinking
        )[i]
        for hold, pause in zip(holding, breaks, strict=True):
            path.move(angle, 0.3, 0.2, 0.3, 0.7)
            path.rest(hold)
            path.move(STAND, 0, -0.2, -0.3, 0.8)
            path.rest(pause)

    def typing(path: Path, _: int) -> None:
        path.move(1.55, 0.4, 0.3, 0.3, 0.8)
        path._swing(
            up=path.waves(60, (0.0006, 0.19), (0.0004, 0.26)), angle=np.deg2rad(path.waves(60, (1.2, 9), (0.6, 0.19)))
        )
        path.move(STAND, 0, -0.3, -0.3, 0.8)

    for i in range(3):
        add("walking", i, walking)
        add("phone", i, phone)
    add("checking the time", 0, glances)
    add("drinking", 1, glances)
    add("typing", 0, typing)
    add("resting", 0, lambda path, _: path.rest(60))
    return items


def strict_items() -> list[Item]:
    return strict_sets() + holds() + everyday()
