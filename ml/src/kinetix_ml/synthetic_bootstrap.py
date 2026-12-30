"""Simulates the wrist IMU for every class, so a model can be trained before anyone has recorded a set.

Each lift is described by where the left arm points at the two ends of a rep. The simulator moves between
those poses with a human tempo, places the wrist with a two-segment arm, and differentiates the motion to
get what Core Motion would report. Lifters differ in limb length, grip, posture, range and speed.

Push-ups, pull-ups and dips work the other way round: the hand stays put and the body moves. For these the
shoulder travels and the elbow is solved from it, so how far the forearm tilts follows from hand width and
depth. The watch sits a few centimetres from the still point, so nearly all it sees is that tilt. Planks and
dead hangs come from the same model with the elbow held still, which leaves the reps as the only difference.

World axes: x forward, y to the lifter's left, z up. Someone lying on a bench has their feet toward +x.
Simulated accuracy says the classes can be told apart in principle. It does not predict accuracy on people.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from .datasets import SAMPLE_RATE, STANDARD_GRAVITY, WINDOW, Recording
from .labels import CLASS_LABELS, NULL_INDEX, index_of

Vector = tuple[float, float, float]
Range = tuple[float, float]

DT = 1 / SAMPLE_RATE
DOWN = np.array([0.0, 0.0, -1.0])

FORWARD: Vector = (1, 0, 0)
BACK: Vector = (-1, 0, 0)
OUT: Vector = (0, 1, 0)  # away from the body, for the left arm
UP: Vector = (0, 0, 1)
FLOOR: Vector = (0, 0, -1)


@dataclass(frozen=True)
class Pose:
    upper: Vector  # shoulder to elbow
    fore: Vector  # elbow to hand, the watch's +X
    dorsal: Vector  # out of the back of the hand, the watch's +Z. Only the part square to `fore` counts.
    body: Vector = (0, 0, 0)  # how far the shoulder has moved, in metres


@dataclass(frozen=True)
class Lift:
    start: Pose  # before the concentric phase
    end: Pose  # after it
    concentric: Range = (0.7, 1.6)  # seconds
    eccentric: Range = (0.9, 2.4)
    hold_start: Range = (0.0, 0.5)
    hold_end: Range = (0.0, 0.5)
    begins_at_end: bool = False  # the first rep starts by lowering, as in a bench press or squat
    roll_deg: float = 9  # how much grip rotation varies between lifters
    tilt_deg: float = 7  # how much forearm direction varies between lifters
    impact: float = 0  # peak g of the knock when the weight lands at the start of each rep
    step: float = 0  # peak g of the foot strike at the far end of each rep


LIFTS: dict[str, Lift] = {
    # On a bench the forearm stays upright, so presses differ mostly in the arc of the hand.
    "barbell-bench-press": Lift(
        Pose((0.45, 0.75, -0.45), (0.03, 0.02, 1), BACK),
        Pose((0.1, 0.3, 1), (-0.05, -0.08, 1), BACK),
        begins_at_end=True,
        roll_deg=6,
    ),
    "barbell-incline-bench-press": Lift(
        Pose((0.6, 0.7, -0.4), (0.28, 0.02, 1), (-1, 0, 0.3)),
        Pose((0.45, 0.3, 1), (0.1, -0.08, 1), BACK),
        begins_at_end=True,
        roll_deg=6,
    ),
    "dumbbell-bench-press": Lift(
        Pose((0.35, 0.85, -0.45), (0.05, 0.22, 1), (-1, 0.5, 0)),
        Pose((0.05, 0.25, 1), (-0.03, -0.22, 1), (-1, 0.25, 0)),
        begins_at_end=True,
        roll_deg=14,
    ),
    "dumbbell-fly": Lift(
        Pose((0.1, 1, -0.2), (0.05, 0.9, 0.45), (0.1, 0.45, -0.9)),
        Pose((0.05, 0.3, 1), (0, -0.05, 1), (-0.1, 1, 0.05)),
        concentric=(0.9, 1.9),
        eccentric=(1.2, 2.8),
        begins_at_end=True,
    ),
    "barbell-overhead-press": Lift(
        Pose((0.5, 0.35, -0.8), (0.12, 0.05, 1), BACK),
        Pose((0.05, 0.3, 1), (-0.12, -0.02, 1), BACK, body=(0, 0, 0.03)),
        concentric=(0.8, 1.8),
        roll_deg=6,
    ),
    "dumbbell-shoulder-press": Lift(
        Pose((0.2, 0.95, -0.4), (0.05, 0.12, 1), (-1, 0.25, 0)),
        Pose((0.05, 0.35, 1), (-0.05, -0.25, 1), (-1, 0.15, 0), body=(0, 0, 0.02)),
        roll_deg=16,
    ),
    "dumbbell-lateral-raise": Lift(
        Pose((0.05, 0.2, -1), (0.2, 0.12, -1), OUT),
        Pose((0.25, 1, -0.05), (0.4, 1, -0.1), (0, 0.1, 1)),
        concentric=(0.6, 1.3),
        eccentric=(0.8, 1.8),
        roll_deg=13,
        tilt_deg=9,
    ),
    "dumbbell-front-raise": Lift(
        Pose((0.1, 0.05, -1), (0.12, 0.02, -1), (1, 0.35, 0)),
        Pose((1, 0.1, 0), (1, 0.02, 0.05), (0, 0.3, 1)),
        concentric=(0.6, 1.4),
        eccentric=(0.8, 1.9),
        roll_deg=14,
        tilt_deg=8,
    ),
    # Bent over, so the arms hang straight down and open out to the sides.
    "dumbbell-rear-delt-fly": Lift(
        Pose((0.1, 0.1, -1), (0.02, -0.12, -1), OUT),
        Pose((0.1, 1, 0.05), (0.15, 0.85, -0.6), (0.05, 0.6, 0.85)),
        concentric=(0.5, 1.1),
        eccentric=(0.7, 1.6),
        roll_deg=13,
        tilt_deg=9,
    ),
    "lat-pulldown": Lift(
        Pose((0.2, 0.45, 1), (0.12, 0.2, 1), BACK),
        Pose((-0.15, 0.65, -0.75), (0.28, -0.05, 1), BACK, body=(-0.06, 0, 0)),
        roll_deg=10,
    ),
    "barbell-bent-over-row": Lift(
        Pose((0.15, 0.1, -1), (0.08, 0.02, -1), FORWARD),
        Pose((-0.75, 0.45, 0.15), (0.05, -0.12, -1), FORWARD, body=(0, 0, 0.04)),
        concentric=(0.5, 1.2),
        eccentric=(0.7, 1.6),
        roll_deg=10,
    ),
    "dumbbell-single-arm-row": Lift(
        Pose((0.25, 0.05, -1), (0.12, 0, -1), OUT),
        Pose((-0.95, 0.2, 0.25), (0.25, -0.03, -1), OUT, body=(0, 0, 0.05)),
        concentric=(0.5, 1.2),
        eccentric=(0.7, 1.7),
        roll_deg=13,
    ),
    "seated-cable-row": Lift(
        Pose((0.95, 0.05, -0.3), (1, -0.05, -0.12), OUT, body=(0.08, 0, 0)),
        Pose((-0.55, 0.25, -0.8), (1, -0.2, 0.12), OUT, body=(-0.05, 0, 0)),
        concentric=(0.6, 1.3),
        eccentric=(0.8, 1.9),
        roll_deg=13,
    ),
    "cable-face-pull": Lift(
        Pose((1, 0.1, 0.1), (1, -0.05, 0.15), (0, 0.45, 1)),
        Pose((-0.05, 1, 0.1), (0.55, -0.15, 0.75), (-0.75, 0.3, 0.6)),
        concentric=(0.6, 1.2),
        eccentric=(0.8, 1.7),
        roll_deg=15,
        tilt_deg=9,
    ),
    "barbell-shrug": Lift(
        Pose((0.05, 0.12, -1), (0.05, 0.02, -1), FORWARD),
        Pose((0.03, 0.16, -1), (0.03, 0.03, -1), FORWARD, body=(0, 0, 0.09)),
        concentric=(0.35, 0.8),
        eccentric=(0.4, 1.1),
        hold_end=(0.1, 0.8),
        roll_deg=10,
    ),
    # Curls and extensions turn the forearm about the elbow. Grip decides which side of the wrist faces down.
    "barbell-bicep-curl": Lift(
        Pose((0, 0.1, -1), (0.12, 0.1, -1), BACK),
        Pose((0.25, 0.1, -1), (0.3, 0.03, 1), FORWARD),
        roll_deg=10,
    ),
    "dumbbell-bicep-curl": Lift(
        Pose((0, 0.1, -1), (0.12, 0.08, -1), (-0.55, 0.85, 0)),
        Pose((0.25, 0.1, -1), (0.3, 0.05, 1), (0.8, 0.6, 0)),
        roll_deg=17,
    ),
    "dumbbell-hammer-curl": Lift(
        Pose((0, 0.1, -1), (0.12, 0.05, -1), OUT),
        Pose((0.2, 0.1, -1), (0.35, -0.05, 1), OUT),
        roll_deg=9,
    ),
    "cable-rope-tricep-pushdown": Lift(
        Pose((0.1, 0.1, -1), (0.9, -0.1, 0.35), OUT),
        Pose((0, 0.1, -1), (0.18, 0.15, -1), (0.35, 1, 0)),
        concentric=(0.5, 1.2),
        eccentric=(0.7, 1.6),
        roll_deg=12,
    ),
    "dumbbell-overhead-tricep-extension": Lift(
        Pose((0.1, 0.15, 1), (-0.8, -0.2, -0.45), OUT),
        Pose((0.05, 0.1, 1), (-0.02, -0.15, 1), OUT),
        begins_at_end=True,
        roll_deg=14,
    ),
    "ez-bar-skull-crusher": Lift(
        Pose((-0.25, 0.1, 1), (-0.9, 0, -0.1), (0, 0.45, -1)),
        Pose((-0.1, 0.1, 1), (-0.08, 0, 1), (-1, 0.45, 0)),
        begins_at_end=True,
        roll_deg=14,
    ),
    "dumbbell-tricep-kickback": Lift(
        Pose((-1, 0.1, 0.05), (0.15, 0, -1), OUT),
        Pose((-1, 0.1, 0.1), (-1, 0.05, -0.05), OUT),
        concentric=(0.5, 1.1),
        eccentric=(0.6, 1.5),
        roll_deg=13,
    ),
    # On squats and hinges the arm rides along with the torso.
    "barbell-back-squat": Lift(
        Pose((-0.7, 0.45, -0.5), (0.5, 0.15, 0.85), (-0.85, 0.2, 0.5), body=(0, 0, -0.52)),
        Pose((-0.6, 0.5, -0.75), (0.12, 0.15, 1), (-1, 0.2, 0.1)),
        concentric=(0.8, 1.9),
        eccentric=(1, 2.3),
        hold_end=(0.1, 1.2),
        begins_at_end=True,
        tilt_deg=10,
    ),
    "dumbbell-goblet-squat": Lift(
        Pose((0.35, 0.25, -0.9), (0.65, -0.55, 0.4), (0.4, 0.65, 0.55), body=(0, 0, -0.48)),
        Pose((0.2, 0.25, -1), (0.45, -0.55, 0.6), (0.35, 0.7, 0.45)),
        concentric=(0.8, 1.7),
        eccentric=(1, 2.2),
        hold_end=(0.1, 0.8),
        begins_at_end=True,
        roll_deg=24,
        tilt_deg=11,
    ),
    "barbell-deadlift": Lift(
        Pose((0.05, 0.1, -1), (0, 0.03, -1), FORWARD, body=(0.12, 0, -0.55)),
        Pose((0, 0.1, -1), (0.1, 0.05, -1), FORWARD),
        concentric=(0.9, 2.2),
        eccentric=(0.7, 1.8),
        hold_start=(0.3, 1.6),
        hold_end=(0.1, 0.7),
        impact=0.9,
        roll_deg=10,
    ),
    "barbell-romanian-deadlift": Lift(
        Pose((0.05, 0.1, -1), (-0.06, 0.03, -1), FORWARD, body=(0.18, 0, -0.42)),
        Pose((0, 0.1, -1), (0.1, 0.05, -1), FORWARD),
        concentric=(0.8, 1.7),
        eccentric=(1.2, 2.8),
        hold_start=(0, 0.3),
        begins_at_end=True,
        roll_deg=10,
    ),
    "dumbbell-lunge": Lift(
        Pose((0, 0.12, -1), (0.12, 0.05, -1), OUT, body=(0.4, 0, -0.35)),
        Pose((0, 0.12, -1), (0.1, 0.05, -1), OUT),
        concentric=(0.6, 1.2),
        eccentric=(0.7, 1.4),
        hold_end=(0.1, 0.9),
        begins_at_end=True,
        step=0.35,
        roll_deg=16,
    ),
    "kettlebell-swing": Lift(
        Pose((-0.25, -0.1, -1), (-0.6, -0.25, -0.8), (0.8, 0.3, -0.5), body=(0.2, 0, -0.25)),
        Pose((1, -0.1, -0.15), (1, -0.2, 0), (0, 0.2, 1)),
        concentric=(0.5, 0.8),
        eccentric=(0.55, 0.9),
        hold_start=(0, 0.05),
        hold_end=(0, 0.1),
        roll_deg=12,
        tilt_deg=9,
    ),
}


# MARK: Lifts where the hand stays put


@dataclass(frozen=True)
class Grip:
    """One way of holding the floor or a bar. Vectors run from the hand to the shoulder, in metres."""

    share: float  # how many lifters use it
    dorsal: Vector  # out of the back of the wrist
    straight: Vector  # with the arm straight. Only the direction counts, the arm's length sets the distance.
    bent: Vector  # at the deepest point
    elbow: Vector  # the way the elbow points as it bends
    pivot: Range  # metres from the watch to the still point: the wrist joint on a floor, the palm on a bar
    turn_deg: Range = (0, 10)  # mean and spread of the hand turning outward about the vertical
    loose: float = 1  # how much more the hand wanders than on a fixed surface, as on rings


@dataclass(frozen=True)
class SupportedLift:
    grips: dict[str, Grip]
    bending: Range  # seconds
    straightening: Range
    hold_bent: Range
    hold_straight: Range
    recoil: Range  # peak g of the give in the bar or the wrist when the body changes direction
    pulls: bool = False  # bending is the hard part, and the body hangs and can swing
    kipping: float = 0  # share of sets done with a body swing


FLOOR_PIVOT: Range = (0.03, 0.07)
BAR_PIVOT: Range = (0.08, 0.13)

SUPPORTED_LIFTS: dict[str, SupportedLift] = {
    # Lying face down with the head toward +x. The wrist is bent back, so the watch faces where the fingers point.
    "push-up": SupportedLift(
        {
            "standard": Grip(
                0.42, FORWARD, (0.03, -0.14, 0.55), (0.12, -0.18, 0.23), (-0.7, 0.7, 0.3), FLOOR_PIVOT, (12, 18)
            ),
            "wide": Grip(
                0.22, FORWARD, (0.02, -0.26, 0.50), (0.09, -0.33, 0.18), (-0.4, 1, 0.3), FLOOR_PIVOT, (22, 18)
            ),
            "diamond": Grip(
                0.13, FORWARD, (-0.02, 0.15, 0.54), (0.07, 0.16, 0.24), (-1, 0.4, 0.3), FLOOR_PIVOT, (-28, 14)
            ),
            "incline": Grip(
                0.08, FORWARD, (-0.13, -0.08, 0.53), (0.02, -0.10, 0.26), (-0.8, 0.6, 0.2), FLOOR_PIVOT, (10, 18)
            ),
            "decline": Grip(
                0.07, FORWARD, (0.12, -0.08, 0.53), (0.20, -0.10, 0.22), (-0.7, 0.7, 0.3), FLOOR_PIVOT, (10, 18)
            ),
            # On handles or fists the wrist stays straight and the palms turn in. The arm then does what it does
            # in a dip, and the watch cannot tell them apart, so these are kept rare enough for dips to win.
            "handles": Grip(
                0.05, OUT, (0.03, -0.12, 0.57), (0.12, -0.15, 0.24), (-0.8, 0.5, 0.3), BAR_PIVOT, (-28, 22)
            ),
            "fists": Grip(
                0.03, OUT, (0.03, -0.12, 0.57), (0.12, -0.15, 0.27), (-0.7, 0.6, 0.3), (0.07, 0.10), (-32, 26)
            ),
        },
        # RecoFit's push-ups take 0.85 to 2.6 s each. Slow, strict ones take up to 5.
        bending=(0.35, 2.8),
        straightening=(0.3, 1.9),
        hold_bent=(0, 0.35),
        hold_straight=(0, 0.6),
        recoil=(0.01, 0.05),
    ),
    # On parallel bars. Bench dips have a catalog entry of their own and turn the wrist exactly as close-hand
    # push-ups do, so adding them here only makes push-ups look like dips.
    "tricep-dip": SupportedLift(
        {
            "parallel": Grip(0.88, OUT, (0.02, -0.04, 0.58), (0.15, -0.05, 0.32), (-1, 0.25, 0.1), BAR_PIVOT, (0, 10)),
            "rings": Grip(
                0.12, OUT, (0.02, -0.03, 0.58), (0.15, -0.05, 0.33), (-1, 0.25, 0.1), BAR_PIVOT, (-8, 22), loose=2
            ),
        },
        bending=(0.5, 3.0),
        straightening=(0.4, 2.0),
        hold_bent=(0, 0.4),
        hold_straight=(0, 0.8),
        recoil=(0.015, 0.07),
    ),
    # Hanging below the bar, facing it. Overhand the watch faces the lifter, underhand it faces away.
    "pull-up": SupportedLift(
        {
            "overhand": Grip(
                0.27, BACK, (-0.03, -0.10, -0.60), (-0.15, -0.16, -0.27), (0.45, 0.9, 0), BAR_PIVOT, (0, 9)
            ),
            "overhand-wide": Grip(
                0.17, BACK, (-0.03, -0.24, -0.55), (-0.12, -0.31, -0.26), (0.1, 1, 0), BAR_PIVOT, (0, 12)
            ),
            "overhand-narrow": Grip(
                0.08, BACK, (-0.03, 0.02, -0.62), (-0.19, -0.02, -0.26), (0.9, 0.5, 0), BAR_PIVOT, (0, 9)
            ),
            "chin-up": Grip(
                0.25, FORWARD, (-0.03, -0.03, -0.62), (-0.19, -0.05, -0.25), (1, 0.25, 0), BAR_PIVOT, (0, 13)
            ),
            "neutral": Grip(0.23, OUT, (-0.03, -0.05, -0.62), (-0.19, -0.06, -0.25), (1, 0.3, 0), BAR_PIVOT, (0, 13)),
        },
        bending=(0.6, 2.5),
        straightening=(0.7, 3.5),
        hold_bent=(0, 0.6),
        hold_straight=(0, 1.2),
        recoil=(0.03, 0.12),
        pulls=True,
        kipping=0.12,
    ),
}

assert {*LIFTS, *SUPPORTED_LIFTS} == set(CLASS_LABELS[1:]), "every class needs a simulated lift"


# MARK: Physics


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame(fore: np.ndarray, dorsal: np.ndarray) -> Rotation:
    """Watch-to-world rotation from the forearm direction and the way the watch faces. Both `[3]` or `[T, 3]`."""
    x = unit(fore)
    z = unit(dorsal - (dorsal * x).sum(axis=-1, keepdims=True) * x)
    return Rotation.from_matrix(np.stack([x, np.cross(z, x), z], axis=-1))


def imu_from_motion(
    rotation: Rotation,
    position: np.ndarray,
    rng: np.random.Generator,
    extra_accel: np.ndarray | None = None,
    quiet: bool = False,
) -> np.ndarray:
    """What Core Motion reports for a watch that moves like this.

    Args:
        rotation: T watch-to-world rotations at 50 Hz.
        position: `[T, 3]` metres in the world.
        extra_accel: `[T, 3]` g in the world, for knocks too short for the position track.
        quiet: leaves out sensor noise and fusion error.
    """
    acceleration = np.gradient(np.gradient(position, DT, axis=0), DT, axis=0) / STANDARD_GRAVITY
    if extra_accel is not None:
        acceleration = acceleration + extra_accel
    to_watch = rotation.inv()
    gravity = to_watch.apply(DOWN)
    # Core Motion's sign: the accelerometer reads gravity minus true acceleration.
    user = -to_watch.apply(acceleration)
    step = (rotation[:-1].inv() * rotation[1:]).as_rotvec() / DT
    gyro = np.concatenate([step, step[-1:]])
    if not quiet:
        # Sensor fusion misplaces gravity by a slowly changing angle, a fraction of a degree when the arm moves
        # gently and one or two when it does not. The error leaks into the user acceleration because the two
        # always add up to what the accelerometer read. One degree is already as much as a slow push-up shows.
        total = user + gravity
        error = smooth_noise(rng, len(position), log_uniform(rng, (0.12, 1.6)), 1.5)
        gravity = Rotation.from_rotvec(np.deg2rad(error)).apply(gravity)
        user = total - gravity + rng.normal(0, rng.uniform(0.002, 0.02), position.shape)
        gyro = gyro + rng.normal(0, rng.uniform(0.003, 0.03), position.shape) + rng.normal(0, 0.01, 3)
    return np.concatenate([user, gyro, gravity], axis=1).astype(np.float32)


def smooth_noise(rng: np.random.Generator, n: int, scale: float, seconds: float, axes: int = 3) -> np.ndarray:
    """`[n, axes]` random drift with standard deviation `scale` that changes over about `seconds`."""
    sigma = seconds * SAMPLE_RATE / 2
    pad = int(4 * sigma)
    noise = gaussian_filter1d(rng.normal(size=(n + 2 * pad, axes)), sigma, axis=0)[pad : pad + n]
    return noise * scale * np.sqrt(2 * sigma * np.sqrt(np.pi))


def minimum_jerk(n: int) -> np.ndarray:
    """0 to 1 over n samples, the way people move a hand from one point to another."""
    t = np.linspace(0, 1, max(n, 2))
    return np.clip(t**3 * (10 - 15 * t + 6 * t * t), 0, 1)


def knock(rng: np.random.Generator, peak: float) -> np.ndarray:
    """`[T, 3]` ringing after a weight lands or a foot strikes, in g, mostly vertical."""
    t = np.arange(int(0.22 * SAMPLE_RATE)) * DT
    ring = np.exp(-t / rng.uniform(0.02, 0.05)) * np.cos(2 * np.pi * rng.uniform(8, 16) * t)
    direction = np.array([rng.normal(0, 0.3), rng.normal(0, 0.3), 1.0])
    return peak * rng.uniform(0.4, 1.5) * ring[:, None] * direction


def recoil(rng: np.random.Generator, peak: float) -> np.ndarray:
    """`[T, 3]` give of a loaded bar or wrist when the body changes direction, in g. Slower than a knock."""
    t = np.arange(int(0.5 * SAMPLE_RATE)) * DT
    ring = (1 - np.exp(-t / 0.02)) * np.exp(-t / rng.uniform(0.05, 0.16)) * np.cos(2 * np.pi * rng.uniform(3, 9) * t)
    direction = np.array([rng.normal(0, 0.35), rng.normal(0, 0.35), rng.choice([-1.0, 1.0])])
    return peak * (ring / np.abs(ring).max())[:, None] * direction


TREMOR_BAND = butter(2, (4, 12), "bandpass", fs=SAMPLE_RATE, output="sos")


def tremor(rng: np.random.Generator, n: int) -> np.ndarray:
    """`[n, 3]` shake of a loaded muscle, 4 to 12 Hz with unit standard deviation."""
    pad = int(SAMPLE_RATE)
    noise = sosfiltfilt(TREMOR_BAND, rng.normal(size=(n + 2 * pad, 3)), axis=0)[pad : pad + n]
    return noise / noise.std()


def log_uniform(rng: np.random.Generator, bounds: Range) -> float:
    """Gives slow and fast the same chance per doubling, so a wide range is not mostly slow."""
    return float(np.exp(rng.uniform(*np.log(bounds))))


def add_at(track: np.ndarray, index: int, values: np.ndarray) -> None:
    end = min(len(track), index + len(values))
    if index < end:
        track[index:end] += values[: end - index]


# MARK: Lifters and sets


@dataclass(frozen=True)
class Lifter:
    upper_arm: float
    forearm: float  # elbow to watch
    pace: float  # multiplies every phase of a rep
    range: float  # share of the full range of motion
    steadiness: float  # 1 is average, larger wobbles more
    strap: Rotation

    @classmethod
    def random(cls, rng: np.random.Generator) -> Lifter:
        return cls(
            upper_arm=rng.uniform(0.26, 0.34),
            forearm=rng.uniform(0.20, 0.26),
            pace=float(np.exp(rng.normal(0, 0.22))),
            range=rng.uniform(0.82, 1.04),
            steadiness=rng.uniform(0.5, 1.8),
            strap=Rotation.from_rotvec(np.deg2rad(rng.normal(0, [8, 3, 3]))),
        )


def _varied(pose: Pose, roll: float, tilt: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, Rotation]:
    """A lifter's own version of a pose. `roll` and `tilt` are shared by both ends of the rep."""
    upper = np.array(pose.upper) + rng.normal(0, 0.07, 3)
    fore = np.array(pose.fore, float)
    fore = fore / np.linalg.norm(fore) + tilt + rng.normal(0, 0.04, 3)
    wrist = frame(fore, np.array(pose.dorsal, float))
    own_roll = roll + np.deg2rad(rng.normal(0, 6))
    return upper / np.linalg.norm(upper), wrist * Rotation.from_rotvec([own_roll, 0, 0])


def simulate_set(
    slug: str,
    lifter: Lifter,
    rng: np.random.Generator,
    reps: int | None = None,
    quiet: bool = False,
    lift: Lift | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One set with a short hold on either side.

    Args:
        lift: Instead of the one called `slug`, for another way of doing it or for exercise without a class.

    Returns:
        `[T, 9]` channels, and `[T]` booleans that are true during reps.
    """
    if lift is None and slug in SUPPORTED_LIFTS:
        return simulate_supported_set(slug, lifter, rng, reps, quiet)
    lift = lift or LIFTS[slug]
    reps = reps or int(rng.integers(5, 13))

    phases = ("concentric", "eccentric", "hold_start", "hold_end")
    set_pace = {name: rng.uniform(*getattr(lift, name)) for name in phases}

    def length(name: str, slowdown: float = 1) -> int:
        seconds = set_pace[name] * lifter.pace * slowdown * np.exp(rng.normal(0, 0.09))
        return max(2 if name in ("concentric", "eccentric") else 0, round(seconds * SAMPLE_RATE))

    # Progress along the rep is 0 at `start` and 1 at `end`.
    level = 1.0 if lift.begins_at_end else 0.0
    lead = int(rng.uniform(0.6, 2.5) * SAMPLE_RATE)
    parts, knocks, clock = [np.full(lead, level)], [], lead
    fatigue = rng.uniform(0, 0.5)
    for rep in range(reps):
        slowdown = 1 + fatigue * (rep / max(reps - 1, 1)) ** 2
        top = rng.uniform(0.93, 1.0)
        up = minimum_jerk(length("concentric", slowdown)) ** rng.uniform(0.85, 1.2) * top
        down = (1 - minimum_jerk(length("eccentric"))) ** rng.uniform(0.85, 1.2)
        hold_top, hold_bottom = np.full(length("hold_end"), top), np.zeros(length("hold_start"))
        if lift.begins_at_end:
            cycle = [level * down, hold_bottom, up, hold_top]
            landing = clock + len(down)
            level = top
        else:
            cycle = [up, hold_top, top * down, hold_bottom]
            landing = clock + len(up) + len(hold_top) + len(down)
        if lift.impact:
            knocks.append((landing, knock(rng, lift.impact)))
        if lift.step:
            knocks.append((landing - int(0.15 * SAMPLE_RATE), knock(rng, lift.step)))
        parts += cycle
        clock += sum(map(len, cycle))
    parts.append(np.full(int(rng.uniform(0.6, 2.5) * SAMPLE_RATE), level))
    s = gaussian_filter1d(np.concatenate(parts), 1.5, mode="nearest")
    # Shortened range comes off the far end of the movement.
    s = (1 - (1 - s) * lifter.range) if lift.begins_at_end else s * lifter.range
    active = np.zeros(len(s), bool)
    active[lead:clock] = True

    roll = np.deg2rad(rng.normal(0, lift.roll_deg))
    tilt = np.tan(np.deg2rad(lift.tilt_deg)) * rng.normal(0, 0.8, 3)
    upper0, wrist0 = _varied(lift.start, roll, tilt, rng)
    upper1, wrist1 = _varied(lift.end, roll, tilt, rng)
    wrist = wrist0 * Rotation.from_rotvec(s[:, None] * (wrist0.inv() * wrist1).as_rotvec())
    axis = np.cross(upper0, upper1)
    angle = np.arctan2(np.linalg.norm(axis), upper0 @ upper1)
    axis /= max(np.linalg.norm(axis), 1e-9)
    upper = Rotation.from_rotvec(s[:, None] * angle * axis).apply(upper0)

    n = len(s)
    # Sized so wrists that barely turn, as in presses and lunges, are as unsteady as RecoFit's and MM-Fit's.
    wobble = smooth_noise(rng, n, 2.5 * lifter.steadiness, 0.8) + smooth_noise(rng, n, 1.3 * lifter.steadiness, 0.2)
    wrist = wrist * Rotation.from_rotvec(np.deg2rad(wobble))
    travel = np.array(lift.start.body)[None] * (1 - s)[:, None] + np.array(lift.end.body)[None] * s[:, None]
    position = lifter.upper_arm * upper + lifter.forearm * wrist.apply([1, 0, 0]) + travel
    position = position + smooth_noise(rng, n, 0.006 * lifter.steadiness, 0.7)
    position = position + smooth_noise(rng, n, 0.002 * lifter.steadiness, 0.18)
    extra = np.zeros((n, 3))
    for index, values in knocks:
        add_at(extra, index, values)
    return imu_from_motion(wrist * lifter.strap, position, rng, extra, quiet), active


# MARK: Sets and holds with the hand in place


def _pick_grip(lift: SupportedLift, rng: np.random.Generator) -> Grip:
    shares = np.array([g.share for g in lift.grips.values()])
    return list(lift.grips.values())[rng.choice(len(shares), p=shares / shares.sum())]


def supported_arm(
    grip: Grip, lifter: Lifter, bend: np.ndarray, effort: np.ndarray, swing: np.ndarray, rng: np.random.Generator
) -> tuple[Rotation, np.ndarray, np.ndarray]:
    """The left arm between a still hand and a moving shoulder.

    Args:
        bend: `[T]` 0 with the arm straight, 1 at the deepest point.
        effort: `[T]` how hard the muscles work, 1 on average. Scales the tremor.
        swing: `[T, 3]` rotation of the hanging body about the hand, in radians. Zero on the floor.

    Returns:
        Watch-to-world rotation, position in metres, and the tremor in g.
    """
    n = len(bend)
    pivot = rng.uniform(*grip.pivot)
    upper, fore_length = lifter.upper_arm, lifter.forearm + pivot
    straight = unit(np.array(grip.straight) + rng.normal(0, 0.04, 3))
    bent = np.array(grip.bent) + rng.normal(0, 0.035, 3)

    # The elbow angle changes smoothly, and gives the distance from hand to shoulder.
    law = (bent @ bent - upper**2 - fore_length**2) / (2 * upper * fore_length)
    deepest = np.clip(np.arccos(np.clip(law, -1, 1)), np.deg2rad(75), np.deg2rad(142))
    locked = np.deg2rad(rng.uniform(4, 22))
    flexion = locked + (deepest - locked) * bend
    reach = np.sqrt(upper**2 + fore_length**2 + 2 * upper * fore_length * np.cos(flexion))
    toward = unit(straight + (unit(bent) - straight) * bend[:, None])

    # Law of cosines at the hand, then the elbow lies off the hand-shoulder line on the side it points to.
    cosine = (fore_length**2 + reach**2 - upper**2) / (2 * fore_length * reach)
    angle = np.arccos(np.clip(cosine, -1, 1))[:, None]
    points = np.array(grip.elbow) + rng.normal(0, 0.18, 3)
    aside = unit(points - (toward @ points)[:, None] * toward)
    fore = -(np.cos(angle) * toward + np.sin(angle) * aside)

    mean, spread = grip.turn_deg
    turn = Rotation.from_rotvec([0, 0, np.deg2rad(rng.normal(mean, spread))])
    wrist = Rotation.from_rotvec(swing) * frame(fore, turn.apply(np.array(grip.dorsal, float)))

    # A hand that carries the body cannot wander far. What is left is slow drift of a degree or so, small
    # corrections, and tremor of up to 0.04 g in all.
    loose = grip.loose * lifter.steadiness
    wander = smooth_noise(rng, n, rng.uniform(0.1, 0.7) * loose, 1.2) + smooth_noise(
        rng, n, rng.uniform(0.04, 0.3) * loose, 0.25
    )
    shake = tremor(rng, n) * effort[:, None]
    wander = wander + shake * log_uniform(rng, (0.004, 0.05))
    wrist = wrist * Rotation.from_rotvec(np.deg2rad(wander))
    position = -pivot * wrist.apply([1, 0, 0]) + smooth_noise(rng, n, 0.0015 * loose, 0.8)
    # A bent-back hand can push the case off the line of the forearm.
    seated = Rotation.from_rotvec(np.deg2rad(rng.normal(0, [3, 5, 3])))
    return wrist * seated, position, tremor(rng, n) * effort[:, None] * log_uniform(rng, (0.002, 0.016))


def _hang_swing(rng: np.random.Generator, n: int, degrees: float, decay: float | None = None) -> np.ndarray:
    """`[n, 3]` pendulum swing of a hanging body, mostly front to back. It dies down when `decay` is given."""
    t = np.arange(n) * DT
    phase = 2 * np.pi * rng.uniform(0.35, 0.55) * t + rng.uniform(0, 2 * np.pi)
    size = np.full(n, 1.0) if decay is None else 0.25 + 0.75 * np.exp(-t / decay)
    direction = np.array([rng.normal(0, 0.3), 1, rng.normal(0, 0.2)])
    return np.deg2rad(degrees) * (size * np.sin(phase))[:, None] * direction


GRINDING_SHARE = 0.3  # of sets are slow and shallow


def simulate_supported_set(
    slug: str,
    lifter: Lifter,
    rng: np.random.Generator,
    reps: int | None = None,
    quiet: bool = False,
    grip: str | None = None,
    depth: Range = (0.35, 1.05),
) -> tuple[np.ndarray, np.ndarray]:
    """A set of push-ups, pull-ups or dips, with the plank or hang before and after it.

    `grip` picks a variation by name. `depth` is the share of the full range that lifters use.
    """
    lift = SUPPORTED_LIFTS[slug]
    chosen = lift.grips[grip] if grip else _pick_grip(lift, rng)
    reps = reps or int(rng.integers(4, 13))
    kipping = lift.pulls and rng.random() < lift.kipping
    # Slow and short of full depth is the hardest set to notice, and would rarely come up by chance.
    grinding = not kipping and rng.random() < GRINDING_SHARE
    share = rng.uniform(0.55, 1) if grinding else rng.beta(1.1, 1.9)  # most people go most of the way
    deepest = depth[1] - (depth[1] - depth[0]) * share

    def slow_half(bounds: Range) -> Range:
        return (float(np.sqrt(bounds[0] * bounds[1])), bounds[1]) if grinding else bounds

    seconds = {
        "bending": log_uniform(rng, (0.35, 0.7) if kipping else slow_half(lift.bending)),
        "straightening": log_uniform(rng, (0.4, 0.8) if kipping else slow_half(lift.straightening)),
        "hold_bent": rng.uniform(*lift.hold_bent) * (not kipping),
        "hold_straight": rng.uniform(*lift.hold_straight) * (not kipping),
    }
    fatigue, hard = rng.uniform(0, 0.6), "bending" if lift.pulls else "straightening"

    def length(name: str, tired: float) -> int:
        slower = 1 + fatigue * tired if name == hard else 1
        return round(seconds[name] * slower * np.exp(rng.normal(0, 0.1)) * SAMPLE_RATE)

    lead, tail = (int(rng.uniform(0.6, 4.0) * SAMPLE_RATE) for _ in range(2))
    parts, work, turns, clock, level = [np.zeros(lead)], [np.full(lead, 0.8)], [], lead, 0.0
    for rep in range(reps):
        tired = (rep / max(reps - 1, 1)) ** 2
        low, high = rng.uniform(0, 0.08), rng.uniform(0.88, 1.0) * (1 - 0.15 * fatigue * tired)
        bend = minimum_jerk(length("bending", tired)) ** rng.uniform(0.8, 1.25)
        back = minimum_jerk(length("straightening", tired)) ** rng.uniform(0.8, 1.25)
        cycle = [
            level + (high - level) * bend,
            np.full(length("hold_bent", tired), high),
            high + (low - high) * back,
            np.full(length("hold_straight", tired), low),
        ]
        turns += [(clock + len(bend), 0.6), (clock + len(cycle[0]) + len(cycle[1]) + len(back), 1.0)]
        parts += cycle
        exertion = {"bending": 1.0, "straightening": 1.0, hard: 1.4 + 0.5 * tired}
        work += [np.full(len(c), w) for c, w in zip(cycle, (exertion["bending"], 1.2, exertion["straightening"], 0.8))]
        clock += sum(map(len, cycle))
        level = low
    parts.append(np.full(tail, level))
    work.append(np.full(tail, 0.9))
    bend = gaussian_filter1d(np.concatenate(parts), 2, mode="nearest") * deepest
    effort = gaussian_filter1d(np.concatenate(work), 8, mode="nearest")
    n = len(bend)
    active = np.zeros(n, bool)
    active[lead:clock] = True

    swing = np.zeros((n, 3))
    if lift.pulls:
        swing = _hang_swing(rng, n, abs(rng.normal(0, 1.5)), decay=rng.uniform(4, 20))
    if kipping:  # the body arches and hollows once per rep, ahead of the pull
        drive = np.gradient(gaussian_filter1d(bend, 6, mode="nearest"))
        swing[:, 1] += np.deg2rad(rng.uniform(10, 24)) * drive / max(np.abs(drive).max(), 1e-9)

    wrist, position, extra = supported_arm(chosen, lifter, bend, effort, swing, rng)
    peak = log_uniform(rng, lift.recoil) * (2.5 if kipping else 1)
    for index, size in turns:
        add_at(extra, max(index - 4, 0), recoil(rng, peak * size * rng.uniform(0.6, 1.3)))
    return imu_from_motion(wrist * lifter.strap, position, rng, extra, quiet), active


def _hold(slug: str, rng: np.random.Generator, n: int, lifter: Lifter) -> tuple[Rotation, np.ndarray, np.ndarray]:
    """Gets into the position a lift starts from, stays there, and gets out again without doing a rep."""
    lift = SUPPORTED_LIFTS[slug]
    grip = _pick_grip(lift, rng)
    # Usually with straight arms. The rest hold themselves part way, or at the bottom.
    level = rng.uniform(0, 0.12) if rng.random() < 0.7 else rng.uniform(0.2, 1)
    bend = np.full(n, level)
    # People shift their weight now and then: once, not back and forth.
    for _ in range(rng.poisson(n * DT / 7)):
        shift = minimum_jerk(int(rng.uniform(0.4, 1.8) * SAMPLE_RATE)) * rng.normal(0, 0.07)
        at = int(rng.integers(0, n))
        bend[at:] += np.concatenate([shift, np.full(max(n - at - len(shift), 0), shift[-1])])[: n - at]
    effort = np.linspace(rng.uniform(0.6, 1), rng.uniform(0.9, 2), n)  # shakes more as it gets harder
    swing = np.zeros((n, 3))
    if lift.pulls:
        # More swing than this tilts the forearm as far as a strict pull-up, at much the same pace.
        swing = _hang_swing(rng, n, min(abs(rng.normal(0, 1.3)), 3.5), decay=rng.uniform(2, 10))
    wrist, position, extra = supported_arm(grip, lifter, np.clip(bend, 0, 1), effort, swing, rng)

    if rng.random() < 0.5:  # otherwise the whole recording is the hold
        turns, place = wrist.as_quat(), position.copy()
        for entering in (True, False):
            moving = minimum_jerk(int(min(rng.uniform(0.6, 2) * SAMPLE_RATE, n / 6)))
            edge = len(moving) + int(rng.uniform(0.05, 0.17) * n)
            anchor = edge if entering else n - edge
            other, away = _random_pose(rng), rng.normal(0, 0.3, 3)
            progress = 1 - moving if entering else moving  # 1 is away from the floor or bar
            span = slice(anchor - len(moving), anchor) if entering else slice(anchor, anchor + len(moving))
            delta = (wrist[anchor].inv() * other).as_rotvec()
            turns[span] = (wrist[anchor] * Rotation.from_rotvec(progress[:, None] * delta)).as_quat()
            place[span] = position[anchor] + progress[:, None] * away
            outside = slice(0, span.start) if entering else slice(span.stop, n)
            idle = np.deg2rad(smooth_noise(rng, n, rng.uniform(0.5, 3), 1.5))
            idle = (idle - idle[span.start if entering else span.stop - 1])[outside]
            turns[outside] = (other * Rotation.from_rotvec(idle)).as_quat()
            place[outside] = position[anchor] + away
            extra[outside] = 0
            if entering:
                add_at(extra, anchor, knock(rng, 0.4))  # the hand meets the floor or the bar
        wrist, position = Rotation.from_quat(turns), gaussian_filter1d(place, 2, axis=0, mode="nearest")
    return wrist, position, extra


# MARK: Null activities


def _random_pose(rng: np.random.Generator) -> Rotation:
    """Where an idle or busy arm tends to be: hanging, or out in front with the palm at any angle."""
    if rng.random() < 0.4:
        fore = np.array([rng.normal(0.1, 0.2), rng.normal(0.05, 0.15), -1])
        dorsal = np.array([rng.normal(0.2, 0.5), 1, 0])
    else:
        fore = np.array([1, rng.normal(-0.4, 0.5), rng.normal(0, 0.6)])
        dorsal = np.array([0, rng.normal(0.4, 0.8), rng.normal(0.4, 0.8)]) + 1e-3
    return frame(fore, dorsal)


def _waypoints(
    rng: np.random.Generator, n: int, move: Range, hold: Range, reach: float, bump: float = 0
) -> tuple[Rotation, np.ndarray, np.ndarray]:
    """Moves between random poses with irregular timing, optionally knocking something at the end of a move."""
    position, extra = np.zeros((n, 3)), np.zeros((n, 3))
    current, place = _random_pose(rng), np.zeros(3)
    turns, k = np.empty((n, 4)), 0
    while k < n:
        target = _random_pose(rng)
        destination = place * 0.3 + rng.normal(0, reach, 3)
        moving = minimum_jerk(int(rng.uniform(*move) * SAMPLE_RATE))
        progress = np.concatenate([moving, np.ones(int(rng.uniform(*hold) * SAMPLE_RATE))])
        delta = (current.inv() * target).as_rotvec()
        end = min(n, k + len(progress))
        progress_here = progress[: end - k, None]
        turns[k:end] = (current * Rotation.from_rotvec(progress_here * delta)).as_quat()
        position[k:end] = place + progress_here * (destination - place)
        if bump and rng.random() < 0.7:
            add_at(extra, k + len(moving), knock(rng, bump))
        current, place, k = target, destination, k + len(progress)
    return Rotation.from_quat(turns), position, extra


def _idle(rng: np.random.Generator, n: int) -> tuple[Rotation, np.ndarray, np.ndarray | None]:
    """Resting between sets, or holding a weight still."""
    pose = _random_pose(rng)
    if rng.random() < 0.35:  # set up for a lift without moving, such as standing with the bar on the back
        lift = LIFTS[str(rng.choice(list(LIFTS)))]
        end = lift.end if rng.random() < 0.5 else lift.start
        pose = _varied(end, np.deg2rad(rng.normal(0, 12)), rng.normal(0, 0.1, 3), rng)[1]
    sway = smooth_noise(rng, n, rng.uniform(0.3, 4), 2.5)
    return pose * Rotation.from_rotvec(np.deg2rad(sway)), smooth_noise(rng, n, rng.uniform(0.001, 0.012), 1.5), None


def _walking(rng: np.random.Generator, n: int) -> tuple[Rotation, np.ndarray, np.ndarray | None]:
    t = np.arange(n) * DT
    stride = rng.uniform(0.75, 1.1)  # one arm swing each way, two steps
    phase = 2 * np.pi * stride * t + smooth_noise(rng, n, 0.3, 3, 1)[:, 0] + rng.uniform(0, 6.28)
    carrying = rng.random() < 0.3  # a bottle or dumbbell in the hand damps the swing
    swing = np.deg2rad(rng.uniform(3, 9) if carrying else rng.uniform(10, 32)) * np.sin(phase)
    base = frame(np.array([rng.normal(0.2, 0.15), 0.08, -1]), np.array([rng.normal(0.2, 0.4), 1, 0]))
    wrist = Rotation.from_rotvec(-swing[:, None] * np.array(OUT)) * base
    position = 0.5 * wrist.apply([1, 0, 0])
    position[:, 2] += rng.uniform(0.015, 0.035) * np.cos(2 * phase)
    extra = np.zeros((n, 3))
    for strike in np.arange(rng.uniform(0, 0.5), n * DT, 0.5 / stride):
        add_at(extra, int(strike * SAMPLE_RATE), knock(rng, 0.15))
    return wrist, position, extra


def _plate_loading(rng: np.random.Generator, n: int) -> tuple[Rotation, np.ndarray, np.ndarray | None]:
    return _waypoints(rng, n, move=(0.5, 1.6), hold=(0.1, 1.5), reach=0.35, bump=0.7)


def _fidgeting(rng: np.random.Generator, n: int) -> tuple[Rotation, np.ndarray, np.ndarray | None]:
    """Wiping down a bench, talking with the hands, adjusting a belt."""
    return _waypoints(rng, n, move=(0.25, 0.9), hold=(0, 1), reach=0.15)


def _drinking(rng: np.random.Generator, n: int) -> tuple[Rotation, np.ndarray, np.ndarray | None]:
    low = frame(np.array([0.7, -0.2, rng.uniform(-0.9, 0)]), np.array([0.1, 1, 0.1]))
    mouth = frame(np.array([0.1, -0.6, 0.8]), np.array([0.7, 0.6, 0.3]))
    tip = mouth * Rotation.from_rotvec(np.deg2rad([rng.uniform(20, 55), rng.uniform(-10, 10), 0]))
    rise, tilt, k = np.zeros(n), np.zeros(n), int(rng.uniform(0, 1.5) * SAMPLE_RATE)
    while k < n:
        lift = minimum_jerk(int(rng.uniform(0.7, 1.4) * SAMPLE_RATE))
        sip = int(rng.uniform(1.2, 4) * SAMPLE_RATE)
        lower = 1 - minimum_jerk(int(rng.uniform(0.7, 1.5) * SAMPLE_RATE))
        add_at(rise, k, np.concatenate([lift, np.ones(sip), lower]))
        half = minimum_jerk(max(sip // 3, 2))
        add_at(tilt, k + len(lift), np.concatenate([half, np.ones(max(sip - 2 * len(half), 0)), 1 - half]))
        k += len(lift) + sip + len(lower) + int(rng.uniform(1, 6) * SAMPLE_RATE)
    wrist = low * Rotation.from_rotvec(rise[:, None] * (low.inv() * mouth).as_rotvec())
    wrist = wrist * Rotation.from_rotvec(tilt[:, None] * (mouth.inv() * tip).as_rotvec())
    return wrist, rise[:, None] * np.array([-0.1, -0.05, 0.35]) + smooth_noise(rng, n, 0.004, 0.8), None


def _checking_watch(rng: np.random.Generator, n: int) -> tuple[Rotation, np.ndarray, np.ndarray | None]:
    """Raises the watch to read it, often between two reps' worth of time, and lowers it again."""
    low = _random_pose(rng)
    read = frame(
        np.array([0.35 + rng.normal(0, 0.15), -1, rng.normal(0.1, 0.2)]), np.array([-0.5, rng.normal(0, 0.2), 1])
    )
    rise, k = np.zeros(n), int(rng.uniform(0, 2) * SAMPLE_RATE)
    while k < n:
        up, down = (minimum_jerk(int(rng.uniform(0.4, 1.1) * SAMPLE_RATE)) for _ in range(2))
        glance = np.ones(int(rng.uniform(0.6, 5) * SAMPLE_RATE))
        add_at(rise, k, np.concatenate([up, glance, 1 - down]))
        k += len(up) + len(glance) + len(down) + int(rng.uniform(1.5, 8) * SAMPLE_RATE)
    sway = np.deg2rad(smooth_noise(rng, n, rng.uniform(0.5, 2), 1.5))
    wrist = low * Rotation.from_rotvec(rise[:, None] * (low.inv() * read).as_rotvec()) * Rotation.from_rotvec(sway)
    return wrist, rise[:, None] * np.array([0.05, -0.1, 0.3]) + smooth_noise(rng, n, 0.004, 1), None


def _typing(rng: np.random.Generator, n: int) -> tuple[Rotation, np.ndarray, np.ndarray | None]:
    """Palms down on a keyboard, with bursts of key strikes and small reaches sideways."""
    pose = frame(np.array([1, rng.normal(-0.3, 0.2), rng.normal(0, 0.15)]), np.array([0, rng.normal(0.1, 0.2), 1]))
    extra, turns, k = np.zeros((n, 3)), smooth_noise(rng, n, rng.uniform(0.5, 2.5), 0.5), 0
    while k < n:
        for _ in range(int(rng.integers(3, 25))):
            add_at(extra, k, knock(rng, rng.uniform(0.01, 0.06)))
            k += max(int(rng.uniform(0.08, 0.3) * SAMPLE_RATE), 1)
        k += int(rng.exponential(1.5) * SAMPLE_RATE)
    return pose * Rotation.from_rotvec(np.deg2rad(turns)), smooth_noise(rng, n, 0.006, 0.6), extra


def _shaking_out(rng: np.random.Generator, n: int) -> tuple[Rotation, np.ndarray, np.ndarray | None]:
    """Shakes tired hands and forearms loose in bursts, with rest in between."""
    rate = rng.uniform(2.5, 5.5)
    size = np.deg2rad(min(rng.uniform(8, 40), 170 / rate))
    burst, k = np.zeros(n), int(rng.uniform(0, 1.5) * SAMPLE_RATE)
    while k < n:
        ramp = minimum_jerk(int(0.2 * SAMPLE_RATE))
        shaking = np.concatenate([ramp, np.ones(int(rng.uniform(0.6, 4) * SAMPLE_RATE)), 1 - ramp])
        add_at(burst, k, shaking)
        k += len(shaking) + int(rng.uniform(0.5, 6) * SAMPLE_RATE)
    phase = 2 * np.pi * np.cumsum(rate * (1 + smooth_noise(rng, n, 0.08, 0.6, 1)[:, 0])) * DT
    axis = unit(np.array([rng.normal(0, 1), rng.normal(0, 0.6), rng.normal(0, 0.6)]) + 1e-6)
    drift = np.deg2rad(smooth_noise(rng, n, rng.uniform(2, 8), 1.2))
    wrist = (
        _random_pose(rng)
        * Rotation.from_rotvec(drift)
        * Rotation.from_rotvec((burst * np.sin(phase) * size)[:, None] * axis)
    )
    position = 0.12 * wrist.apply([1, 0, 0])
    return wrist, position + burst[:, None] * np.sin(phase + 0.8)[:, None] * rng.normal(0, 0.005, 3), None


def _phone(rng: np.random.Generator, n: int) -> tuple[Rotation, np.ndarray, np.ndarray | None]:
    fore = np.array([0.7, -0.5, rng.uniform(-0.1, 0.8)])
    pose = frame(fore, np.array([0.3, 0.5, rng.uniform(-1, 0.6)]))
    flick = np.zeros((n, 3))
    k = 0
    while k < n:
        width = int(rng.uniform(0.15, 0.4) * SAMPLE_RATE)
        add_at(flick, k, np.sin(np.linspace(0, np.pi, width))[:, None] * np.deg2rad(rng.normal(0, 5, 3)))
        k += width + int(rng.exponential(1.2) * SAMPLE_RATE)
    sway = np.deg2rad(smooth_noise(rng, n, 1.2, 2))
    return pose * Rotation.from_rotvec(flick + sway), smooth_noise(rng, n, 0.004, 1), None


NULL_ACTIVITIES = {
    "idle": _idle,
    "walking": _walking,
    "plate-loading": _plate_loading,
    "drinking": _drinking,
    "phone": _phone,
    "fidgeting": _fidgeting,
    "checking-watch": _checking_watch,
    "typing": _typing,
    "shaking-out": _shaking_out,
}

# The same position as a lift, without the reps. Only these teach the model where a set begins.
HOLDS = {"plank": "push-up", "dead-hang": "pull-up", "dip-support": "tricep-dip"}


def simulate_null(name: str, lifter: Lifter, rng: np.random.Generator, seconds: float = 24) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    if name in HOLDS:
        wrist, position, extra = _hold(HOLDS[name], rng, n, lifter)
    else:
        wrist, position, extra = NULL_ACTIVITIES[name](rng, n)
    return imu_from_motion(wrist * lifter.strap, position, rng, extra)


# MARK: Data set


SUPPORTED_SETS = 4  # sets per lifter of push-ups, pull-ups and dips, so that every grip gets enough lifters
HOLD_SPELLS = 6


def simulate_recordings(lifters: int, seed: int = 0) -> list[Recording]:
    """Every lifter does a set of each lift, or a few when it has several grips, and some of each null activity."""
    recordings = []
    for person, child in enumerate(np.random.SeedSequence(seed).spawn(lifters)):
        rng = np.random.default_rng(child)
        lifter, group = Lifter.random(rng), f"synthetic-{seed}-{person}"
        sets = [slug for slug in CLASS_LABELS[1:] for _ in range(SUPPORTED_SETS if slug in SUPPORTED_LIFTS else 1)]
        for slug in sets:
            channels, active = simulate_set(slug, lifter, rng)
            label = np.where(active, index_of(slug), NULL_INDEX)
            if len(channels) >= WINDOW:
                recordings.append(Recording(channels, label, active, group, "synthetic"))
        for name in (*NULL_ACTIVITIES, *HOLDS):
            for _ in range(HOLD_SPELLS if name in HOLDS else 2):
                channels = simulate_null(name, lifter, rng)
                recordings.append(Recording.uniform(channels, NULL_INDEX, False, group, "synthetic"))
    return recordings
