"""Shared building blocks for the lifts: trunk postures, gripping hands, and one lifter's personal style."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.special import ndtr

from .anthropometry import Body, Lifter
from .kinematics import (
    Arm,
    Motion,
    Trunk,
    arm_to_grip,
    arm_to_point,
    clavicle_rotation,
    frame_xy,
    legs_to_feet,
    rot_y,
    rot_z,
    slerp,
    transpose,
    trunk,
)
from .tempo import Reps, Tempo

D = np.pi / 180


class Draw:
    """Random numbers with a memory of who is lifting.

    The same lifter gets similar values for the same setting of the same lift every time, and other lifters get
    others, the way grip width or bar path is a personal habit.
    """

    def __init__(self, lifter: Lifter, rng: np.random.Generator, key: str) -> None:
        self.lifter, self.rng = lifter, rng
        self.count = sum(map(ord, key))

    def __call__(self, low: float, high: float) -> float:
        self.count += 7
        z = 0.75 * self.lifter.style[self.count % len(self.lifter.style)] + 0.66 * self.rng.normal()
        return float(low + (high - low) * ndtr(z))

    def pick(self, options: dict[str, float]) -> str:
        shares = np.array(list(options.values()), float)
        return str(self.rng.choice(list(options), p=shares / shares.sum()))

    def chance(self, share: float) -> bool:
        return bool(self.rng.random() < share)


@dataclass
class Recipe:
    """One way of doing one lift. `episode.py` adds the walk in, the setup, and the way out."""

    variant: str
    motion: Callable[[Reps], Motion]
    tempo: Tempo
    kit: str  # how the lift is set up: see episode.py
    load: float = 0.0  # kg, per hand for dumbbells
    effort: float = 1.0
    wander: float = 1.0
    feet: np.ndarray | None = None  # [2, 3] ankles, where they stay on the floor
    hands: tuple[int, ...] = (0, 1)  # the hands that hold something
    posture: str = "stand"  # what the lifter does just before: stand, seat, bench
    options: dict = field(default_factory=dict)
    pace: float = 1.0
    reps: int | None = None


# MARK: Postures


def feet_at(b: Body, x: float = 0.0, y: float = 0.13) -> np.ndarray:
    return np.array([[x, y, b.foot], [x, -y, b.foot]])


def lerp(a, b, s: np.ndarray) -> np.ndarray:
    """`[T, ...]` straight line from `a` to `b`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.asarray(s, float)
    return a + (b - a) * (s[:, None] if a.ndim == 1 or b.ndim == 1 else s)


def standing(b: Body, pitch, drop=0.012, x=0.0, spine=None, clavicle=None, yaw=0.0) -> Trunk:
    """Upright or hinged at the hips. The hips move back as the chest goes forward, to stay in balance."""
    pitch, drop, x = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (pitch, drop, x)))
    root = np.stack([x - 0.24 * np.sin(np.maximum(pitch, 0)), np.zeros(len(pitch)), b.standing - drop], axis=1)
    return trunk(b, root, rot_z(np.broadcast_to(yaw, pitch.shape)) @ rot_y(pitch), spine, clavicle)


def seated(b: Body, lean, seat: float = 0.47, spine=None, clavicle=None) -> Trunk:
    lean = np.atleast_1d(np.asarray(lean, float))
    return trunk(b, np.array([0.0, 0.0, seat + 0.09]), rot_y(lean), spine, clavicle)


def supine(b: Body, n: int, incline: float, height: float = 0.43, arch: float = 0.12, clavicle=None) -> Trunk:
    """Face up on a bench with the head toward -x."""
    rot = np.broadcast_to(rot_y(-(np.pi / 2 - incline)), (n, 3, 3))
    return trunk(b, np.array([0.0, 0.0, height + 0.10]), rot, np.array([-arch, 0, 0]), clavicle)


def legs(b: Body, t: Trunk, feet: np.ndarray, knee_out: float = 0.3, hint=None):
    return legs_to_feet(b, t.root_pos, t.root_rot, feet, knee_out, None if hint is None else np.asarray(hint, float))


SEATED_KNEES = (0.5, 0.25, 1.0)


def by_elbow(straight: np.ndarray, bent: float = 125.0, locked: float = 9.0) -> np.ndarray:
    """How far apart hand and shoulder are, 0 to 1, when the elbow opens evenly from bent (0) to straight (1).

    Near lockout a small change of distance takes a large turn of the elbow. People move their joints smoothly,
    not their hands, so a rep that is even in distance would snap at the top.
    """
    u = np.asarray(straight, float)
    angle = (bent + (locked - bent) * np.clip(u, 0, 1)) * D / 2
    low, high = np.cos(bent * D / 2), np.cos(locked * D / 2)
    share = (np.cos(angle) - low) / (high - low)
    return share + np.minimum(u, 0) + np.maximum(u - 1, 0) * 0.1


# MARK: Hands on things


def grip_both(
    b: Body,
    t: Trunk,
    target: Callable[[int], np.ndarray],
    axis,
    hint,
    extension=0.0,
) -> tuple[Arm, Arm]:
    """Both hands on handles. Everything is written for the left hand. The right hand gets the mirror image.

    `target(side)` gives `[T, 3]`. `axis` and `hint` may be constant or `[T, 3]`.
    """
    flip = np.array([1.0, -1.0, 1.0])
    arms = []
    for side in range(2):
        m = flip if side else np.ones(3)
        arms.append(
            arm_to_grip(
                b, t, side, target(side) * m, np.asarray(axis, float) * m, np.asarray(hint, float) * m, extension
            )
        )
    return arms[0], arms[1]


def point_both(
    b: Body, t: Trunk, target: Callable[[int], np.ndarray], hint, roll, extension=0.0, deviation=0.0
) -> tuple[Arm, Arm]:
    """Both fists at a place with a given forearm roll in radians. Written for the left hand, like `grip_both`."""
    flip = np.array([1.0, -1.0, 1.0])
    arms = [
        arm_to_point(
            b,
            t,
            side,
            target(side) * (flip if side else 1),
            np.asarray(hint, float) * (flip if side else 1),
            roll,
            extension,
            deviation,
        )
        for side in range(2)
    ]
    return arms[0], arms[1]


@dataclass(frozen=True)
class Shape:
    """An arm by its anatomy. Directions are for a left arm, +y away from the body."""

    upper: tuple[float, float, float]
    flexor: tuple[float, float, float]  # the side the elbow folds toward
    elbow: float  # degrees
    roll: float  # degrees, positive is palm down, -90 is palm up
    deviation: float = 0.0
    extension: float = 0.0


def swing(t: Trunk, side: int, start: Shape, end: Shape, s: np.ndarray, in_world: bool = False, elbow_lead=0.0) -> Arm:
    """One arm moving from `start` to `end` as `s` goes from 0 to 1."""
    a, b = (frame_xy(np.array(p.upper, float), -np.array(p.flexor, float)) for p in (start, end))
    path = slerp(a, b, s)
    if in_world:
        relative = transpose(t.clavicle_rot[:, side]) @ path
    else:
        relative = transpose(clavicle_rotation(t.clavicle[:, side])) @ path
    bend = np.clip(s + elbow_lead * np.sin(np.pi * np.clip(s, 0, 1)), 0, 1.1) if elbow_lead else s

    def mix(name: str, w: np.ndarray) -> np.ndarray:
        x, y = getattr(start, name) * D, getattr(end, name) * D
        return x + (y - x) * w

    return Arm(relative, mix("elbow", bend), mix("roll", s), mix("deviation", s), mix("extension", s))


def hanging(
    t: Trunk, side: int, n: int, forward: float = 0.12, out: float = 0.14, bend: float = 14, roll: float = 15
) -> Arm:
    """A relaxed arm at the side."""
    shape = Shape((forward - 0.12, out, -1), (1, -0.35, 0), bend, roll)
    return swing(t, side, shape, shape, np.zeros(n), in_world=False)
