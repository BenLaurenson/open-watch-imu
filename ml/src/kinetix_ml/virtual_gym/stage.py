"""Strings movements into one continuous episode and keeps track of what the hands are holding."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .anthropometry import Lifter
from .kinematics import (
    MIRROR,
    REF_RATE,
    Arm,
    Motion,
    Trunk,
    arm_to_grip,
    arm_to_point,
    blend,
    compose,
    hand_pose,
    legs_to_feet,
    rot_y,
    rot_z,
    trunk,
)
from .model import Cable, Grasp, Item, Scenery
from .physics import Plan, smooth_noise
from .rig import SEATED_KNEES, D, Shape, feet_at, swing
from .tempo import minimum_jerk


@dataclass(frozen=True)
class Point:
    """A hand at a place relative to the middle of the shoulders: x ahead, y away from the body's side, z up."""

    x: float
    y: float
    z: float
    roll: float = 0.0  # degrees of pronation, ignored when `pinky` is given
    hint: tuple[float, float, float] = (-0.3, 0.5, -1.0)
    extension: float = 0.0
    pinky: tuple[float, float, float] | None = None  # which way the little finger points


ArmSpec = Shape | Point

IDLE = Shape((0.0, 0.14, -1), (1, -0.35, 0), 14, 15)
ON_HIP = Point(0.02, 0.20, -0.50, -20, (-0.4, 1.0, 0.0), 35)
CROSSED = Point(0.20, -0.10, -0.24, 40, (-0.1, 1.0, -0.8), -5)
ON_THIGH = Point(0.30, 0.17, -0.46, 40, (-0.5, 0.5, -1.0), 5)
IN_LAP = Point(0.32, 0.17, -0.34, -10, (-0.6, 0.5, -1.0), 0)  # dumbbells resting on the thighs
BEHIND = Point(-0.14, 0.03, -0.50, 60, (-0.8, 0.7, 0.2), 0)


def one_arm(lifter: Lifter, t: Trunk, side: int, spec: ArmSpec) -> Arm:
    n = len(t.root_pos)
    if isinstance(spec, Shape):
        return swing(t, side, spec, spec, np.zeros(n))
    scale, flip = lifter.body.height / 1.75, MIRROR if side else np.ones(3)
    # Places are relative to the body's heading and lean.
    local = np.array([spec.x, spec.y, spec.z]) * scale * flip
    place = t.shoulder_pos.mean(axis=1) + np.einsum("tij,j->ti", t.thorax_rot, local)
    hint = np.einsum("tij,j->ti", t.thorax_rot, np.array(spec.hint) * flip)
    if spec.pinky is not None:
        axis = np.einsum("tij,j->ti", t.thorax_rot, np.array(spec.pinky) * flip)
        return arm_to_grip(lifter.body, t, side, place, axis, hint, spec.extension * D)
    return arm_to_point(lifter.body, t, side, place, hint, spec.roll * D, spec.extension * D)


def pose(
    lifter: Lifter,
    left: ArmSpec,
    right: ArmSpec,
    base: str = "stand",
    pitch: float = 0.0,
    drop: float = 0.012,
    x: float = 0.0,
    yaw: float = 0.0,
    spine=None,
    clavicle=None,
    seat: float = 0.47,
) -> Motion:
    """One whole-body pose. `pitch`, `yaw` and `spine` are in degrees."""
    b = lifter.body
    spine = None if spine is None else np.asarray(spine, float) * D
    if base == "stand":
        root = np.array([x - 0.24 * np.sin(max(pitch, 0) * D), 0, b.standing - drop])
        feet, hint = feet_at(b, x), None
    else:
        root, feet, hint = np.array([x, 0, seat + 0.09]), feet_at(b, x + 0.42, 0.18), np.array(SEATED_KNEES)
    turn = rot_z(yaw * D)
    t = trunk(b, root[None], (turn @ rot_y(pitch * D))[None], spine, clavicle)
    feet = (feet - [x, 0, 0]) @ turn.T + [x, 0, 0]
    hint = turn @ (np.array([1.0, 0.3, 0.05]) if hint is None else hint)
    legs = legs_to_feet(b, t.root_pos, t.root_rot, feet, knee_hint=hint)
    return compose(t, (one_arm(lifter, t, 0, left), one_arm(lifter, t, 1, right)), legs)


@dataclass
class Held:
    side: int
    item: str
    start: float
    stop: float = np.inf
    options: dict = field(default_factory=dict)


class Stage:
    """Collects movements, then works out where the equipment has to be for the hands to meet it."""

    def __init__(self, lifter: Lifter, rng: np.random.Generator) -> None:
        self.lifter, self.rng = lifter, rng
        self.parts: list[Motion] = []
        self.work: list[np.ndarray] = []
        self.pushes: list[np.ndarray] = []
        self.items: dict[str, dict] = {}
        self.held: list[Held] = []
        self.scenery = Scenery()
        self.free: list[tuple[float, float]] = []
        self.soft: list[tuple[float, float]] = []
        self.marks: dict = {}
        self.effort, self.wander, self.soft_give, self.swing_damping = 1.0, 1.0, 0.075, 0.0
        self.touch = {"feet_touch": False, "hands_touch": False, "knees_touch": False}
        self._length = 0

    # MARK: Moving

    @property
    def now(self) -> float:
        return self._length / REF_RATE

    @property
    def last(self) -> Motion:
        return self.parts[-1].at(-1)

    def add(self, motion: Motion, work: float | np.ndarray = 0.6, pushes: np.ndarray | None = None) -> None:
        n = len(motion)
        self.parts.append(motion)
        self.work.append(np.broadcast_to(np.asarray(work, float), (n,)).copy())
        self.pushes.append(np.zeros((n, 3)) if pushes is None else pushes)
        self._length += n

    def go(self, target: Motion, seconds: float, work: float = 0.8, arms_late: float = 0.0) -> None:
        """Moves to `target`. `arms_late` above 0 lets the arms trail the body by that share of the time."""
        if self.parts:
            # Nobody whips an arm round just because it has far to go. The peak of a smooth move is 1.9 times its mean.
            seconds = max(seconds, 1.9 * _farthest_turn(self.last, target) / self.rng.uniform(4.0, 7.5))
        n = max(int(seconds * REF_RATE), 8)
        s = minimum_jerk(n)
        arms = None
        if arms_late:
            u = np.linspace(0, 1, n)
            u = np.clip((u - max(arms_late, 0)) / (1 - abs(arms_late)), 0, 1)
            arms = u**3 * (10 - 15 * u + 6 * u * u)
        if not self.parts:
            self.add(target.held(n), work)
            return
        self.add(blend(self.last, target, s, arms), work)

    def hold(self, seconds: float, work: float = 0.6) -> None:
        n = int(seconds * REF_RATE)
        if n > 0:
            self.add(self.last.held(n), work)

    def nudge(self, at: float, size: float, vertical: float = 1.0) -> None:
        """A knock at time `at`: something heavy lands or a foot comes down. `size` is in metres of give."""
        self.marks.setdefault("nudges", [])
        self.marks["nudges"].append((at, size, vertical))

    # MARK: Equipment

    def bring(self, name: str, kind: str, mass: float = 0.0, **options) -> str:
        self.items[name] = {"kind": kind, "mass": mass, **options}
        return name

    def grab(self, side: int, item: str, **options) -> None:
        self.held.append(Held(side, item, self.now, options=options))

    def release(self, item: str | None = None, side: int | None = None) -> None:
        for h in self.held:
            if h.stop == np.inf and item in (None, h.item) and side in (None, h.side):
                h.stop = self.now

    # MARK: Wrapping up

    def plan(self) -> Plan:
        motion = Motion.concat(self.parts)
        n = len(motion)
        b = self.lifter.body

        def moment(at: float) -> tuple[Trunk, Motion]:
            m = motion.at(min(int(round(at * REF_RATE)), n - 1))
            return trunk(b, m.root_pos, m.root_rot, m.spine, m.clavicle), m

        def hand(side: int, at: float) -> tuple[np.ndarray, np.ndarray]:
            t, m = moment(at)
            arm = Arm(*(getattr(m, name)[:, side] for name in Arm.__dataclass_fields__))
            _, grip, rot = hand_pose(b, t, side, arm)
            return grip[0], rot[0]

        items, grasps, parked = [], [], {}
        for name, options in self.items.items():
            options = dict(options)
            repark = options.pop("repark", True)
            seat = options.pop("seat", None)  # the item in the first hand's frame
            upright = options.pop("upright", False)
            place = options.pop("place", None)
            shelf = options.pop("shelf", None)
            holds = sorted((h for h in self.held if h.item == name), key=lambda h: (h.start, h.side))
            hands = [h for h in holds if h.side < 2]
            first = hands[0].start if hands else 0.0
            if place is not None:
                pos, rot = place
            elif options["kind"] in ("barbell", "ezbar", "latbar"):
                pos, rot = np.mean([hand(k, first)[0] for k in (0, 1)], axis=0), np.eye(3)
            else:
                pos, rot = hand(hands[0].side, first)
                if seat is not None:
                    pos, rot = pos + rot @ seat[0], rot @ seat[1]
                if upright:
                    pos = np.mean([hand(h.side, first)[0] for h in hands if h.start == first], axis=0)
                if upright or options["kind"] in ("fixed", "sprung"):
                    rot = np.eye(3)
            if options["kind"] == "fixed":
                pos = np.zeros(3)
            if options.get("on_floor"):
                pos = np.array([pos[0], pos[1], options["size"]])
            item = Item(name=name, pos=pos, rot=rot, **options)
            if shelf is not None:
                lowest = _lowest(item)
                item.supports = [(np.array([pos[0], pos[1], lowest - 0.001]), shelf)]
            items.append(item)
            # Later hands take hold of an item that the first hand has carried somewhere else.
            carrier_pos, carrier_rot = hand(hands[0].side, first) if hands else (pos, rot)
            in_hand = (carrier_rot.T @ (pos - carrier_pos), carrier_rot.T @ rot)
            for h in holds:
                at_pos, at_rot = pos, rot
                if item.free and hands:
                    if options["kind"] in ("barbell", "ezbar", "latbar"):
                        at_pos, at_rot = np.mean([hand(k, h.start)[0] for k in (0, 1)], axis=0), np.eye(3)
                    elif h is not hands[0]:
                        hp, hr = hand(hands[0].side, h.start)
                        at_pos, at_rot = hp + hr @ in_hand[0], hr @ in_hand[1]
                if h.side == 2:
                    t, _ = moment(h.start)
                    p, r = t.thorax_pos[0], t.thorax_rot[0]
                else:
                    p, r = hand(h.side, h.start)
                grasps.append(Grasp(h.side, name, h.start, h.stop, at_rot.T @ (p - at_pos), at_rot.T @ r, **h.options))
            if item.free:
                spans = [(0.0, first + 0.08 if hands else np.inf)]
                last = max((h.stop for h in hands), default=np.inf)
                if repark and np.isfinite(last) and _comes_back(hand, hands, first, last, options["kind"]):
                    spans.append((last - 0.12, np.inf))  # it lands before the fingers open
                parked[name] = spans

        pushes = np.concatenate(self.pushes)
        t = np.arange(n) / REF_RATE
        for at, size, vertical in self.marks.get("nudges", []):
            u = np.clip(t - at, 0, None)
            ring = np.exp(-u / 0.035) * np.sin(2 * np.pi * 9 * u) * (t >= at)
            pushes[:, 2] -= size * vertical * ring
            pushes[:, 0] += 0.4 * size * ring
        return Plan(
            motion=motion,
            items=items,
            grasps=grasps,
            scenery=self.scenery,
            effort=self.effort,
            work=np.concatenate(self.work),
            wander=self.wander,
            free=self.free,
            soft=self.soft,
            parked=parked,
            pushes=pushes,
            soft_give=self.soft_give,
            swing_damping=self.swing_damping,
            **self.touch,
        )


def _comes_back(hand, holds: list[Held], first: float, last: float, kind: str) -> bool:
    """Whether the hands bring an item back to where they took it. If not, it is let go where it is."""
    sides = (0, 1) if kind in ("barbell", "ezbar", "latbar") else (holds[0].side,)
    there, back = (np.mean([hand(k, at)[0] for k in sides], axis=0) for at in (first, last - 0.02))
    return bool(np.linalg.norm(there - back) < 0.05)


def _farthest_turn(a: Motion, b: Motion) -> float:
    """Radians that the forearm of the busier arm turns through between two poses."""
    most = 0.0
    for side in range(2):
        r = a.shoulder[0, side].T @ b.shoulder[0, side]
        turn = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
        bend = abs(a.elbow[0, side] - b.elbow[0, side]) + 0.6 * abs(a.roll[0, side] - b.roll[0, side])
        most = max(most, float(np.hypot(turn, bend)))
    return most


def _lowest(item: Item) -> float:
    tilt = abs(item.rot[2, 1])
    square = np.sqrt(max(1 - tilt**2, 0))
    m = item.mass
    if item.kind == "dumbbell":
        return item.pos[2] - (0.105 + 0.017 * np.sqrt(m)) * tilt - (0.035 + 0.0105 * np.sqrt(m)) * square
    if item.kind == "kettlebell":
        radius = 0.055 * (m / 8) ** (1 / 3) + 0.02
        return (item.pos + item.rot @ np.array([0, 0, -(radius + 0.045)]))[2] - radius
    if item.kind == "plate":
        return item.pos[2] - item.size * square - 0.018 * tilt
    return item.pos[2] - 0.1 * tilt - 0.036 * square


# MARK: Movements that everything else is built from


def walk(
    lifter: Lifter,
    rng: np.random.Generator,
    seconds: float,
    start: Motion | None = None,
    jog: float = 0.0,
    carrying: bool = False,
    arms=None,
) -> tuple[Motion, np.ndarray, list[tuple[float, float]]]:
    """Walking or jogging on the spot. The watch cannot tell the difference from getting somewhere.

    Returns the motion, how hard it is, and the foot strikes as (seconds, size).
    """
    b, n = lifter.body, max(int(seconds * REF_RATE), 60)
    t = np.arange(n) / REF_RATE
    stride = (1.28 + 0.2 * rng.random()) if jog else rng.uniform(0.74, 1.08)
    phase = 2 * np.pi * np.cumsum(stride * (1 + 0.04 * smooth_noise(rng, n, 1.5, 1)[:, 0])) / REF_RATE + rng.uniform(
        0, 6.28
    )
    ease = np.clip(np.minimum(t, t[-1] - t) / 0.6, 0, 1)
    ease = ease * ease * (3 - 2 * ease)
    reach = np.deg2rad(rng.uniform(20, 32) if jog else rng.uniform(3, 8) if carrying else rng.uniform(8, 26)) * ease
    bend = rng.uniform(75, 100) if jog else rng.uniform(8, 26)
    bob = (rng.uniform(0.035, 0.065) if jog else rng.uniform(0.014, 0.030)) * ease
    turn = np.cumsum(smooth_noise(rng, n, 2.0, 1)[:, 0]) / REF_RATE * rng.uniform(0.1, 0.7)
    root = np.stack(
        [
            0.012 * np.sin(2 * phase + 0.7) * ease,
            rng.uniform(0.012, 0.028) * np.sin(phase) * ease,
            b.standing - 0.03 - bob * np.cos(2 * phase + 0.4),
        ],
        axis=1,
    )
    lean = (rng.uniform(4, 10) if jog else rng.uniform(-1, 5)) * D
    rot = rot_z(turn) @ rot_y(np.full(n, lean))
    spine = np.stack([0 * t, 0.02 * np.sin(phase) * ease, 0.08 * np.sin(phase) * ease], axis=1)
    tr = trunk(b, root, rot, spine)
    both = []
    out, roll = rng.uniform(0.06, 0.18), rng.uniform(-10, 35)
    for side in range(2):
        if arms is not None and arms[side] is not None:
            both.append(one_arm(lifter, tr, side, arms[side]))
            continue
        lag = np.sin(phase + (np.pi if side else 0) + 0.25)
        swing_angle = reach * lag + rng.uniform(-3, 6) * D
        middle = Shape((0, out, -1), (1, -0.3, 0), bend, roll)
        arm = swing(tr, side, middle, middle, np.zeros(n))
        flex = rot_y(-swing_angle)  # forward and up, about the shoulders' line
        arm.shoulder = flex @ arm.shoulder
        arm.elbow = arm.elbow + (0.5 if jog else 0.35) * np.clip(swing_angle, 0, None)
        both.append(arm)
    amplitude = np.deg2rad(38 if jog else 24) * ease
    hip, knee, ankle = np.zeros((n, 2, 3)), np.zeros((n, 2)), np.zeros((n, 2))
    for side in range(2):
        p = phase + (0 if side else np.pi)
        hip[:, side, 0] = amplitude * np.sin(p) + 0.12
        knee[:, side] = 0.15 + (1.5 if jog else 0.95) * ease * np.clip(np.sin(p + 1.35), 0, None) ** 1.5
        ankle[:, side] = 0.05
    strikes = []
    crossing = np.floor((phase + 0.4) / np.pi)
    hardness = rng.uniform(0.004, 0.010) if jog else rng.uniform(0.0008, 0.0035)
    for i in np.flatnonzero(np.diff(crossing) > 0):
        strikes.append((float(t[i]), float(hardness * ease[i] * rng.uniform(0.7, 1.3))))
    return compose(tr, (both[0], both[1]), (hip, knee, ankle)), np.full(n, 0.7), strikes


def fidget_arm(spec: ArmSpec, rng: np.random.Generator, size: float = 0.03) -> ArmSpec:
    """Nobody puts a hand in exactly the same place twice."""
    if isinstance(spec, Point):
        d = rng.normal(0, size, 3)
        return replace(spec, x=spec.x + d[0], y=spec.y + d[1], z=spec.z + d[2], roll=spec.roll + rng.normal(0, 8))
    u = np.array(spec.upper) + rng.normal(0, size * 2, 3)
    return replace(
        spec, upper=tuple(u), elbow=max(spec.elbow + rng.normal(0, 5), 2), roll=spec.roll + rng.normal(0, 10)
    )


__all__ = [
    "BEHIND",
    "CROSSED",
    "IDLE",
    "IN_LAP",
    "ON_HIP",
    "ON_THIGH",
    "Cable",
    "Point",
    "Shape",
    "Stage",
    "fidget_arm",
    "one_arm",
    "pose",
    "walk",
]
