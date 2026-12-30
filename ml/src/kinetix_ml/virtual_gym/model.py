"""Builds the MuJoCo world: an articulated lifter, a watch on a springy strap, and the gym equipment.

The lifter has 37 joints driven by position servos, standing in for muscles. The hips are guided by a soft weld
to a moving target, which stands in for balance and for benches and seats. The guide is off while hanging from
a bar, so the body swings by itself. Hands hold things through soft welds that are switched on and off.

The watch is its own 60 g body on six spring-damper joints. Its accelerometer and gyro therefore read the wrist
through the strap, with the ringing and sag of a real one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .anthropometry import Lifter
from .kinematics import matrix_to_quat, rot_x, rot_y, rot_z

TIMESTEP = 0.005  # 200 Hz
SIDES = ("L", "R")
CLOSING = 0.06  # seconds. Fingers close gently around a handle before they hold it firmly.

# Muscle servo gains in Nm/rad, their damping, and the inertia of muscle and tissue that moves with the joint.
# MuJoCo integrates damping implicitly but solves contacts and welds without it. So at 200 Hz a joint chatters
# once damping times the timestep outweighs its inertia, and these are chosen to stay clear of that.
GAINS: dict[str, tuple[float, float, float]] = {
    "spine": (5000, 260, 1.2),
    "clavicle": (3500, 110, 0.5),
    "shoulder": (2400, 62, 0.16),
    "elbow": (1900, 32, 0.11),
    "roll": (160, 2.4, 0.013),
    "wrist": (240, 5.0, 0.028),
    "hip": (3000, 150, 0.8),
    "knee": (2200, 85, 0.35),
    "ankle": (500, 15, 0.08),
}
LOADED = ("spine", "clavicle", "shoulder", "elbow", "wrist", "hip", "knee")  # these brace against a heavy load


@dataclass
class Item:
    """A piece of equipment. Its frame is the world's, turned by `rot`. Handles run along y."""

    name: str
    kind: str  # barbell, ezbar, latbar, handle, dumbbell, kettlebell, plate, bottle, fixed, sprung
    pos: np.ndarray
    rot: np.ndarray = field(default_factory=lambda: np.eye(3))
    mass: float = 0.0
    size: float = 0.225  # plate radius, or half the handle's length
    supports: list[tuple[np.ndarray, float]] = field(default_factory=list)  # (centre, half width) of drawn shelves
    on_floor: bool = False
    hooks: bool = False  # rests in the J-hooks of a rack
    axis: np.ndarray | None = None  # sprung only: a hand turns freely about this line
    give_hz: float = 7.0  # sprung only
    give_damping: float = 0.08
    cable: Cable | None = None

    @property
    def free(self) -> bool:
        return self.kind not in ("fixed", "sprung")


@dataclass
class Cable:
    pulley: np.ndarray
    mass: float
    attach: np.ndarray = field(default_factory=lambda: np.zeros(3))
    slack: float = 0.01


@dataclass
class Grasp:
    """One hand holding one item for a while. `pos` and `rot` place the hand in the item's frame.

    Side 2 is the upper back, which carries the bar in a squat.
    """

    side: int
    item: str
    start: float  # seconds
    stop: float
    pos: np.ndarray
    rot: np.ndarray
    turn_stiffness: float = 0.3  # how well a hand resists turning against the handle, 0 to 1
    give: float = 0.016  # time constant of the grip in seconds


@dataclass
class Scenery:
    """Things that are only drawn."""

    boxes: list[tuple[np.ndarray, np.ndarray, str]] = field(default_factory=list)  # centre, half size, colour
    tilted: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = field(default_factory=list)  # with rotation


def _v(values) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.ravel(values))


SKIN, SHIRT, SHORTS, SHOE = "0.86 0.66 0.52 1", "0.16 0.42 0.68 1", "0.17 0.18 0.23 1", "0.92 0.92 0.94 1"
STEEL, IRON, PAD = "0.72 0.74 0.78 1", "0.13 0.13 0.15 1", "0.24 0.25 0.29 1"


def _capsule(a, b, radius: float, mass: float, colour: str, name: str = "") -> str:
    label = f'name="{name}" ' if name else ""
    return (
        f'<geom {label}type="capsule" fromto="{_v(a)} {_v(b)}" size="{radius:.4g}" mass="{mass:.5g}" rgba="{colour}"/>'
    )


def _hinge(name: str, axis, pos=(0, 0, 0), extra: str = "") -> str:
    return f'<joint name="{name}" type="hinge" axis="{_v(axis)}" pos="{_v(pos)}" {extra}/>'


def _mirrored(axis, side: int) -> np.ndarray:
    """A rotation axis seen in a mirror flips in the mirror's plane."""
    return np.asarray(axis, float) * (np.array([-1, 1, -1]) if side else 1)


def _flip(pos, side: int) -> np.ndarray:
    return np.asarray(pos, float) * (np.array([1, -1, 1]) if side else 1)


def _quat(rot: np.ndarray) -> str:
    return _v(matrix_to_quat(np.asarray(rot)[None])[0])


def _arm(lifter: Lifter, side: int, zero: np.ndarray) -> str:
    b, s, m = lifter.body, SIDES[side], lifter.body.mass
    mirror = np.array([1, -1, 1.0])
    zero = zero if side == 0 else zero * mirror[:, None] * mirror[None, :]
    wear = _watch(lifter, side) if side == lifter.side else ""
    return f"""
    <body name="clavicle_{s}" pos="{_v(_flip(b.clavicle_origin, side))}">
      {_hinge(f"clavicle_{s}0", _mirrored([1, 0, 0], side))}{_hinge(f"clavicle_{s}1", _mirrored([0, 0, -1], side))}
      {_capsule([0, 0, 0], _flip([0, b.clavicle, 0], side), 0.045, 0.02 * m, SHIRT)}
      <body name="upper_{s}" pos="{_v(_flip([0, b.clavicle, 0], side))}" quat="{_quat(zero)}">
        {"".join(_hinge(f"shoulder_{s}{i}", _mirrored(a, side)) for i, a in enumerate(np.eye(3)[::-1]))}
        {_capsule([0, 0, 0], [b.upper_arm, 0, 0], 0.047, 0.028 * m, SHIRT if m > 80 else SKIN)}
        <body name="fore_{s}" pos="{b.upper_arm:.5g} 0 0">
          {_hinge(f"elbow_{s}", _mirrored([0, 0, -1], side))}
          {_capsule([0, 0, 0], [0.45 * b.forearm, 0, 0], 0.038, 0.009 * m, SKIN)}
          <body name="radius_{s}" pos="{0.45 * b.forearm:.5g} 0 0">
            {_hinge(f"roll_{s}", _mirrored([1, 0, 0], side))}
            {_capsule([0, 0, 0], [0.55 * b.forearm, 0, 0], 0.029, 0.007 * m, SKIN)}
            {wear}
            <body name="hand_{s}" pos="{0.55 * b.forearm:.5g} 0 0">
              {_hinge(f"wrist_{s}0", _mirrored([0, 0, 1], side))}{_hinge(f"wrist_{s}1", _mirrored([0, -1, 0], side))}
              <geom name="palm_{s}" type="box" pos="{b.hand:.4g} 0 0" size="{b.hand:.4g} 0.036 0.014" mass="{0.006 * m:.4g}" rgba="{SKIN}"/>
              <site name="grip_{s}" pos="{_v(b.grip)}"/>
            </body>
          </body>
        </body>
      </body>
    </body>"""


def _watch(lifter: Lifter, side: int) -> str:
    """The case on its strap. The site uses the watch's own axes, so on a right wrist +x points to the elbow."""
    b, strap = lifter.body, lifter.strap
    seat = rot_x(strap.roll) @ rot_y(strap.pitch) @ rot_z(strap.yaw)
    mirror = np.array([1, -1, 1.0])
    if side:
        seat = seat * mirror[:, None] * mirror[None, :]
    device = np.eye(3) if side == 0 else rot_z(np.pi)
    skin = 0.029
    at = np.array([0.55 * b.forearm - strap.proximal, 0, 0]) + seat @ np.array([0, 0, skin + 0.007])
    slide = strap.mass * (2 * np.pi * strap.slide_hz) ** 2
    slide_damping = 2 * strap.damping * strap.mass * 2 * np.pi * strap.slide_hz
    inertia = strap.mass * (0.049**2 + 0.044**2) / 12 + 1.5e-5  # with the strap
    turn = inertia * (2 * np.pi * strap.turn_hz) ** 2
    turn_damping = 2 * strap.damping * inertia * 2 * np.pi * strap.turn_hz
    joints = "".join(
        f'<joint name="strap_slide{i}" type="slide" axis="{_v(np.eye(3)[i])}" stiffness="{slide * k:.5g}" '
        f'damping="{slide_damping * np.sqrt(k):.5g}"/>'
        for i, k in enumerate((1.0, 1.0, 2.5))  # pressing into the skin is stiffer than sliding along it
    ) + "".join(
        f'<joint name="strap_turn{i}" type="hinge" axis="{_v(np.eye(3)[i])}" pos="0 0 -0.012" '
        f'stiffness="{turn * k:.5g}" damping="{turn_damping * np.sqrt(k):.5g}"/>'
        for i, k in enumerate((1.0, 1.6, 1.6))
    )
    diag = f"{inertia:.4g} {inertia:.4g} {inertia * 1.6:.4g}"
    return f"""
            <geom type="cylinder" fromto="{at[0] - 0.012:.5g} 0 0 {at[0] + 0.012:.5g} 0 0" size="0.0315" mass="0" rgba="0.95 0.45 0.1 1"/>
            <body name="watch" pos="{_v(at)}" quat="{_quat(seat)}">
              {joints}
              <inertial pos="0 0 0" mass="{strap.mass:.4g}" diaginertia="{diag}"/>
              <geom type="box" size="0.022 0.0245 0.007" mass="0" rgba="0.75 0.72 0.68 1"/>
              <geom type="box" pos="0 0 0.0066" size="0.019 0.0215 0.001" mass="0" rgba="0.02 0.02 0.03 1"/>
              <site name="watch" quat="{_quat(device)}" size="0.002"/>
            </body>"""


def _leg(lifter: Lifter, side: int) -> str:
    b, s, m = lifter.body, SIDES[side], lifter.body.mass
    toe = 0.115 * b.height
    return f"""
    <body name="thigh_{s}" pos="{_v(_flip([0, b.hip_width, 0], side))}">
      {_hinge(f"hip_{s}0", _mirrored([0, -1, 0], side))}{_hinge(f"hip_{s}1", _mirrored([1, 0, 0], side))}{_hinge(f"hip_{s}2", _mirrored([0, 0, 1], side))}
      {_capsule([0, 0, 0], [0, 0, -b.thigh], 0.068, 0.1 * m, SHORTS)}
      <body name="shank_{s}" pos="0 0 {-b.thigh:.5g}">
        {_hinge(f"knee_{s}", _mirrored([0, 1, 0], side))}
        {_capsule([0, 0, 0], [0, 0, -b.shank], 0.046, 0.0465 * m, SKIN)}
        <geom name="kneecap_{s}" type="sphere" size="0.05" mass="0.01" rgba="{SKIN}"/>
        <body name="foot_{s}" pos="0 0 {-b.shank:.5g}">
          {_hinge(f"ankle_{s}", _mirrored([0, -1, 0], side))}
          {_capsule([-0.03, 0, -b.foot + 0.03], [toe, 0, -b.foot + 0.03], 0.03, 0.0145 * m, SHOE, f"sole_{s}")}
          <site name="toe_{s}" pos="{toe:.4g} 0 {-b.foot + 0.03:.4g}"/>
        </body>
      </body>
    </body>"""


def _human(lifter: Lifter, zeros: tuple[np.ndarray, np.ndarray], on_back: str) -> str:
    b, m = lifter.body, lifter.body.mass
    w = b.clavicle
    neck = b.thorax + 0.05 * b.height
    return f"""
    <body name="guide" mocap="true" pos="0 0 1"/>
    <body name="pelvis" pos="0 0 1">
      <freejoint name="root"/>
      {_capsule([0, -b.hip_width, 0.02], [0, b.hip_width, 0.02], 0.085, 0.142 * m, SHORTS)}
      {_leg(lifter, 0)}{_leg(lifter, 1)}
      <body name="thorax" pos="0 0 {b.lumbar:.5g}">
        {_hinge("spine0", [0, 1, 0])}{_hinge("spine1", [1, 0, 0])}{_hinge("spine2", [0, 0, 1])}
        {_capsule([0, -0.045, 0.03], [0, 0.045, 0.03], 0.092, 0.139 * m, SHIRT)}
        {_capsule([0.01, -w * 0.5, b.thorax * 0.62], [0.01, w * 0.5, b.thorax * 0.62], 0.108, 0.176 * m, SHIRT)}
        {_capsule([0, 0, b.thorax], [0, 0, neck], 0.045, 0.01 * m, SKIN)}
        <geom type="ellipsoid" pos="0.01 0 {neck + 0.065 * b.height:.4g}" size="0.085 0.072 0.112" mass="{0.071 * m:.4g}" rgba="{SKIN}"/>
        {on_back}{_arm(lifter, 0, zeros[0])}{_arm(lifter, 1, zeros[1])}
      </body>
    </body>"""


def _item(item: Item) -> tuple[str, list[str], list[str]]:
    """The body, the names of its geoms that touch things, and extra world geoms (shelves)."""
    n, m = item.name, item.mass
    place = f'pos="{_v(item.pos)}" quat="{_quat(item.rot)}"'
    touching: list[str] = []
    if item.kind == "fixed":
        body = (
            f'<geom type="capsule" fromto="{_v(item.pos)} {_v(item.pos + [0, 0, 1e-3])}" size="0.001" rgba="0 0 0 0"/>'
        )
        return f"{body}<!--{n}-->", touching, []
    if item.kind == "sprung":
        # A springy anchor for one hand: it gives along x and z, and turns about the bar.
        load = 45.0  # kg per hand that the stated frequency refers to
        k = load * (2 * np.pi * item.give_hz) ** 2  # the 20 kg of bar and rack below keep this stable at 200 Hz
        c = 2 * item.give_damping * load * 2 * np.pi * item.give_hz
        body = f"""<body name="{n}" {place}>
          <joint name="{n}_x" type="slide" axis="1 0 0" stiffness="{2 * k:.5g}" damping="{1.4 * c:.5g}"/>
          <joint name="{n}_z" type="slide" axis="0 0 1" stiffness="{k:.5g}" damping="{c:.5g}"/>
          <joint name="{n}_turn" type="hinge" axis="{_v(item.axis)}" stiffness="1.5" damping="1.2"/>
          <inertial pos="0 0 0" mass="20" diaginertia="0.04 0.04 0.04"/></body>"""
        return body, touching, []

    parts = [f'<freejoint name="{n}"/>']
    if item.kind in ("barbell", "ezbar"):
        half = 1.1 if item.kind == "barbell" else 0.6
        bar = min(20.0, 0.6 * m) if item.kind == "barbell" else min(8.0, 0.6 * m)
        plates = max(m - bar, 0.2) / 2
        at = 0.71 if item.kind == "barbell" else 0.42
        parts += [
            f'<geom name="{n}_bar" type="capsule" fromto="0 {-half} 0 0 {half} 0" size="0.0145" mass="{bar:.4g}" rgba="{STEEL}"/>'
        ]
        touching.append(f"{n}_bar")
        for k, sign in enumerate((-1, 1)):
            parts.append(
                f'<geom name="{n}_plate{k}" type="cylinder" fromto="0 {sign * at} 0 0 {sign * (at + 0.03 + 0.0012 * plates)} 0" '
                f'size="{item.size:.4g}" mass="{plates:.4g}" rgba="{IRON}"/>'
            )
            touching.append(f"{n}_plate{k}")
    elif item.kind == "latbar":
        parts.append(
            f'<geom type="capsule" fromto="0 {-item.size} 0 0 {item.size} 0" size="0.013" mass="{m:.4g}" rgba="{STEEL}"/>'
        )
    elif item.kind == "handle":  # one end of a rope
        parts.append(f'<geom type="capsule" fromto="0 -0.05 0 0 0.05 0" size="0.016" mass="{m:.4g}" rgba="{IRON}"/>')
    elif item.kind == "dumbbell":
        # Two heads on a 12 cm handle. Heavier dumbbells are longer and thicker.
        radius = 0.035 + 0.0105 * m ** (1 / 2)
        length = 0.02 + 0.0085 * m ** (1 / 2)
        parts.append(
            f'<geom type="capsule" fromto="0 -0.06 0 0 0.06 0" size="0.0145" mass="{0.1 * m:.4g}" rgba="{STEEL}"/>'
        )
        for k, sign in enumerate((-1, 1)):
            parts.append(
                f'<geom name="{n}_head{k}" type="cylinder" fromto="0 {sign * 0.065} 0 0 {sign * (0.065 + 2 * length)} 0" '
                f'size="{radius:.4g}" mass="{0.45 * m:.4g}" rgba="{IRON}"/>'
            )
            touching.append(f"{n}_head{k}")
    elif item.kind == "kettlebell":
        radius = 0.055 * (m / 8) ** (1 / 3) + 0.02
        drop = radius + 0.045
        parts += [
            f'<geom type="capsule" fromto="0 -0.055 0 0 0.055 0" size="0.016" mass="{0.12 * m:.4g}" rgba="{STEEL}"/>',
            f'<geom name="{n}_ball" type="sphere" pos="{_v(drop * np.asarray([item.size, 0, -np.sqrt(1 - item.size**2)]))}" size="{radius:.4g}" mass="{0.88 * m:.4g}" rgba="{IRON}"/>',
        ]
        touching.append(f"{n}_ball")
    elif item.kind == "plate":
        parts.append(
            f'<geom name="{n}_disc" type="cylinder" fromto="0 -0.018 0 0 0.018 0" size="{item.size:.4g}" mass="{m:.4g}" rgba="{IRON}"/>'
        )
        touching.append(f"{n}_disc")
    elif item.kind == "bottle":
        parts.append(
            f'<geom name="{n}_body" type="capsule" fromto="0 -0.1 0 0 0.08 0" size="0.036" mass="{m:.4g}" rgba="0.2 0.6 0.85 1"/>'
        )
        touching.append(f"{n}_body")
    else:
        raise ValueError(item.kind)
    if item.cable:
        parts.append(f'<site name="{n}_ring" pos="{_v(item.cable.attach)}"/>')
    shelves = []
    for k, (centre, half) in enumerate(item.supports):
        shelves.append(
            f'<geom name="{n}_shelf{k}" type="box" pos="{_v([centre[0], centre[1], max(centre[2], 0.01) / 2])}" '
            f'size="{half:.4g} {half:.4g} {max(centre[2], 0.01) / 2:.4g}" rgba="0.35 0.36 0.4 1"/>'
        )
    return f'<body name="{n}" {place}>{"".join(parts)}</body>', touching, shelves


def _hooks(item: Item) -> list[str]:
    """J-hooks under a racked bar, with the bar resting in them."""
    out = []
    for k, y in enumerate((-0.52, 0.52)):
        centre = item.pos + np.array([0.0, y, -0.0145 - 0.012])
        out.append(
            f'<geom name="{item.name}_shelf{k}" type="box" pos="{_v(centre)}" size="0.045 0.02 0.012" rgba="0.8 0.25 0.15 1"/>'
        )
        post = np.array([item.pos[0] - 0.07, y, (item.pos[2] + 0.15) / 2])
        out.append(f'<geom type="box" pos="{_v(post)}" size="0.025 0.025 {post[2]:.4g}" rgba="0.28 0.3 0.34 1"/>')
    return out


JOINTS: list[tuple[str, str]] = [(f"spine{i}", "spine") for i in range(3)]
for _s in SIDES:
    JOINTS += [(f"clavicle_{_s}{i}", "clavicle") for i in range(2)]
    JOINTS += [(f"shoulder_{_s}{i}", "shoulder") for i in range(3)]
    JOINTS += [(f"elbow_{_s}", "elbow"), (f"roll_{_s}", "roll"), (f"wrist_{_s}0", "wrist"), (f"wrist_{_s}1", "wrist")]
    JOINTS += [(f"hip_{_s}{i}", "hip") for i in range(3)] + [(f"knee_{_s}", "knee"), (f"ankle_{_s}", "ankle")]


def build(
    lifter: Lifter,
    zeros: tuple[np.ndarray, np.ndarray],
    items: list[Item],
    grasps: list[Grasp],
    scenery: Scenery,
    effort: float = 1.0,
    feet_touch: bool = False,
    hands_touch: bool = False,
    knees_touch: bool = False,
    soft_give: float = 0.075,
    swing_damping: float = 0.0,
) -> mujoco.MjModel:
    """Compiles one episode's world. `effort` scales the muscle gains with the load."""
    effort = float(np.clip(effort, 0.8, 3.2))
    bodies, world, pairs, equalities, tendons, on_back = [], [], [], [], [], []
    held: dict[str, list[str]] = {}
    for index, g in enumerate(grasps):
        item = next(i for i in items if i.name == g.item)
        pos, rot = g.pos, g.rot
        if g.side == 2:
            on_back.append(f'<site name="back{index}" pos="{_v(-rot.T @ pos)}" quat="{_quat(rot.T)}" size="0.001"/>')
            held.setdefault(g.item, []).append(f'<site name="hold{index}" size="0.001"/>')
            equalities.append(
                f'<weld name="grasp{index}" site1="back{index}" site2="hold{index}" active="false" '
                f'solref="0.03 1" solimp="0.9 0.98 0.004" torquescale="0.2"/>'
            )
            continue
        held.setdefault(g.item, []).append(f'<site name="hold{index}" pos="{_v(pos)}" quat="{_quat(rot)}"/>')
        equalities.append(
            f'<weld name="grasp{index}" site1="hold{index}" site2="grip_{SIDES[g.side]}" active="false" '
            f'solref="{g.give:.4g} 1" solimp="0.95 0.99 0.002" torquescale="{g.turn_stiffness:.4g}"/>'
            f'<weld name="close{index}" site1="hold{index}" site2="grip_{SIDES[g.side]}" active="false" '
            f'solref="{CLOSING:.4g} 1" solimp="0.9 0.99 0.02" torquescale="{g.turn_stiffness:.4g}"/>'
        )
    for item in items:
        body, touching, shelves = _item(item)
        sites = "".join(held.get(item.name, []))
        if item.kind == "fixed":
            world.append(body + sites)
            continue
        if item.hooks:
            shelves = _hooks(item)
        # Things rest where they are through a weld that lets go when someone takes them and catches them again
        # when they come back. Shelves and hooks are only drawn: a contact cannot be switched off during a run,
        # and a dumbbell that catches on its own rack in the middle of a set ruins the set.
        if item.free:
            # Site to site, so that the weld acts at the item. Between bodies it acts at the world's origin, and
            # a metre of leverage makes the item swing about.
            world.append(f'<site name="{item.name}_spot" pos="{_v(item.pos)}" quat="{_quat(item.rot)}" size="0.001"/>')
            sites += f'<site name="{item.name}_middle" size="0.001"/>'
            equalities.append(
                f'<weld name="{item.name}_parked" site1="{item.name}_spot" site2="{item.name}_middle" solref="0.045 1" active="true"/>'
            )
        bodies.append(body.removesuffix("</body>") + sites + "</body>")
        world += shelves
        if item.on_floor:
            # Rubber on a platform: it gives a little and bounces a little.
            pairs += [
                f'<pair geom1="{t}" geom2="floor" solref="0.035 0.5" friction="1 1 0.01 0.001 0.001"/>'
                for t in touching
                if "_bar" not in t
            ]
        if item.cable:
            c, top = item.cable, 2.05
            base = np.array([c.pulley[0] + (0.25 if c.pulley[0] >= item.pos[0] else -0.25), c.pulley[1], 0.4])
            ring = item.pos + item.rot @ c.attach
            length = np.linalg.norm(ring - c.pulley) + np.linalg.norm(base + [0, 0, top - 0.4] - c.pulley)
            length += np.linalg.norm([0, 0, top - 0.4 - 0.25]) + c.slack
            world.append(
                f'<site name="{item.name}_pulley" pos="{_v(c.pulley)}"/><site name="{item.name}_top" pos="{base[0]:.4g} {base[1]:.4g} {top}"/>'
            )
            bodies.append(
                f'<body name="{item.name}_stack" pos="{_v(base)}"><joint name="{item.name}_stack" type="slide" axis="0 0 1" '
                f'limited="true" range="0 2.5" solreflimit="0.012 0.4" damping="{0.35 * c.mass:.4g}"/>'
                f'<geom type="box" size="0.11 0.09 0.2" mass="{c.mass:.4g}" rgba="{IRON}"/><site name="{item.name}_pin" pos="0 0 0.25"/></body>'
            )
            tendons.append(
                f'<spatial name="{item.name}_cable" limited="true" range="0 {length:.5g}" solreflimit="0.016 1" width="0.004" rgba="0.1 0.1 0.1 1">'
                f'<site site="{item.name}_ring"/><site site="{item.name}_pulley"/><site site="{item.name}_top"/><site site="{item.name}_pin"/></spatial>'
            )
    for s in SIDES:
        if feet_touch:
            pairs.append(f'<pair geom1="sole_{s}" geom2="floor" solref="0.02 1" friction="1 1 0.01 0.001 0.001"/>')
        if hands_touch:
            pairs.append(
                f'<pair geom1="palm_{s}" geom2="floor" solref="0.012 0.7" friction="1.1 1.1 0.02 0.001 0.001"/>'
            )
        if knees_touch:
            pairs.append(f'<pair geom1="kneecap_{s}" geom2="floor" solref="0.02 1" friction="1 1 0.01 0.001 0.001"/>')
    for centre, half, colour in scenery.boxes:
        world.append(f'<geom type="box" pos="{_v(centre)}" size="{_v(half)}" rgba="{colour}"/>')
    for centre, half, rot, colour in scenery.tilted:
        world.append(f'<geom type="box" pos="{_v(centre)}" size="{_v(half)}" quat="{_quat(rot)}" rgba="{colour}"/>')

    servos = []
    for joint, group in JOINTS:
        kp, kv, _ = GAINS[group]
        scale = effort if group in LOADED else 1.0
        servos.append(
            f'<position name="{joint}" joint="{joint}" kp="{kp * scale * lifter.stiffness:.5g}" '
            f'kv="{kv * scale * np.sqrt(lifter.stiffness):.5g}"/>'
        )

    xml = f"""<mujoco model="virtual-gym">
  <option timestep="{TIMESTEP}" integrator="implicitfast" iterations="12" ls_iterations="8" cone="pyramidal" tolerance="1e-7"/>
  <size memory="8M"/>
  <visual>
    <global offwidth="1400" offheight="1400"/><quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.42 0.42 0.42" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.93 0.95 0.97" rgb2="0.74 0.79 0.85" width="256" height="256"/>
    <texture name="mat" type="2d" builtin="checker" rgb1="0.62 0.64 0.67" rgb2="0.57 0.59 0.62" width="256" height="256"/>
    <material name="mat" texture="mat" texrepeat="12 12" reflectance="0.04"/>
  </asset>
  <default><joint armature="0.012" damping="0.4"/><geom contype="0" conaffinity="0"/><default class="strap"/></default>
  <worldbody>
    <light pos="2 2.5 4.5" dir="-0.4 -0.5 -1" diffuse="0.55 0.55 0.55" castshadow="true"/>
    <geom name="floor" type="plane" size="12 12 0.1" material="mat"/>
    {"".join(world)}
    {_human(lifter, zeros, "".join(on_back))}
    {"".join(bodies)}
  </worldbody>
  <tendon>{"".join(tendons)}</tendon>
  <contact>{"".join(pairs)}</contact>
  <equality>
    <weld name="guide_firm" body1="guide" body2="pelvis" active="true" solref="0.035 1" solimp="0.95 0.99 0.005"/>
    <weld name="guide_soft" body1="guide" body2="pelvis" active="false" solref="{soft_give:.4g} 1" solimp="0.7 0.95 0.03"/>
    {"".join(equalities)}
  </equality>
  <actuator>{"".join(servos)}</actuator>
  <sensor>
    <accelerometer name="accel" site="watch"/><gyro name="gyro" site="watch"/>
    <framequat name="attitude" objtype="site" objname="watch"/>
    <framepos name="grip_L" objtype="site" objname="grip_L"/><framepos name="grip_R" objtype="site" objname="grip_R"/>
  </sensor>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    for joint, group in JOINTS:
        model.dof_armature[model.joint(joint).dofadr[0]] = GAINS[group][2] * (effort if group in LOADED else 1.0)
    # The strap joints must not inherit the limbs' rotor inertia: it would weigh more than the watch.
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if name.startswith("strap_") or model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            size = 6 if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE else 1
            at = model.jnt_dofadr[i]
            model.dof_armature[at : at + size] = 0
            if name == "root":  # the pelvis turns with the flesh around it, or stiff hips make it chatter
                model.dof_armature[at + 3 : at + 6] = 0.012 * lifter.body.mass
                # Someone who hangs from a bar stops their own swing, share of critical at a body's 0.45 Hz.
                model.dof_damping[at : at + 3] = 2 * swing_damping * lifter.body.mass * 2 * np.pi * 0.45
    return model
