"""Vectorised body kinematics: turning "where the hands and hips should be" into joint angles.

World axes: x forward, y to the lifter's left, z up. Every arm is solved as a left arm. The right arm is the
left arm of the world mirrored in y, and `body.py` builds it with mirrored joints, so the same joint angles
give the mirrored movement.

Frames of the left arm: x runs from the shoulder to the hand, y toward the little finger and z out of the back
of the wrist. This is the watch's canonical frame. The elbow hinge is -z, so with no forearm roll the thumb
leads the curl, as in a hammer curl. Roll is positive for pronation and -90 degrees is a full palm-up grip.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from .anthropometry import Body

REF_RATE = 100.0  # Hz of the reference motion. The physics interpolates it to 200 Hz.
MIRROR = np.array([1.0, -1.0, 1.0])
UP = np.array([0.0, 0.0, 1.0])


# MARK: Rotations as [..., 3, 3] matrices


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _axis_rotation(angle: np.ndarray | float, axis: int) -> np.ndarray:
    angle = np.asarray(angle, float)
    c, s = np.cos(angle), np.sin(angle)
    r = np.zeros((*angle.shape, 3, 3))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    r[..., axis, axis] = 1
    r[..., i, i] = r[..., j, j] = c
    r[..., i, j], r[..., j, i] = -s, s
    return r


def rot_x(angle: np.ndarray | float) -> np.ndarray:
    return _axis_rotation(angle, 0)


def rot_y(angle: np.ndarray | float) -> np.ndarray:
    return _axis_rotation(angle, 1)


def rot_z(angle: np.ndarray | float) -> np.ndarray:
    return _axis_rotation(angle, 2)


def transpose(r: np.ndarray) -> np.ndarray:
    return np.swapaxes(r, -1, -2)


def apply(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", r, np.asarray(v, float))


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(axis=-1, keepdims=True)


def frame_xy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The rotation whose x column is `x` and whose y column is as near `y` as it can be."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    x = unit(x)
    y = unit(y - dot(x, y) * x)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def matrix_to_quat(r: np.ndarray) -> np.ndarray:
    """`[..., 4]` in MuJoCo's w, x, y, z order."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat()
    return np.roll(q, 1, axis=1).reshape(*r.shape[:-2], 4)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def slerp(r0: np.ndarray, r1: np.ndarray, s: np.ndarray) -> np.ndarray:
    """`[T, 3, 3]` rotations that are `r0` where `s` is 0 and `r1` where it is 1."""
    from scipy.spatial.transform import Rotation

    a = Rotation.from_matrix(r0)
    delta = (a.inv() * Rotation.from_matrix(r1)).as_rotvec()
    return (a * Rotation.from_rotvec(np.asarray(s)[:, None] * delta)).as_matrix()


def mirror_matrix(r: np.ndarray) -> np.ndarray:
    return r * MIRROR[:, None] * MIRROR[None, :]


# MARK: Motion


@dataclass
class Motion:
    """Reference angles of the whole body for T steps. Arms and legs are `[T, 2, ...]`, left then right."""

    root_pos: np.ndarray  # [T, 3] middle of the hips in the world
    root_rot: np.ndarray  # [T, 3, 3]
    spine: np.ndarray  # [T, 3] bend forward, bend sideways, twist
    clavicle: np.ndarray  # [T, 2, 2] shoulder up, shoulder forward
    shoulder: np.ndarray  # [T, 2, 3, 3] upper arm in the clavicle's frame, as a left arm
    elbow: np.ndarray  # [T, 2]
    roll: np.ndarray  # [T, 2] pronation
    deviation: np.ndarray  # [T, 2]
    extension: np.ndarray  # [T, 2]
    hip: np.ndarray  # [T, 2, 3] flexion, abduction, rotation
    knee: np.ndarray  # [T, 2]
    ankle: np.ndarray  # [T, 2]

    def __len__(self) -> int:
        return len(self.root_pos)

    def at(self, index: int) -> Motion:
        """One pose, kept as a motion of length 1."""
        index = index % len(self)
        return Motion(**{f.name: getattr(self, f.name)[index : index + 1].copy() for f in fields(self)})

    def held(self, n: int) -> Motion:
        """A single pose repeated `n` times."""
        return Motion(**{f.name: np.repeat(getattr(self, f.name)[:1], n, axis=0) for f in fields(self)})

    @staticmethod
    def concat(parts: list[Motion]) -> Motion:
        return Motion(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Motion)})


def blend(a: Motion, b: Motion, s: np.ndarray, arms: np.ndarray | None = None) -> Motion:
    """Moves from pose `a` to pose `b` as `s` goes from 0 to 1. `arms` gives the arms a timing of their own."""
    arms = s if arms is None else arms

    def mix(name: str, w: np.ndarray) -> np.ndarray:
        x, y = getattr(a, name)[:1], getattr(b, name)[:1]
        return x + w.reshape(-1, *[1] * (x.ndim - 1)) * (y - x)

    shoulder = np.stack([slerp(a.shoulder[0, k], b.shoulder[0, k], arms) for k in range(2)], axis=1)
    return Motion(
        root_pos=mix("root_pos", s),
        root_rot=slerp(a.root_rot[0], b.root_rot[0], s),
        spine=mix("spine", s),
        clavicle=mix("clavicle", arms),
        shoulder=shoulder,
        **{name: mix(name, arms) for name in ("elbow", "roll", "deviation", "extension")},
        **{name: mix(name, s) for name in ("hip", "knee", "ankle")},
    )


# MARK: Forward kinematics of the trunk


@dataclass
class Trunk:
    """Where the trunk puts the shoulders and hips."""

    root_pos: np.ndarray
    root_rot: np.ndarray
    spine: np.ndarray
    clavicle: np.ndarray
    thorax_rot: np.ndarray
    thorax_pos: np.ndarray
    clavicle_rot: np.ndarray  # [T, 2, 3, 3], the right one mirrored into a left one
    shoulder_pos: np.ndarray  # [T, 2, 3] in the world


def spine_rotation(spine: np.ndarray) -> np.ndarray:
    return rot_y(spine[..., 0]) @ rot_x(spine[..., 1]) @ rot_z(spine[..., 2])


def clavicle_rotation(clavicle: np.ndarray) -> np.ndarray:
    return rot_x(clavicle[..., 0]) @ rot_z(-clavicle[..., 1])


def trunk(body: Body, root_pos: np.ndarray, root_rot: np.ndarray, spine=None, clavicle=None) -> Trunk:
    moving = [
        np.asarray(v)
        for v, still in ((root_pos, 1), (root_rot, 2), (spine, 1), (clavicle, 2))
        if v is not None and np.ndim(v) > still
    ]
    n = max((len(v) for v in moving), default=1)
    root_pos = np.broadcast_to(np.asarray(root_pos, float), (n, 3)).copy()
    root_rot = np.broadcast_to(np.asarray(root_rot, float), (n, 3, 3)).copy()
    spine = np.broadcast_to(np.zeros(3) if spine is None else np.asarray(spine, float), (n, 3)).copy()
    clavicle = np.zeros((2, 2)) if clavicle is None else np.asarray(clavicle, float)
    if clavicle.ndim == 2 and clavicle.shape == (n, 2) and n != 2:  # the same for both sides
        clavicle = np.stack([clavicle, clavicle], axis=1)
    clavicle = np.broadcast_to(clavicle, (n, 2, 2)).copy()
    thorax_rot = root_rot @ spine_rotation(spine)
    thorax_pos = root_pos + apply(root_rot, np.array([0, 0, body.lumbar]))
    clavicle_rot, shoulder_pos = np.empty((n, 2, 3, 3)), np.empty((n, 2, 3))
    for side in range(2):
        r = thorax_rot if side == 0 else mirror_matrix(thorax_rot)
        turned = r @ clavicle_rotation(clavicle[:, side])
        clavicle_rot[:, side] = turned
        offset = apply(r, body.clavicle_origin) + apply(turned, np.array([0, body.clavicle, 0]))
        shoulder_pos[:, side] = thorax_pos + (offset if side == 0 else offset * MIRROR)
    return Trunk(root_pos, root_rot, spine, clavicle, thorax_rot, thorax_pos, clavicle_rot, shoulder_pos)


def shoulder_offset(body: Body, root_rot: np.ndarray, spine=None, clavicle=None) -> np.ndarray:
    """From the hips to the midpoint between the shoulders, in the world."""
    t = trunk(body, np.zeros(3), root_rot, spine, clavicle)
    return t.shoulder_pos.mean(axis=1)


# MARK: Arms


@dataclass
class Arm:
    """Joint angles of one arm over time, in the left arm's convention."""

    shoulder: np.ndarray
    elbow: np.ndarray
    roll: np.ndarray
    deviation: np.ndarray
    extension: np.ndarray


def _decompose_hand(forearm: np.ndarray, hand: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = transpose(forearm) @ hand
    deviation = -np.arcsin(np.clip(m[..., 0, 1], -1, 1))
    roll = np.arctan2(m[..., 2, 1], m[..., 1, 1])
    extension = -np.arctan2(m[..., 0, 2], m[..., 0, 0])
    return np.unwrap(roll), deviation, extension


def _elbow(body: Body, shoulder: np.ndarray, wrist: np.ndarray, hint: np.ndarray):
    """Two-segment inverse kinematics. The elbow lies off the shoulder-wrist line on the side of `hint`."""
    a, b = body.upper_arm, body.forearm
    d = wrist - shoulder
    direction = unit(d)
    length = np.clip(np.linalg.norm(d, axis=-1, keepdims=True), abs(a - b) + 0.02, (a + b) * 0.9995)
    hint = np.broadcast_to(hint, d.shape)
    aside = unit(hint - dot(hint, direction) * direction)
    cosine = np.clip((a * a + length**2 - b * b) / (2 * a * length), -1, 1)
    upper = cosine * direction + np.sqrt(1 - cosine**2) * aside
    fore = (length * direction - a * upper) / b
    flexion = np.arccos(np.clip(dot(upper, fore)[..., 0], -1, 1))
    z = np.cross(direction, aside)
    upper_rot = np.stack([upper, np.cross(z, upper), z], axis=-1)
    return upper_rot, flexion, upper_rot @ rot_z(-flexion)


def arm_to_hand(body: Body, t: Trunk, side: int, wrist: np.ndarray, hand: np.ndarray, hint: np.ndarray) -> Arm:
    """The arm that puts the wrist joint at `wrist` with the hand turned as `hand`, all in the world."""
    shoulder, wrist, hand, hint = _mirror_inputs(t, side, wrist, hand, hint)
    upper_rot, flexion, forearm = _elbow(body, shoulder, wrist, hint)
    roll, deviation, extension = _decompose_hand(forearm, np.broadcast_to(hand, forearm.shape))
    return Arm(transpose(t.clavicle_rot[:, side]) @ upper_rot, flexion, roll, deviation, extension)


def arm_to_grip(
    body: Body, t: Trunk, side: int, grip: np.ndarray, axis: np.ndarray, hint: np.ndarray, extension: float
) -> Arm:
    """The arm that holds a round handle at `grip`. `axis` runs along the handle toward the little finger.

    The hand may turn about the handle, so it settles where the wrist is bent back by `extension`.
    """
    shoulder, grip, axis, hint = _mirror_inputs(t, side, grip, axis, hint)
    axis = np.broadcast_to(unit(axis), grip.shape)
    fore = _elbow(body, shoulder, grip, hint)[2][..., 0]
    for _ in range(8):
        square = unit(fore - dot(fore, axis) * axis)
        hand = np.stack([square, axis, np.cross(square, axis)], axis=-1) @ rot_y(-np.asarray(extension, float))
        wrist = grip - apply(hand, body.grip)
        upper_rot, flexion, forearm = _elbow(body, shoulder, wrist, hint)
        fore = unit(fore + forearm[..., 0])  # averaging keeps a sharply bent arm from flipping back and forth
    roll, deviation, bent = _decompose_hand(forearm, hand)
    return Arm(transpose(t.clavicle_rot[:, side]) @ upper_rot, flexion, roll, deviation, bent)


def arm_to_point(
    body: Body, t: Trunk, side: int, grip: np.ndarray, hint: np.ndarray, roll, extension=0.0, deviation=0.0
) -> Arm:
    """The arm that brings the middle of the fist to `grip` with a given forearm roll, as with a rope or a bottle."""
    shoulder, grip, hint = _mirror_inputs(t, side, grip, hint)
    n = len(shoulder)
    roll, extension, deviation = (
        np.broadcast_to(np.asarray(v, float), (n,)).copy() for v in (roll, extension, deviation)
    )
    turned = rot_x(roll) @ rot_z(deviation) @ rot_y(-extension)
    offset = apply(turned, body.grip)
    wrist = grip - body.hand * unit(grip - shoulder)
    for _ in range(10):
        upper_rot, flexion, forearm = _elbow(body, shoulder, wrist, hint)
        wrist = 0.5 * wrist + 0.5 * (grip - apply(forearm, offset))
    return Arm(transpose(t.clavicle_rot[:, side]) @ upper_rot, flexion, roll, deviation, extension)


def _mirror_inputs(t: Trunk, side: int, *values: np.ndarray) -> list[np.ndarray]:
    n = len(t.root_pos)
    out = [t.shoulder_pos[:, side]]
    for v in values:
        v = np.asarray(v, float)
        out.append(np.broadcast_to(v, (n, *v.shape[-2:])) if v.shape[-2:] == (3, 3) else np.broadcast_to(v, (n, 3)))
    if side == 0:
        return out
    return [mirror_matrix(v) if v.shape[-2:] == (3, 3) and v.ndim == 3 else v * MIRROR for v in out]


def hand_pose(body: Body, t: Trunk, side: int, arm: Arm) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward kinematics: the wrist, the middle of the grip and the hand's rotation, in the world.

    The rotation of a right hand is given in its own right-handed frame, whose y points to the thumb.
    """
    upper = t.clavicle_rot[:, side] @ arm.shoulder
    fore = upper @ rot_z(-arm.elbow)
    hand = fore @ rot_x(arm.roll) @ rot_z(arm.deviation) @ rot_y(-arm.extension)
    shoulder = t.shoulder_pos[:, side] * (MIRROR if side else 1)
    wrist = shoulder + body.upper_arm * upper[..., 0] + body.forearm * fore[..., 0]
    grip = wrist + apply(hand, body.grip)
    if side:
        return wrist * MIRROR, grip * MIRROR, mirror_matrix(hand)
    return wrist, grip, hand


# MARK: Legs


def legs_to_feet(
    body: Body,
    root_pos: np.ndarray,
    root_rot: np.ndarray,
    ankles: np.ndarray,
    knee_out: float = 0.25,
    knee_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hip, knee and ankle angles that keep the ankles at `ankles`, `[T, 2, 3]` or `[2, 3]`, with flat feet."""
    n = len(root_pos)
    ankles = np.broadcast_to(ankles, (n, 2, 3))
    hip, knee, ankle = np.empty((n, 2, 3)), np.empty((n, 2)), np.empty((n, 2))
    a, b = body.thigh, body.shank
    for side in range(2):
        r = root_rot if side == 0 else mirror_matrix(root_rot)
        flip = MIRROR if side else np.ones(3)
        joint = root_pos * flip + apply(r, np.array([0, body.hip_width, 0]))
        d = ankles[:, side] * flip - joint
        direction = unit(d)
        length = np.clip(np.linalg.norm(d, axis=-1, keepdims=True), 0.12, (a + b) * 0.9995)
        hint = np.array([1.0, knee_out, 0.05]) if knee_hint is None else knee_hint
        aside = unit(hint - dot(np.broadcast_to(hint, d.shape), direction) * direction)
        cosine = np.clip((a * a + length**2 - b * b) / (2 * a * length), -1, 1)
        thigh = cosine * direction + np.sqrt(1 - cosine**2) * aside
        shank = (length * direction - a * thigh) / b
        y = unit(np.cross(aside, direction))
        thigh_rot = np.stack([np.cross(y, -thigh), y, -thigh], axis=-1)
        bend = np.arccos(np.clip(dot(thigh, shank)[:, 0], -1, 1))
        m = transpose(r) @ thigh_rot
        hip[:, side] = np.stack(
            [
                -np.unwrap(np.arctan2(m[:, 0, 2], m[:, 2, 2])),
                -np.arcsin(np.clip(m[:, 1, 2], -1, 1)),
                np.unwrap(np.arctan2(m[:, 1, 0], m[:, 1, 1])),
            ],
            axis=1,
        )
        knee[:, side] = bend
        up = apply(transpose(thigh_rot @ rot_y(bend)), UP)
        ankle[:, side] = np.clip(-np.arctan2(up[:, 0], up[:, 2]), -1.0, 0.8)
    return hip, knee, ankle


def compose(t: Trunk, arms: tuple[Arm, Arm], legs: tuple[np.ndarray, np.ndarray, np.ndarray]) -> Motion:
    left, right = arms
    return Motion(
        root_pos=t.root_pos,
        root_rot=t.root_rot,
        spine=t.spine,
        clavicle=t.clavicle,
        **{name: np.stack([getattr(left, name), getattr(right, name)], axis=1) for name in Arm.__dataclass_fields__},
        hip=legs[0],
        knee=legs[1],
        ankle=legs[2],
    )


# MARK: Shoulder hinges


def _hemisphere(n: int = 160) -> np.ndarray:
    k = np.arange(n)
    z = 1 - (k + 0.5) / n
    angle = k * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(angle), r * np.sin(angle), z], axis=1)


HEMISPHERE = _hemisphere()


def shoulder_hinges(shoulder: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Splits a shoulder's rotation over time into three hinges that never lock up.

    Three hinges lock when the upper arm lines up with the first one. An arm goes nearly everywhere, but not in
    one episode, so the first hinge is laid along the line that this episode stays furthest away from.

    Returns:
        The upper arm's rotation at zero angles, `[T, 3]` angles about its z, y and x axes, and the smallest
        angle in radians between the upper arm and the first hinge.
    """
    path = shoulder[::5, :, 0]
    closest = np.abs(path @ HEMISPHERE.T).max(axis=0)
    axis = HEMISPHERE[closest.argmin()]
    x = unit(np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0]))
    zero = np.stack([x, np.cross(axis, x), axis], axis=-1)
    m = zero.T @ shoulder
    angles = np.stack(
        [
            np.unwrap(np.arctan2(m[:, 1, 0], m[:, 0, 0])),
            -np.arcsin(np.clip(m[:, 2, 0], -1, 1)),
            np.unwrap(np.arctan2(m[:, 2, 1], m[:, 2, 2])),
        ],
        axis=1,
    )
    return zero, angles, float(np.arccos(closest.min()))
