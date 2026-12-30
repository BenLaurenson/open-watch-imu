"""Rows, pulldowns, squats, hinges and swings."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .kinematics import Motion, apply, compose, rot_y, rot_z, shoulder_offset, trunk
from .lifts_press import PINKY_OUT, _reach
from .rig import (
    SEATED_KNEES,
    D,
    Draw,
    Recipe,
    Shape,
    by_elbow,
    feet_at,
    grip_both,
    legs,
    lerp,
    point_both,
    seated,
    standing,
    swing,
)
from .tempo import Reps, Tempo

# MARK: Pulls


def lat_pulldown(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"wide": 0.6, "medium": 0.2, "underhand": 0.1, "neutral": 0.1})
    width = (
        b.clavicle
        * {"wide": d(1.5, 2.2), "medium": d(1.05, 1.4), "underhand": d(0.8, 1.1), "neutral": d(0.3, 0.8)}[variant]
    )
    axis = {"underhand": -PINKY_OUT, "neutral": np.array([1.0, 0, 0])}.get(variant, PINKY_OUT)
    lean_low, lean_high = d(2, 12) * D, d(8, 26) * D
    front, bottom, ahead = d(0.14, 0.24), d(-0.05, 0.12), d(0.04, 0.2)
    lock, ext = d(0.97, 0.997), d(-8, 14) * D
    hint = {"underhand": (0.4, 0.45, -1.0), "neutral": (0.4, 0.5, -1.0)}.get(variant, (d(0.1, 0.75), 1.0, -0.9))

    def motion(r: Reps, shift=(0.0, 0.0, 0.0)) -> Motion:
        s = 1 - by_elbow(1 - r.progress.mean(axis=1))
        shrug = np.stack([0.42 * (1 - s) - 0.08, 0 * s], axis=1)
        t = seated(b, -lerp(lean_low, lean_high, s) - 0.05 * r.tired * s, clavicle=shrug)
        middle = t.shoulder_pos.mean(axis=1)
        lateral = width - np.abs(t.shoulder_pos[:, 0, 1])
        high = np.sqrt(np.maximum((lock * _reach(b)) ** 2 - lateral**2 - ahead**2, 0.05))
        path = (
            middle
            + np.stack([ahead + (front - ahead) * s, 0 * s, high + (bottom - high) * s], axis=1)
            + np.asarray(shift)
        )
        arms = grip_both(b, t, lambda k: path + [0, width, 0], axis, hint, ext)
        return compose(t, arms, legs(b, t, recipe.feet, hint=SEATED_KNEES))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.6, 1.4), (0.9, 2.3), (0.0, 0.4), (0.0, 0.6), sticking=0.8),
        "cable",
        load=float(np.clip(b.mass * 0.6 * d.lifter.strength, 15, 110)),
        wander=0.9,
        feet=feet_at(b, 0.42, 0.16),
        posture="seat",
        options={
            "pulley": (0.12, 0.0, 2.45),
            "grab_shift": (0.0, 0.0, d(0.05, 0.16)),
            "handles": "latbar",
            "width": width,
        },
    )
    recipe.effort = 1 + recipe.load / 35
    return recipe


def bent_over_row(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"overhand": 0.7, "pendlay": 0.15, "underhand": 0.15})
    hinge = {"pendlay": d(66, 84), "underhand": d(35, 60)}.get(variant, d(38, 72)) * D
    width = b.clavicle * d(1.05, 1.75)
    touch, ahead, cheat, lock = d(0.24, 0.40), d(-0.03, 0.06), d(1, 11) * D, d(0.98, 0.998)
    axis = -PINKY_OUT if variant == "underhand" else PINKY_OUT
    ext, elbows = d(-10, 12) * D, d(0.05, 0.25) if variant == "underhand" else d(0.3, 0.9)

    def motion(r: Reps, shift=(0.0, 0.0, 0.0)) -> Motion:
        s = 1 - by_elbow(1 - r.progress.mean(axis=1))
        squeeze = np.stack([-0.05 * s, 0.14 - 0.34 * s], axis=1)
        t = standing(b, hinge - cheat * (0.4 + 0.8 * r.tired) * s, 0.05, spine=np.array([0.03, 0, 0]), clavicle=squeeze)
        middle, front, along = t.shoulder_pos.mean(axis=1), t.thorax_rot[:, :, 0], t.thorax_rot[:, :, 2]
        lateral = width - np.abs(t.shoulder_pos[:, 0, 1])
        low = middle + np.stack([ahead + 0 * s, 0 * s, -np.sqrt((lock * _reach(b)) ** 2 - lateral**2)], axis=1)
        high = middle - along * touch + front * (b.chest + 0.03)
        path = low + (high - low) * s[:, None] + np.asarray(shift)
        arms = grip_both(b, t, lambda k: path + [0, width, 0], axis, (-0.55, elbows, 0.8), ext)
        return compose(t, arms, legs(b, t, recipe.feet))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.45, 1.2), (0.6, 1.7), (0.1, 1.0) if variant == "pendlay" else (0.0, 0.3), (0.0, 0.4), sticking=0.8),
        "floorbar",
        load=float(np.clip(b.mass * 0.55 * d.lifter.strength, 20, 120)),
        wander=0.8,
        feet=feet_at(b, 0, d(0.12, 0.2)),
    )
    recipe.effort = 1 + recipe.load / 35
    return recipe


def single_arm_row(d: Draw, slug: str) -> Recipe:
    b, side_on = d.lifter.body, d.lifter.side
    variant = d.pick({"on-bench": 0.7, "braced": 0.3})
    hinge = (d(66, 88) if variant == "on-bench" else d(40, 62)) * D
    pull_back, pull_up, out = d(0.14, 0.34), d(0.30, 0.42), d(-0.02, 0.10)
    roll_low, roll_high, twist, lock = d(-15, 45), d(-20, 20), d(2, 16) * D, d(0.975, 0.998)
    ext, elbows = d(-10, 10) * D, d(0.05, 0.45)

    def motion(r: Reps) -> Motion:
        s = 1 - by_elbow(1 - r.progress[:, side_on])
        sign = 1 if side_on == 0 else -1
        squeeze = np.zeros((len(r), 2, 2))
        squeeze[:, side_on, 1] = 0.18 - 0.38 * s
        spine = np.stack([0 * s + 0.03, 0 * s, -sign * twist * (0.35 - s)], axis=1)
        t = standing(b, np.full(len(r), hinge), 0.08, spine=spine, clavicle=squeeze)
        reach = lock * _reach(b)

        def target(side: int) -> np.ndarray:
            shoulder = t.shoulder_pos[:, side] * (np.array([1, -1, 1]) if side else 1)
            low = shoulder + np.array([0.02, 0.0, -np.sqrt(reach**2 - 0.02**2)])
            high = shoulder + np.array([-pull_back, out, -reach + pull_up])
            return low + (high - low) * s[:, None]

        arms = list(point_both(b, t, target, (-0.6, elbows, 0.75), lerp(roll_low, roll_high, s) * D, ext))
        brace = Shape((0.12, 0.08, -1), (1, -0.2, 0), 10, 70, extension=55)
        arms[1 - side_on] = swing(t, 1 - side_on, brace, brace, s, in_world=True)
        return compose(t, tuple(arms), legs(b, t, recipe.feet))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.45, 1.2), (0.6, 1.8), (0.0, 0.4), (0.0, 0.4), sticking=0.8),
        "dumbbells",
        load=float(np.clip(b.mass * 0.26 * d.lifter.strength, 6, 55)),
        wander=1.0,
        hands=(side_on,),
        feet=feet_at(b, 0, d(0.12, 0.2)),
    )
    recipe.effort = 1 + recipe.load / 18
    return recipe


def seated_row(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"close": 0.7, "wide": 0.3})
    width = d(0.04, 0.07) if variant == "close" else b.clavicle * d(1.1, 1.6)
    rock, upright_lean = d(3, 24) * D, d(-10, 4) * D
    low, high, near, lock = d(0.12, 0.28), d(0.30, 0.42), d(0.08, 0.17), d(0.97, 0.997)
    axis = (0.0, d(-0.1, 0.35), -1.0) if variant == "close" else (0.0, 1.0, d(-0.3, 0.1))
    ext, elbows = d(-8, 12) * D, d(0.15, 0.5) if variant == "close" else d(0.6, 1.2)

    def motion(r: Reps, shift=(0.0, 0.0, 0.0)) -> Motion:
        s = 1 - by_elbow(1 - r.progress.mean(axis=1))
        squeeze = np.stack([-0.05 * s, 0.24 - 0.46 * s], axis=1)
        t = seated(b, rock * (1 - s) + upright_lean, seat=0.36, clavicle=squeeze)
        middle = t.shoulder_pos.mean(axis=1)
        lateral = np.abs(width - np.abs(t.shoulder_pos[:, 0, 1]))
        far = np.sqrt((lock * _reach(b)) ** 2 - lateral**2 - low**2)
        path = (
            middle
            + np.stack([far + (near + b.chest * 0.6 - far) * s, 0 * s, -low - (high - low) * s], axis=1)
            + np.asarray(shift)
        )
        arms = grip_both(b, t, lambda k: path + [0, width, 0], axis, (-0.6, elbows, -0.8), ext)
        return compose(t, arms, legs(b, t, recipe.feet, hint=(0.2, 0.2, 1.0)))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.5, 1.3), (0.7, 2.0), (0.0, 0.4), (0.0, 0.6), sticking=0.8),
        "cable",
        load=float(np.clip(b.mass * 0.6 * d.lifter.strength, 15, 110)),
        wander=0.9,
        feet=feet_at(b, 0.68, 0.16),
        posture="seat",
        options={
            "pulley": (1.55, 0.0, d(0.45, 0.8)),
            "grab_shift": (d(0.05, 0.12), 0.0, 0.0),
            "handles": "latbar",
            "width": width,
            "small": variant == "close",
        },
    )
    recipe.effort = 1 + recipe.load / 35
    return recipe


def face_pull(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"rotate-back": 0.6, "flat": 0.4})
    lean, start_height, end_height = (
        d(-8, 5) * D,
        d(0.0, 0.2),
        d(0.14, 0.32) if variant == "rotate-back" else d(0.02, 0.14),
    )
    near, apart, lock = d(0.08, 0.24), d(-0.02, 0.12), d(0.96, 0.995)
    ext, roll_start, roll_end = (
        d(-5, 18) * D,
        d(-85, 5) * D,
        (d(-70, -5) if variant == "rotate-back" else d(-35, 25)) * D,
    )

    def motion(r: Reps) -> Motion:
        squeeze = np.stack([0.05 + 0.08 * r.progress, 0.2 - 0.42 * r.progress], axis=2)
        s_all = np.clip(r.progress.mean(axis=1), 0, 1.02)
        t = standing(b, lean - 0.03 * s_all, x=-0.05, clavicle=squeeze)

        def target(side: int) -> np.ndarray:
            s = 1 - by_elbow(1 - r.progress[:, side])
            shoulder = t.shoulder_pos[:, side] * (np.array([1, -1, 1]) if side else 1)
            far = np.sqrt((lock * _reach(b)) ** 2 - (shoulder[:, 1] - 0.05) ** 2 - start_height**2)
            y = lerp(0.05, b.clavicle + apart, s**0.9)
            place = np.stack(
                [shoulder[:, 0] + far + (near - far) * s, y, shoulder[:, 2] + lerp(start_height, end_height, s)], axis=1
            )
            return place

        arms = point_both(
            b, t, target, (0.0, 1.0, 0.05 if variant == "flat" else -0.15), lerp(roll_start, roll_end, s_all), ext
        )
        return compose(t, arms, legs(b, t, recipe.feet))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.5, 1.2), (0.7, 1.8), (0.0, 0.3), (0.0, 0.7), sticking=0.8),
        "cable",
        load=float(np.clip(b.mass * 0.1 * d.lifter.strength, 3, 18)),
        wander=1.1,
        feet=feet_at(b, -0.05, d(0.1, 0.18)),
        options={
            "pulley": (1.5, 0.0, b.height * 0.92 + d(-0.1, 0.25)),
            "grab_shift": (0.08, 0.0, 0.0),
            "handles": "rope",
        },
    )
    recipe.effort = 1 + recipe.load / 10
    return recipe


def shrug(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"front": 0.85, "leaning": 0.15})
    width = b.clavicle * d(1.05, 1.5)
    rise, roll_back = d(0.24, 0.44), d(-0.15, 0.1)
    pitch, ahead, lock, ext = (
        (d(0, 6) if variant == "front" else d(10, 20)) * D,
        d(0.06, 0.13),
        d(0.992, 0.9985),
        d(-8, 8) * D,
    )
    bend = d(0.0, 0.015)

    def motion(r: Reps, shift=(0.0, 0.0, 0.0)) -> Motion:
        s = r.progress.mean(axis=1)
        up = np.stack([-0.07 + rise * s, roll_back * s], axis=1)
        t = standing(b, pitch + 0.02 * r.tired * s, clavicle=up)
        middle = t.shoulder_pos.mean(axis=1)
        lateral = width - np.abs(t.shoulder_pos[:, 0, 1])
        z = -np.sqrt((lock * _reach(b)) ** 2 - lateral**2 - ahead**2) + bend * s
        path = middle + np.stack([ahead + 0 * s, 0 * s, z], axis=1) + np.asarray(shift)
        arms = grip_both(b, t, lambda k: path + [0, width, 0], PINKY_OUT, (-0.8, 0.5, 0.0), ext)
        return compose(t, arms, legs(b, t, recipe.feet))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.35, 0.9), (0.4, 1.2), (0.0, 0.3), (0.1, 0.9), sticking=0.8),
        "rack",
        load=float(np.clip(b.mass * 0.95 * d.lifter.strength, 30, 180)),
        wander=0.7,
        feet=feet_at(b, 0, d(0.1, 0.18)),
    )
    recipe.effort = 1 + recipe.load / 45
    return recipe


# MARK: Legs


def _squat_path(
    b, s: np.ndarray, depth: float, back: float, lean_low: float, lean_high: float
) -> tuple[np.ndarray, ...]:
    """Pitch, how far the hips drop, and how far they move back, from the bottom (0) to standing (1)."""
    deep = np.clip(1 - s, 0, 1.05)
    drop = 0.012 + deep * (b.standing - depth)
    # The chest comes forward fastest in the middle of the way.
    pitch = lean_high + (lean_low - lean_high) * np.sin(np.pi / 2 * np.clip(deep, 0, 1)) ** 1.2
    return pitch, drop, 0.24 * np.sin(np.maximum(pitch, 0)) - back * deep


def back_squat(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"high-bar": 0.6, "low-bar": 0.4})
    low_bar = variant == "low-bar"
    depth = b.shank + b.foot + d(-0.08, 0.10)
    back, lean_low, lean_high = d(0.10, 0.22), (d(36, 54) if low_bar else d(22, 42)) * D, d(3, 12) * D
    width, behind, height = b.clavicle * d(1.45, 2.2), d(0.075, 0.11), d(-0.09, -0.04) if low_bar else d(-0.02, 0.04)
    ext, elbows_back, elbows_out, good_morning = d(5, 40) * D, d(0.3, 1.3), d(0.5, 1.15), d(0, 9) * D

    def motion(r: Reps, shift=(0.0, 0.0, 0.0)) -> Motion:
        s = r.progress.mean(axis=1)
        pitch, drop, x = _squat_path(b, s, depth, back, lean_low, lean_high)
        pitch = pitch + good_morning * r.tired * np.sin(np.pi * np.clip(s, 0, 1)) ** 2
        t = standing(b, pitch, drop, x, clavicle=np.array([[0.05, -0.2]] * 2))
        middle, front, along = t.shoulder_pos.mean(axis=1), t.thorax_rot[:, :, 0], t.thorax_rot[:, :, 2]
        bar = middle - front * behind + along * height + np.asarray(shift)
        hint = apply(t.thorax_rot, np.array([-elbows_back, elbows_out, -1.0]))
        arms = grip_both(b, t, lambda k: bar + [0, width, 0], PINKY_OUT, hint, ext)
        return compose(t, arms, legs(b, t, recipe.feet, knee_out=d_knees))

    d_knees = d(0.25, 0.7)
    recipe = Recipe(
        variant,
        motion,
        Tempo((0.8, 2.0), (1.0, 2.5), (0.0, 0.4), (0.1, 1.4), begins_at_end=True, sticking=0.35, rush=(0.65, 0.9)),
        "backrack",
        load=float(np.clip(b.mass * 0.95 * d.lifter.strength, 30, 220)),
        wander=0.8,
        feet=feet_at(b, 0, d(0.16, 0.28)),
    )
    recipe.effort = 1 + recipe.load / 60
    return recipe


def goblet_squat(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"dumbbell-cup": 0.65, "horns": 0.35})
    depth = b.shank + b.foot + d(-0.12, 0.08)
    back, lean_low, lean_high = d(0.06, 0.18), d(12, 34) * D, d(1, 8) * D
    front, low, apart = d(0.05, 0.13), d(0.03, 0.2), d(0.04, 0.075)
    cup = variant == "dumbbell-cup"
    roll = (d(-75, 25) if cup else d(-20, 50)) * D
    ext, elbows = (d(15, 50) if cup else d(-5, 15)) * D, d(0.1, 0.6)
    sway = d(0.0, 0.03)

    def motion(r: Reps) -> Motion:
        s = r.progress.mean(axis=1)
        pitch, drop, x = _squat_path(b, s, depth, back, lean_low, lean_high)
        t = standing(b, pitch, drop, x, clavicle=np.array([[0.02, 0.08]] * 2))
        middle, chest, along = t.shoulder_pos.mean(axis=1), t.thorax_rot[:, :, 0], t.thorax_rot[:, :, 2]
        hands = middle + chest * (b.chest + front + sway * (1 - s))[:, None] - along * low

        def target(side: int) -> np.ndarray:
            return hands + [0, apart, 0]

        hint = apply(t.thorax_rot, np.array([-0.1, elbows, -1.0]))
        arms = point_both(b, t, target, hint, roll, ext)
        return compose(t, arms, legs(b, t, recipe.feet, knee_out=0.5))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.8, 1.8), (1.0, 2.3), (0.0, 0.5), (0.1, 0.9), begins_at_end=True, sticking=0.35, rush=(0.6, 0.9)),
        "onebell",
        load=float(np.clip(b.mass * 0.28 * d.lifter.strength, 6, 50)),
        wander=1.0,
        feet=feet_at(b, 0, d(0.16, 0.26)),
        options={"item": "dumbbell" if cup else "kettlebell"},
    )
    recipe.effort = 1 + recipe.load / 20
    return recipe


def deadlift(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"conventional": 0.6, "sumo": 0.2, "mixed-grip": 0.2})
    sumo = variant == "sumo"
    width = b.clavicle * (d(0.8, 1.05) if sumo else d(1.1, 1.45))
    start_pitch, finish = (d(42, 60) if sumo else d(56, 76)) * D, -d(0, 6) * D
    lock, ahead = d(0.992, 0.9985), d(-0.01, 0.06)
    stagger = d(0.7, 1.35)  # below 1 the hips shoot up first
    under = 1 - d.lifter.side if d.chance(0.5) else d.lifter.side
    # The arms and back stretch under the bar, so the hands aim this far above where the plates touch down.
    plate = 0.225 + d(0.018, 0.045)
    ext = d(-6, 6) * D

    def motion(r: Reps, shift=(0.0, 0.0, 0.0)) -> Motion:
        s = np.clip(r.progress.mean(axis=1), 0, 1.01)
        pitch = finish + (start_pitch - finish) * (1 - s**stagger)
        down = np.array([-0.05, 0.1])
        # Straight arms: the bar hangs below the shoulders, so its height fixes that of the hips.
        level = trunk_offset(pitch, down)
        lateral = width - b.clavicle
        hang = np.sqrt((lock * _reach(b)) ** 2 - lateral**2)
        top = b.standing - 0.012 + trunk_offset(np.array([finish]), down)[0, 2] - hang
        bar_z = plate + (top - plate) * s
        thighs = 0.05 + 0.02 * s  # the bar slides up the legs
        root = np.stack([thighs + ahead * (1 - s) - level[:, 0], 0 * s, bar_z + hang - level[:, 2]], axis=1)
        t = trunk(b, root, rot_y(pitch), None, np.array([down] * 2))
        path = np.stack([thighs, 0 * s, bar_z], axis=1) + np.asarray(shift)
        arms = list(grip_both(b, t, lambda k: path + [0, width, 0], PINKY_OUT, (-0.9, 0.35, 0.1), ext))
        if variant == "mixed-grip":
            arms[under] = grip_both(b, t, lambda k: path + [0, width, 0], -PINKY_OUT, (-0.9, 0.2, 0.1), ext)[under]
        return compose(t, tuple(arms), legs(b, t, recipe.feet, knee_out=0.9 if sumo else 0.3))

    def trunk_offset(pitch: np.ndarray, down: np.ndarray) -> np.ndarray:
        return shoulder_offset(b, rot_y(pitch), None, np.array([down] * 2))

    touch_and_go = d.chance(0.45)
    recipe = Recipe(
        variant,
        motion,
        Tempo(
            (0.9, 2.3),
            (0.5, 1.7),
            (0.05, 0.25) if touch_and_go else (0.4, 1.8),
            (0.1, 0.8),
            sticking=0.55,
            reps=(3, 10),
            rush=(0.65, 0.9),
        ),
        "floorbar",
        load=float(np.clip(b.mass * 1.3 * d.lifter.strength, 60, 260)),
        wander=0.6,
        feet=feet_at(b, 0.0, d(0.3, 0.42) if sumo else d(0.1, 0.17)),
        options={"straight_from_floor": True},
    )
    recipe.effort = 1 + recipe.load / 55
    return recipe


def romanian_deadlift(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"standard": 0.8, "deep": 0.2})
    hinge, finish = (d(74, 90) if variant == "deep" else d(52, 76)) * D, -d(0, 5) * D
    width, lock = b.clavicle * d(1.05, 1.5), d(0.991, 0.9985)
    soft, ahead, ext = d(0.02, 0.07), d(0.05, 0.12), d(-6, 6) * D
    follow = d(0.0, 0.8)  # lats keep the bar on the legs, or it hangs straight down

    def motion(r: Reps, shift=(0.0, 0.0, 0.0)) -> Motion:
        s = np.clip(r.progress.mean(axis=1), 0, 1.01)
        pitch = finish + (hinge - finish) * (1 - s)
        t = standing(b, pitch, 0.012 + soft * (1 - s), x=-0.05 * (1 - s), clavicle=np.array([[-0.06, 0.02]] * 2))
        middle = t.shoulder_pos.mean(axis=1)
        x = middle[:, 0] + ahead * s
        x = x + (np.minimum(x, ahead + 0.06) - x) * follow
        lateral = width - np.abs(t.shoulder_pos[:, 0, 1])
        z = middle[:, 2] - np.sqrt(np.maximum((lock * _reach(b)) ** 2 - lateral**2 - (x - middle[:, 0]) ** 2, 0.05))
        path = np.stack([x, 0 * s, z], axis=1) + np.asarray(shift)
        arms = grip_both(b, t, lambda k: path + [0, width, 0], PINKY_OUT, (-0.9, 0.35, 0.1), ext)
        return compose(t, arms, legs(b, t, recipe.feet))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.8, 1.8), (1.2, 3.0), (0.0, 0.4), (0.0, 0.7), begins_at_end=True, sticking=0.5, rush=(0.55, 0.85)),
        "rack",
        load=float(np.clip(b.mass * 0.85 * d.lifter.strength, 30, 170)),
        wander=0.7,
        feet=feet_at(b, 0, d(0.1, 0.16)),
    )
    recipe.effort = 1 + recipe.load / 50
    return recipe


def lunge(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"alternating": 0.35, "walking": 0.25, "reverse": 0.2, "split-squat": 0.12, "bodyweight": 0.08})
    stride, depth = d(0.5, 0.85), d(0.24, 0.38)
    lean, sway, carry = (
        d(2, 14) * D,
        d(2, 9),
        Shape((d(-0.05, 0.14), d(0.08, 0.24), -1), (1, -0.25, 0), d(5, 22), d(-12, 32)),
    )
    wobble = d(1, 5) * D
    loose = d(3, 14) * D  # the arms swing with the hips
    way = {"reverse": -0.45, "split-squat": 0.0, "walking": 0.0}.get(variant, 0.5)

    def motion(r: Reps) -> Motion:
        s = np.clip(r.progress.mean(axis=1), 0, 1.02)
        deep = 1 - s
        n = len(r)
        # Which leg leads flips at every top.
        above = s > 0.6
        starts = np.flatnonzero(above[1:] & ~above[:-1])
        leg = np.zeros(n)
        for i in starts:
            leg[i:] = 1 - leg[i]
        if variant == "split-squat":
            leg[:] = 0
        turn = np.where(leg > 0, 1.0, -1.0)
        travel = np.zeros(n)
        if variant == "walking":
            travel = np.concatenate([[0], np.cumsum(np.abs(np.diff(np.clip(deep, 0, 1))))]) * stride * 0.45
        x = way * stride * deep + travel
        spine = np.stack([0 * s, wobble * deep * turn, 0.5 * wobble * deep * turn], axis=1)
        t = standing(b, 0.02 + lean * deep, 0.012 + depth * deep, x + 0.24 * np.sin(0.02 + lean * deep), spine=spine)
        # The bells swing a little as the hips stop.
        push = np.gradient(np.gradient(x)) * 1e4
        lag = gaussian_filter1d(np.clip(-push * 0.05, -1, 1), 8) * sway * D
        arms = []
        for k in range(2):
            arm = swing(t, k, carry, carry, 0 * s, in_world=True)
            arm.elbow = arm.elbow + 0.4 * np.abs(lag)
            arm.shoulder = rot_y(-loose * deep * (1 if k else -1) * turn) @ arm.shoulder @ rot_z(-lag)
            arms.append(arm)
        front = np.stack([x + stride * 0.55 * deep, np.full(n, 0.1), np.full(n, b.foot)], axis=1)
        rear = np.stack([x - stride * 0.5 * deep, np.full(n, 0.1), b.foot + 0.13 * deep], axis=1)
        feet = np.stack(
            [np.where(leg[:, None] > 0, front, rear), np.where(leg[:, None] > 0, rear, front) * [1, -1, 1]], axis=1
        )
        return compose(t, (arms[0], arms[1]), legs(b, t, feet, 0.1))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.6, 1.3), (0.7, 1.6), (0.0, 0.3), (0.1, 1.0), begins_at_end=True, sticking=0.4, rush=(0.65, 0.9)),
        "none" if variant == "bodyweight" else "dumbbells",
        load=0.0 if variant == "bodyweight" else float(np.clip(b.mass * 0.13 * d.lifter.strength, 3, 30)),
        wander=1.3,
        feet=None,
        options={"step": d(0.004, 0.018)},
    )
    recipe.effort = 1 + recipe.load / 20
    return recipe


def kettlebell_swing(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"russian": 0.8, "american": 0.2})
    hinge, finish = d(48, 72) * D, -d(0, 6) * D
    low, high = -d(6, 26) * D, (d(140, 168) if variant == "american" else d(72, 104)) * D
    bend, squat = d(0.972, 0.998), d(0.05, 0.16)
    lead = d(0.0, 0.18)  # the hips snap before the arms rise
    ext = d(-8, 10) * D
    apart = d(0.03, 0.05)

    def motion(r: Reps) -> Motion:
        s = np.clip(r.progress.mean(axis=1), 0, 1.02)
        hips = np.clip(s * (1 + lead * 3), 0, 1)
        pitch = finish + (hinge - finish) * (1 - np.sin(np.pi / 2 * hips))
        t = standing(b, pitch, 0.012 + squat * (1 - hips), clavicle=np.array([[-0.02, 0.15]] * 2))
        angle = low + (high - low) * s
        reach = np.sqrt((bend * _reach(b)) ** 2 - b.clavicle**2)
        middle = t.shoulder_pos.mean(axis=1)
        path = middle + reach * np.stack([np.sin(angle), 0 * s, -np.cos(angle)], axis=1)
        arms = grip_both(
            b,
            t,
            lambda k: path + [0, apart, 0],
            PINKY_OUT,
            np.stack([-np.cos(angle), 0 * s + 0.55, -np.sin(angle)], axis=1),
            ext,
        )
        return compose(t, arms, legs(b, t, recipe.feet))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.5, 0.85), (0.5, 0.85), (0.0, 0.06), (0.0, 0.12), sticking=0.5, reps=(6, 20)),
        "onebell",
        load=float(np.clip(b.mass * 0.22 * d.lifter.strength, 8, 40)),
        wander=0.9,
        feet=feet_at(b, 0, d(0.18, 0.28)),
        options={"item": "kettlebell", "from_floor": True},
        pace=(1.35 if variant == "american" else 1.0) / d.lifter.pace**0.6,
    )
    recipe.effort = 1 + recipe.load / 15
    return recipe
