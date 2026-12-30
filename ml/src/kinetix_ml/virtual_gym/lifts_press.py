"""Presses, raises and arm work: 21 of the 31 lifts, each with the ways people really do it."""

from __future__ import annotations

import numpy as np

from .kinematics import Motion, compose, unit
from .rig import (
    SEATED_KNEES,
    D,
    Draw,
    Recipe,
    Shape,
    by_elbow,
    feet_at,
    grip_both,
    hanging,
    legs,
    lerp,
    point_both,
    seated,
    standing,
    supine,
    swing,
)
from .tempo import Reps, Tempo

PINKY_OUT = np.array([0.0, 1.0, 0.0])  # overhand on a straight bar, whether the arms point up or down


def _reach(b) -> float:
    return b.upper_arm + b.forearm + b.hand


def _above(lateral, reach: float) -> np.ndarray:
    """Height above the shoulder when the hand is `lateral` metres to the side at the end of a `reach` long arm."""
    return np.sqrt(np.maximum(reach**2 - np.square(lateral), 0.01))


# MARK: Lying presses


def barbell_press_lying(d: Draw, slug: str) -> Recipe:
    b, incline_press = d.lifter.body, slug == "barbell-incline-bench-press"
    variant = d.pick(
        {"incline-30": 0.6, "incline-45": 0.4}
        if incline_press
        else {"standard": 0.55, "wide": 0.2, "close": 0.12, "paused": 0.13}
    )
    incline = {"incline-30": d(22, 34), "incline-45": d(36, 48)}.get(variant, 0.0) * D
    width = b.clavicle * {"wide": d(2.1, 2.4), "close": d(1.1, 1.5)}.get(variant, d(1.65, 2.15))
    touch, over = d(0.02, 0.07) if incline_press else d(0.06, 0.14), d(-0.01, 0.04)
    ext, tuck, arch = d(4, 28) * D, d(-0.15, 0.65), d(0.02, 0.1 if incline_press else 0.3)
    lock, curve = d(0.978, 0.999), d(0.75, 1.35)
    short = d(0.0, 0.05) + max(0, 1 - d.lifter.depth) * 0.12  # stops this far above the chest

    def motion(r: Reps, shift=(0.0, 0.0, 0.0)) -> Motion:
        s = by_elbow(r.progress.mean(axis=1))
        t = supine(b, len(r), incline, arch=arch, clavicle=np.array([[-0.05, -0.12]] * 2))
        middle, front, along = t.shoulder_pos.mean(axis=1), t.thorax_rot[:, :, 0], t.thorax_rot[:, :, 2]
        bottom = middle + front * (b.chest + 0.02 + short) - along * touch
        top = (
            middle
            + np.array([over, 0, 0])
            + np.stack([0 * s, 0 * s, _above(width - b.clavicle, lock * _reach(b)) + 0 * s], 1)
        )
        path = bottom + (top - bottom) * np.stack([np.clip(s, 0, 1) ** curve, s, s], axis=1) + np.asarray(shift)
        arms = grip_both(b, t, lambda k: path + [0, width, 0], PINKY_OUT, (tuck, 1.0, -0.7), ext)
        return compose(t, arms, legs(b, t, recipe.feet, hint=SEATED_KNEES))

    pause = (0.4, 1.3) if variant == "paused" else (0.0, 0.25)
    recipe = Recipe(
        variant,
        motion,
        Tempo((0.7, 1.7), (0.9, 2.5), pause, (0.0, 0.8), begins_at_end=True, sticking=0.38),
        "rack",
        load=float(np.clip(b.mass * (0.45 if incline_press else 0.6) * d.lifter.strength, 20, 180)),
        wander=0.55,
        feet=feet_at(b, d(0.42, 0.62), d(0.24, 0.34)),
        posture="bench",
        options={"incline": incline, "rack_shift": (-d(0.08, 0.16), 0.0, -d(0.05, 0.08))},
    )
    recipe.effort = 1 + recipe.load / 50
    return recipe


def dumbbell_press_lying(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"standard": 0.6, "neutral": 0.2, "twisting": 0.2})
    low, high = (
        (d(10, 62), d(15, 78))
        if variant == "standard"
        else (d(-62, -12), d(-70, -15))
        if variant == "neutral"
        else (d(-55, 0), d(30, 75))
    )
    out, inward = d(0.18, 0.32), d(0.45, 1.1)
    depth, along, ext, lock = d(0.10, 0.20), d(0.02, 0.10), d(0, 22) * D, d(0.97, 0.999)
    tuck, arch = d(0.15, 0.9), d(0.02, 0.2)

    def motion(r: Reps) -> Motion:
        t = supine(b, len(r), 0.0, arch=arch, clavicle=np.array([[-0.04, -0.08]] * 2))
        middle = t.shoulder_pos.mean(axis=1)

        def target(side: int) -> np.ndarray:
            s = by_elbow(r.progress[:, side])
            lateral = lerp(b.clavicle + out, b.clavicle * inward, np.sin(np.clip(s, 0, 1) * np.pi / 2) ** 1.4)
            height = depth + (_above(b.clavicle * (1 - inward), lock * _reach(b)) - depth) * s
            return middle + np.stack([along * (1 - 0.8 * s), lateral, height], axis=1)

        roll = lerp(low, high, r.progress.mean(axis=1)) * D
        arms = point_both(b, t, target, (tuck, 1.0, -0.75), roll, ext)
        return compose(t, arms, legs(b, t, recipe.feet, hint=SEATED_KNEES))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.7, 1.6), (0.9, 2.4), (0.0, 0.3), (0.0, 0.6), begins_at_end=True, sticking=0.35),
        "dumbbells",
        load=float(np.clip(b.mass * 0.22 * d.lifter.strength, 5, 50)),
        wander=1.1,
        feet=feet_at(b, d(0.42, 0.6), d(0.24, 0.34)),
        posture="bench",
        options={"incline": 0.0},
    )
    recipe.effort = 1 + recipe.load / 25
    return recipe


def dumbbell_fly(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"flat": 0.75, "incline": 0.25})
    incline = d(20, 38) * D if variant == "incline" else 0.0
    bend_low, bend_high = d(18, 45), d(8, 30)
    drop, meet, along = d(-0.28, 0.02), d(-0.05, 0.22), d(-0.2, 0.08)
    roll, twist, arch = d(-100, -65), d(0, 30), d(0.02, 0.18)

    def motion(r: Reps) -> Motion:
        t = supine(b, len(r), incline, arch=arch, clavicle=np.array([[-0.03, -0.05]] * 2))
        # In the trunk's frame: x out of the chest, z to the head.
        low = Shape((drop, 1, along), (1, 0, 0), bend_low, roll)
        high = Shape((1, meet, along * 0.5), (0, -1, 0), bend_high, roll + twist)
        arms = tuple(swing(t, k, low, high, r.progress[:, k]) for k in range(2))
        return compose(t, arms, legs(b, t, recipe.feet, hint=SEATED_KNEES))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.8, 1.9), (1.1, 2.9), (0.0, 0.4), (0.0, 0.5), begins_at_end=True, sticking=0.2),
        "dumbbells",
        load=float(np.clip(b.mass * 0.11 * d.lifter.strength, 3, 24)),
        wander=1.1,
        feet=feet_at(b, d(0.42, 0.6), d(0.24, 0.34)),
        posture="bench",
        options={"incline": incline},
    )
    recipe.effort = 1 + recipe.load / 12
    return recipe


def skull_crusher(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"to-forehead": 0.5, "behind-head": 0.3, "neutral-grip": 0.2})
    flex = d(92, 112) if variant == "to-forehead" else d(100, 125)
    back = d(2, 12) if variant == "to-forehead" else d(12, 32)
    drift, straight, width = d(0, 14), d(5, 16), b.clavicle * d(0.55, 0.95)
    cant, ext = (d(55, 88) if variant == "neutral-grip" else d(12, 45)) * D, d(-5, 15) * D

    def motion(r: Reps, shift=(0.0, 0.0, 0.0)) -> Motion:
        s = r.progress.mean(axis=1)
        t = supine(b, len(r), 0.0, arch=0.08)
        middle = t.shoulder_pos.mean(axis=1)
        lean, bend = (back + drift * (1 - s)) * D, lerp(flex, straight, s) * D
        fore = b.forearm + b.hand
        x = -b.upper_arm * np.sin(lean) - fore * np.sin(lean + bend)
        z = b.upper_arm * np.cos(lean) + fore * np.cos(lean + bend)
        path = middle + np.stack([x, 0 * x, z * 0.985], axis=1) + np.asarray(shift)
        # The bent parts of the bar stay square to the forearms.
        turn = lean + bend
        axis = np.stack([np.sin(cant) * np.cos(turn), np.cos(cant) + 0 * s, np.sin(cant) * np.sin(turn)], axis=1)
        arms = grip_both(b, t, lambda k: path + [0, width, 0], axis, (0.5, 0.2, 1.0), ext)
        return compose(t, arms, legs(b, t, recipe.feet, hint=SEATED_KNEES))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.6, 1.5), (0.9, 2.3), (0.0, 0.3), (0.0, 0.5), begins_at_end=True, sticking=0.3),
        "rack",
        load=float(np.clip(b.mass * 0.26 * d.lifter.strength, 10, 55)),
        wander=0.7,
        feet=feet_at(b, d(0.42, 0.6), d(0.24, 0.34)),
        posture="bench",
        options={"incline": 0.0, "bar": "ezbar", "rack_shift": (-0.06, 0.0, -0.05)},
    )
    recipe.effort = 1 + recipe.load / 25
    return recipe


# MARK: Overhead


def barbell_overhead(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"strict": 0.75, "push": 0.1, "seated": 0.15})
    width = b.clavicle * d(1.05, 1.55)
    front, low, over, lock = d(0.11, 0.19), d(0.02, 0.12), d(-0.05, 0.03), d(0.97, 0.998)
    ext, elbows, lean, round_face = d(5, 32) * D, d(0.0, 0.55), d(2, 10) * D, d(0.0, 0.05)
    dip = 0.09 if variant == "push" else 0.0

    def motion(r: Reps, shift=(0.0, 0.0, 0.0)) -> Motion:
        s = by_elbow(r.progress.mean(axis=1))
        shrug = np.stack([0.25 * s**2, 0 * s], axis=1)
        pitch = -lean * np.sin(np.pi * np.clip(s, 0, 1)) - 0.02 - 0.05 * r.tired
        sink = 0.012 + dip * np.exp(-(((s - 0.04) / 0.05) ** 2)) * (np.gradient(s) > 1e-5)
        t = seated(b, pitch, clavicle=shrug) if variant == "seated" else standing(b, pitch, sink, clavicle=shrug)
        t0 = t.root_pos + [0, 0, b.lumbar + b.thorax]
        top = _above(width - b.clavicle, lock * _reach(b)) + 0.03
        x = front + (over - front) * s**1.5 + round_face * np.sin(np.pi * np.clip(s, 0, 1))
        path = t0 + np.stack([x, 0 * s, low + (top - low) * s], axis=1) + np.asarray(shift)
        arms = grip_both(b, t, lambda k: path + [0, width, 0], PINKY_OUT, (0.55, elbows, -1.0), ext)
        hint = SEATED_KNEES if variant == "seated" else None
        return compose(t, arms, legs(b, t, recipe.feet, hint=hint))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.8, 1.9), (0.8, 2.2), (0.0, 0.7), (0.0, 0.6), sticking=0.45),
        "rack",
        load=float(np.clip(b.mass * 0.4 * d.lifter.strength, 20, 100)),
        wander=0.7,
        feet=feet_at(b, 0.48, 0.2) if variant == "seated" else feet_at(b, 0, d(0.12, 0.2)),
        posture="seat" if variant == "seated" else "stand",
    )
    recipe.effort = 1 + recipe.load / 40
    return recipe


def dumbbell_shoulder_press(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"standing": 0.4, "seated": 0.35, "neutral": 0.13, "arnold": 0.12})
    low, high = {"neutral": (d(-62, -12), d(-70, -15)), "arnold": (d(-98, -75), d(20, 65))}.get(
        variant, (d(10, 65), d(15, 80))
    )
    out, inward, height = d(0.15, 0.30), d(0.45, 1.1), d(0.03, 0.2)
    front, ext, lock = d(0.01, 0.12), d(-2, 22) * D, d(0.965, 0.999)
    lean, elbows = d(0, 9) * D, d(0.0, 0.5)
    if variant == "arnold":
        out, front = d(-0.06, 0.0), d(0.16, 0.24)

    def motion(r: Reps) -> Motion:
        s_all = r.progress.mean(axis=1)
        shrug = np.stack([0.22 * r.progress**2, 0 * r.progress], axis=2)
        pitch = -lean * (0.4 + 0.6 * s_all) - 0.03 * r.tired
        t = seated(b, pitch, clavicle=shrug) if variant == "seated" else standing(b, pitch, clavicle=shrug)
        base = t.root_pos + [0, 0, b.lumbar + b.thorax]

        def target(side: int) -> np.ndarray:
            s = by_elbow(r.progress[:, side])
            lateral = lerp(b.clavicle + out, b.clavicle * inward, np.sin(np.clip(s, 0, 1) * np.pi / 2) ** 1.3)
            top = _above(b.clavicle * (1 - inward), lock * _reach(b)) + 0.02
            return base + np.stack([front * (1 - s), lateral, height + (top - height) * s], axis=1)

        roll = lerp(low, high, np.clip(s_all * (1.6 if variant == "arnold" else 1), 0, 1)) * D
        arms = point_both(b, t, target, (0.2 + elbows, 1.0, -1.0), roll, ext)
        return compose(t, arms, legs(b, t, recipe.feet, hint=SEATED_KNEES if variant == "seated" else None))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.6, 1.6), (0.7, 2.1), (0.0, 0.4), (0.0, 0.5), sticking=0.4),
        "dumbbells",
        load=float(np.clip(b.mass * 0.15 * d.lifter.strength, 3, 36)),
        wander=1.1,
        feet=feet_at(b, 0.48, 0.2) if variant == "seated" else feet_at(b, 0, d(0.12, 0.2)),
        posture="seat" if variant == "seated" else "stand",
    )
    recipe.effort = 1 + recipe.load / 15
    return recipe


# MARK: Raises


def lateral_raise(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"standard": 0.55, "bent-arm": 0.2, "seated": 0.12, "leaning": 0.13})
    ahead, top = d(2, 34) * D, d(-14, 10) * D
    bend_low, bend_high = (d(25, 45), d(35, 75)) if variant == "bent-arm" else (d(6, 28), d(8, 32))
    roll_low, roll_high = d(-15, 40), d(-18, 25)
    cheat, tilt, rest_out = d(0, 7) * D, (d(8, 20) * D if variant == "leaning" else d(-2, 2) * D), d(0.05, 0.22)

    def motion(r: Reps) -> Motion:
        s_all = r.progress.mean(axis=1)
        lift = np.stack([0.32 * np.clip(r.progress, 0, 1) ** 1.5, 0 * r.progress], axis=2)
        pitch = d_pitch - cheat * (0.3 + r.tired) * np.gradient(s_all) * 60
        spine = np.stack([0 * s_all, np.full(len(r), tilt), 0 * s_all], axis=1)
        t = (
            seated(b, pitch, spine=spine, clavicle=lift)
            if variant == "seated"
            else standing(b, pitch, spine=spine, clavicle=lift)
        )
        low = Shape((0.10, rest_out, -1), (1, -0.25, 0), bend_low, roll_low)
        high = Shape(
            (np.sin(ahead) * np.cos(top), np.cos(ahead) * np.cos(top), np.sin(top)),
            (np.cos(ahead), -np.sin(ahead), -0.12),
            bend_high,
            roll_high,
        )
        arms = tuple(swing(t, k, low, high, r.progress[:, k]) for k in range(2))
        return compose(t, arms, legs(b, t, recipe.feet, hint=SEATED_KNEES if variant == "seated" else None))

    d_pitch = d(0, 14) * D
    recipe = Recipe(
        variant,
        motion,
        Tempo((0.5, 1.3), (0.7, 2.0), (0.0, 0.4), (0.0, 0.5), sticking=0.75),
        "dumbbells",
        load=float(np.clip(b.mass * 0.085 * d.lifter.strength, 2, 18)),
        wander=1.2,
        feet=feet_at(b, 0.48, 0.2) if variant == "seated" else feet_at(b, 0, d(0.1, 0.18)),
        posture="seat" if variant == "seated" else "stand",
    )
    recipe.effort = 1 + recipe.load / 8
    return recipe


def front_raise(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"overhand": 0.45, "alternating": 0.3, "neutral": 0.25})
    top, aside = d(-12, 22) * D, d(-12, 14) * D
    neutral = variant == "neutral"
    roll_low, roll_high = (d(-10, 20), d(-10, 20)) if neutral else (d(45, 85), d(65, 95))
    bend_low, bend_high = d(6, 24), d(4, 22)
    cheat, rest_out = d(0, 8) * D, d(-0.02, 0.12)

    def motion(r: Reps) -> Motion:
        s_all = r.progress.mean(axis=1)
        lift = np.stack([0.15 * np.clip(r.progress, 0, 1) ** 1.5, 0.12 * r.progress], axis=2)
        pitch = 0.03 - cheat * (0.3 + r.tired) * np.gradient(s_all) * 60 - 0.05 * s_all
        t = standing(b, pitch, clavicle=lift)
        low = Shape((0.10, rest_out, -1), (1, -0.4 if not neutral else -0.1, 0), bend_low, roll_low)
        high = Shape(
            (np.cos(top), np.sin(aside), np.sin(top)),
            (-np.sin(top), -0.4 if not neutral else -0.1, 1),
            bend_high,
            roll_high,
        )
        arms = tuple(swing(t, k, low, high, r.progress[:, k]) for k in range(2))
        return compose(t, arms, legs(b, t, recipe.feet))

    recipe = Recipe(
        variant,
        motion,
        Tempo(
            (0.6, 1.4),
            (0.8, 2.0),
            (0.0, 0.4),
            (0.0, 0.5),
            sticking=0.7,
            alternate=1.0 if variant == "alternating" else 0.0,
        ),
        "dumbbells",
        load=float(np.clip(b.mass * 0.08 * d.lifter.strength, 2, 16)),
        wander=1.2,
        feet=feet_at(b, 0, d(0.1, 0.18)),
    )
    recipe.effort = 1 + recipe.load / 8
    return recipe


def rear_delt_fly(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"standing": 0.5, "seated": 0.3, "chest-supported": 0.2})
    hinge = {"standing": d(48, 82), "seated": d(50, 78), "chest-supported": d(45, 65)}[variant] * D
    top, forward, bend_low, bend_high = d(-22, 8) * D, d(-0.05, 0.4), d(8, 30), d(10, 38)
    fold, roll = d(0, 60), d(-12, 28)
    jerk = d(0, 6) * D

    def motion(r: Reps) -> Motion:
        s_all = r.progress.mean(axis=1)
        squeeze = np.stack([0 * r.progress, 0.12 - 0.3 * r.progress], axis=2)
        pitch = (
            hinge - (0.0 if variant == "chest-supported" else 1.0) * jerk * (0.3 + r.tired) * np.gradient(s_all) * 60
        )
        if variant == "seated":
            t = seated(b, pitch, clavicle=squeeze)
        else:
            t = standing(b, pitch, 0.06, spine=np.array([0.05, 0, 0]), clavicle=squeeze)
        low = Shape((0.04, 0.02, -1), (1, -0.15, 0), bend_low, roll)
        a = fold * D
        high = Shape((forward, np.cos(top), np.sin(top)), (np.cos(a), 0, -np.sin(a)), bend_high, roll - fold)
        arms = tuple(swing(t, k, low, high, r.progress[:, k], in_world=True) for k in range(2))
        return compose(t, arms, legs(b, t, recipe.feet, hint=SEATED_KNEES if variant == "seated" else None))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.45, 1.1), (0.6, 1.7), (0.0, 0.3), (0.0, 0.5), sticking=0.8),
        "dumbbells",
        load=float(np.clip(b.mass * 0.075 * d.lifter.strength, 2, 16)),
        wander=1.2,
        feet=feet_at(b, 0.42, 0.14) if variant == "seated" else feet_at(b, 0, d(0.1, 0.18)),
        posture="seat" if variant == "seated" else "stand",
    )
    recipe.effort = 1 + recipe.load / 8
    return recipe


# MARK: Curls


def barbell_curl(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"standard": 0.6, "wide": 0.15, "close": 0.15, "ezbar": 0.1})
    width = b.clavicle * {"wide": d(1.3, 1.55), "close": d(0.7, 0.95)}.get(variant, d(0.95, 1.25))
    straight, flexed, drift, cheat = d(8, 26), d(118, 146), d(0, 22), d(0, 9) * D
    cant, ext = (d(15, 35) if variant == "ezbar" else 0.0) * D, d(-14, 8) * D

    def motion(r: Reps, shift=(0.0, 0.0, 0.0)) -> Motion:
        s = r.progress.mean(axis=1)
        lean = 0.02 - cheat * (0.25 + r.tired) * np.sin(np.pi * np.clip(s, 0, 1)) - 0.03 * s
        t = standing(b, lean)
        ahead, bend = (3 + drift * np.clip(s, 0, 1) ** 2) * D, lerp(straight, flexed, s) * D
        fore = b.forearm + b.hand
        x = b.upper_arm * np.sin(ahead) + fore * np.sin(ahead + bend)
        z = -b.upper_arm * np.cos(ahead) - fore * np.cos(ahead + bend)
        middle = t.shoulder_pos.mean(axis=1)
        path = middle + np.stack([x, 0 * x, z], axis=1) * 0.99 + np.asarray(shift)
        turn = ahead + bend
        axis = np.stack([-np.sin(cant) * np.cos(turn), -np.cos(cant) + 0 * s, -np.sin(cant) * np.sin(turn)], axis=1)
        arms = grip_both(b, t, lambda k: path + [0, width, 0], axis, (-0.7, 0.12, -0.8), ext)
        return compose(t, arms, legs(b, t, recipe.feet))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.6, 1.5), (0.8, 2.3), (0.0, 0.4), (0.0, 0.5), sticking=0.45),
        "rack",
        load=float(np.clip(b.mass * 0.33 * d.lifter.strength, 10, 65)),
        wander=0.8,
        feet=feet_at(b, 0, d(0.1, 0.18)),
        options={"bar": "ezbar" if variant == "ezbar" else "barbell"},
    )
    recipe.effort = 1 + recipe.load / 25
    return recipe


def dumbbell_curl(d: Draw, slug: str) -> Recipe:
    b, hammer = d.lifter.body, slug == "dumbbell-hammer-curl"
    if hammer:
        variant = d.pick({"standard": 0.5, "alternating": 0.35, "cross-body": 0.15})
        roll_low, roll_high = d(-16, 14), d(-20, 14)
    else:
        variant = d.pick({"supinating": 0.32, "palms-up": 0.25, "alternating": 0.25, "seated": 0.08, "incline": 0.1})
        roll_low = d(-92, -68) if variant == "palms-up" else d(-55, 5)
        roll_high = d(-98, -66)
    straight, flexed, drift, cheat = d(8, 30), d(112, 142), d(0, 26), d(0, 9) * D
    inward = d(0.5, 1.0) if variant == "cross-body" else d(-0.18, 0.22)
    out = d(0.04, 0.2)
    lying_back = -d(28, 48) * D if variant == "incline" else 0.0

    def motion(r: Reps) -> Motion:
        s_all = r.progress.mean(axis=1)
        lean = 0.02 - cheat * (0.25 + r.tired) * np.sin(np.pi * np.clip(s_all, 0, 1)) + lying_back
        sit = variant in ("seated", "incline")
        t = seated(b, lean) if sit else standing(b, lean)
        a = drift * D
        low = Shape((0.03, out, -1), (1, -inward, 0), straight, roll_low)
        high = Shape((np.sin(a), out, -np.cos(a)), (np.cos(a), -inward, np.sin(a)), flexed, roll_high)
        arms = tuple(swing(t, k, low, high, r.progress[:, k], in_world=True) for k in range(2))
        return compose(t, arms, legs(b, t, recipe.feet, hint=SEATED_KNEES if sit else None))

    sit = variant in ("seated", "incline")
    recipe = Recipe(
        variant,
        motion,
        Tempo(
            (0.6, 1.4),
            (0.8, 2.2),
            (0.0, 0.4),
            (0.0, 0.5),
            sticking=0.45,
            alternate=1.0 if variant == "alternating" else 0.12,
        ),
        "dumbbells",
        load=float(np.clip(b.mass * (0.17 if hammer else 0.14) * d.lifter.strength, 3, 28)),
        wander=1.2,
        feet=feet_at(b, 0.45, 0.2) if sit else feet_at(b, 0, d(0.1, 0.18)),
        posture="seat" if sit else "stand",
    )
    recipe.effort = 1 + recipe.load / 14
    return recipe


# MARK: Triceps


def rope_pushdown(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"split-end": 0.6, "straight": 0.4})
    flexed, straight, ahead, lean = d(92, 124), d(3, 16), d(2, 20), d(3, 20) * D
    spread, roll_high, roll_low = (
        d(0.12, 0.3) if variant == "split-end" else d(0.0, 0.1),
        d(-12, 12),
        (d(20, 60) if variant == "split-end" else d(-5, 20)),
    )
    inward = d(0.1, 0.35)

    def motion(r: Reps) -> Motion:
        t = standing(b, np.full(len(r), lean))
        a = ahead * D
        low = Shape((np.sin(a), 0.1, -np.cos(a)), (np.cos(a), -inward, np.sin(a)), flexed, roll_high)
        high = Shape(
            (np.sin(a * 0.4), 0.06 + spread * 0.6, -np.cos(a * 0.4)), (1, -inward + spread, 0), straight, roll_low
        )
        arms = tuple(swing(t, k, low, high, r.progress[:, k], in_world=True) for k in range(2))
        return compose(t, arms, legs(b, t, recipe.feet))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.45, 1.2), (0.6, 1.8), (0.0, 0.3), (0.0, 0.6), sticking=0.6),
        "cable",
        load=float(np.clip(b.mass * 0.13 * d.lifter.strength, 4, 25)),
        wander=0.9,
        feet=feet_at(b, d(-0.1, 0.0), d(0.08, 0.16)),
        options={"pulley": (d(0.32, 0.5), 0.0, 2.1), "grab_shift": (0.05, 0.0, 0.05), "handles": "rope"},
    )
    recipe.effort = 1 + recipe.load / 10
    return recipe


def overhead_extension(d: Draw, slug: str) -> Recipe:
    b = d.lifter.body
    variant = d.pick({"two-hand": 0.45, "seated": 0.25, "one-arm": 0.3})
    one = variant == "one-arm"
    flexed, straight = d(98, 134), d(4, 20)
    ahead_low, ahead_high = d(2, 24), d(-4, 10)
    apart = d(0.035, 0.065)
    ext = d(0, 35) * D
    roll, out = d(-35, 25), d(0.02, 0.3)
    side_on = d.lifter.side

    def motion(r: Reps) -> Motion:
        s = np.clip(r.progress.mean(axis=1), 0, 1.02)
        lift = np.array([[0.35, 0.0]] * 2)
        if one:
            lift = np.array([[0.35, 0.0] if k == side_on else [0.0, 0.0] for k in range(2)])
        lean = np.full(len(r), -0.03) - 0.04 * (1 - s)
        t = seated(b, lean, clavicle=lift) if variant == "seated" else standing(b, lean, clavicle=lift)
        if one:
            low = Shape((np.sin(ahead_low * D), out, np.cos(ahead_low * D)), (-1, -0.3, 0.1), flexed, roll)
            high = Shape((np.sin(ahead_high * D), out * 0.8, np.cos(ahead_high * D)), (-1, -0.3, 0.1), straight, roll)
            arms = [hanging(t, k, len(r)) for k in range(2)]
            arms[side_on] = swing(t, side_on, low, high, r.progress[:, side_on])
        else:
            middle = t.shoulder_pos.mean(axis=1)
            lean_arm, bend = lerp(ahead_low, ahead_high, s) * D, lerp(flexed, straight, s) * D
            fore, up = b.forearm + b.hand * 0.6, np.sqrt(b.upper_arm**2 - 0.08**2)
            x = up * np.sin(lean_arm) + fore * np.sin(lean_arm - bend)
            z = up * np.cos(lean_arm) + fore * np.cos(lean_arm - bend)
            path = middle + np.stack([x, 0 * x, z * 0.985], axis=1)
            arms = point_both(b, t, lambda k: path + [0, apart, 0], (0.6, 0.45, 0.9), roll * D, ext)
        return compose(t, tuple(arms), legs(b, t, recipe.feet, hint=SEATED_KNEES if variant == "seated" else None))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.6, 1.5), (0.8, 2.2), (0.0, 0.4), (0.0, 0.5), begins_at_end=True, sticking=0.35),
        "dumbbells" if one else "onebell",
        load=float(np.clip(b.mass * (0.09 if one else 0.2) * d.lifter.strength, 3, 40)),
        wander=1.1,
        hands=(side_on,) if one else (0, 1),
        feet=feet_at(b, 0.48, 0.2) if variant == "seated" else feet_at(b, 0, d(0.1, 0.18)),
        posture="seat" if variant == "seated" else "stand",
    )
    recipe.effort = 1 + recipe.load / 12
    return recipe


def tricep_kickback(d: Draw, slug: str) -> Recipe:
    b, side_on = d.lifter.body, d.lifter.side
    variant = d.pick({"one-arm": 0.65, "two-arm": 0.35})
    hinge = (d(62, 86) if variant == "one-arm" else d(45, 72)) * D
    high_up, out, flexed, straight = d(-0.05, 0.25), d(0.03, 0.2), d(78, 108), d(4, 20)
    roll_low, roll_high = d(-12, 12), d(-12, 45)
    dip = d(0, 9) * D

    def motion(r: Reps) -> Motion:
        s_all = r.progress[:, side_on]
        t = standing(b, np.full(len(r), hinge), 0.07, spine=np.array([0.04, 0, 0]))
        # In the world, the upper arm lies along the trunk and points back to the hips.
        back = unit(np.array([-np.sin(hinge), out, -np.cos(hinge) + high_up]))
        low = Shape(tuple(back - [0, 0, np.sin(dip)]), (0.0, 0, -1), flexed, roll_low)
        high = Shape(tuple(back), (0.0, 0, -1), straight, roll_high)
        arms = [swing(t, k, low, high, r.progress[:, k], in_world=True) for k in range(2)]
        if variant == "one-arm":
            other = 1 - side_on
            brace = Shape((0.15, 0.1, -1), (1, -0.2, 0), 8, 60, extension=50)
            arms[other] = swing(t, other, brace, brace, s_all, in_world=True)
        return compose(t, tuple(arms), legs(b, t, recipe.feet))

    recipe = Recipe(
        variant,
        motion,
        Tempo((0.45, 1.1), (0.6, 1.6), (0.0, 0.3), (0.0, 0.5), sticking=0.75),
        "dumbbells",
        load=float(np.clip(b.mass * 0.075 * d.lifter.strength, 2, 14)),
        wander=1.1,
        hands=(side_on,) if variant == "one-arm" else (0, 1),
        feet=feet_at(b, 0, d(0.1, 0.18)),
    )
    recipe.effort = 1 + recipe.load / 8
    return recipe
