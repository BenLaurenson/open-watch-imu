"""Push-ups, pull-ups and dips. The hand stays where it is, the body travels, and the forearm tilts.

How far the forearm tilts is not chosen here. It follows from where the hands are, how deep the lifter goes and
which way the elbows point. Hanging, the body is not guided at all: gravity decides how it lines up under the bar.
"""

from __future__ import annotations

import numpy as np

from .kinematics import (
    Motion,
    Trunk,
    arm_to_grip,
    arm_to_hand,
    compose,
    frame_xy,
    legs_to_feet,
    rot_y,
    rot_z,
    shoulder_offset,
    trunk,
)
from .rig import D, Draw, Recipe, by_elbow, lerp
from .tempo import Reps, Tempo

FLIP = np.array([1.0, -1.0, 1.0])
UP = np.array([0.0, 0.0, 1.0])

PUSH_UPS = {
    "standard": 0.26,
    "wide": 0.13,
    "diamond": 0.11,
    "incline": 0.09,
    "decline": 0.08,
    "deficit": 0.05,
    "handles": 0.04,
    "fists": 0.03,
    "knees": 0.07,
    "strict-slow": 0.09,
    "explosive": 0.05,
}
PULL_UPS = {
    "overhand": 0.2,
    "wide": 0.13,
    "chin-up": 0.17,
    "neutral": 0.13,
    "strict-slow": 0.15,
    "hollow-body": 0.07,
    "kipping": 0.07,
    "weighted-grind": 0.08,
}
DIPS = {"chest-lean": 0.4, "upright": 0.35, "assisted": 0.12, "strict-slow": 0.13}


def forearm_tilt(motion: Motion, t: Trunk, side: int) -> float:
    """Degrees between the two ends of the forearm's swing in the reference motion."""
    fore = (t.clavicle_rot[:, side] @ motion.shoulder[:, side] @ rot_z(-motion.elbow[:, side]))[:, :, 0]
    lean = fore[:, :2]
    lean = lean - lean.mean(axis=0)
    along = lean @ np.linalg.svd(lean, full_matrices=False)[2][0]
    return float(np.degrees(along.max() - along.min()))


def _pick_tilt(make, bounds: tuple[float, float], tries: int = 24) -> Recipe:
    """Draws a recipe until its forearm tilts as little as asked. Keeps the nearest one if none fits.

    The body adds a few degrees of its own when it hangs, so pull-ups ask for less than they get.
    """
    best, distance = None, np.inf
    for _ in range(tries):
        recipe = make()
        tilt = recipe.options["tilt"]
        miss = max(bounds[0] - tilt, tilt - bounds[1], 0)
        if miss < distance:
            best, distance = recipe, miss
        if miss == 0:
            break
    return best


def _measure(recipe: Recipe, side: int) -> None:
    n = 40
    s = np.linspace(0.02, 0.98, n)
    motion = recipe.motion(Reps(np.stack([s, s], 1), np.zeros(n), np.ones(n), 1, 0, 1, []))
    t = trunk(recipe.options["body"], motion.root_pos, motion.root_rot, motion.spine, motion.clavicle)
    recipe.options["tilt"] = forearm_tilt(motion, t, side)


# MARK: Push-ups


def push_up(d: Draw, slug: str, variant: str | None = None) -> Recipe:
    variant = variant or d.pick(PUSH_UPS)
    if variant == "strict-slow":
        return _pick_tilt(lambda: _push_up(d, variant), (d.rng.uniform(5, 9), d.rng.uniform(10, 16)))
    return _push_up(d, variant)


def _push_up(d: Draw, variant: str) -> Recipe:
    b, rng = d.lifter.body, d.rng
    grip = variant if variant != "strict-slow" else d.pick({"standard": 0.6, "wide": 0.4})
    width = b.clavicle * {"wide": d(1.8, 2.35), "diamond": d(0.18, 0.5)}.get(grip, d(1.2, 1.8))
    turn = {"wide": d(5, 42), "diamond": d(-36, -4)}.get(grip, d(-12, 34)) * D
    flare = {"wide": d(48, 92), "diamond": d(32, 72)}.get(grip, d(18, 75)) * D
    hand_z = {"incline": d(0.2, 0.62), "deficit": d(0.08, 0.16), "handles": d(0.09, 0.14)}.get(grip, 0.0)
    foot_z = d(0.2, 0.5) if grip == "decline" else 0.0
    back = d(0.0, 0.16) if grip != "diamond" else d(0.06, 0.2)  # hands this far toward the feet
    lock, slide = d(0.975, 0.999), d(-0.01, 0.05)
    straight_wrist = grip in ("handles", "fists")
    parallel = d(0, 45) * D
    knees = grip == "knees"
    ankle_z, toe = 0.17, 0.115 * b.height
    trunk_length = b.lumbar + b.thorax
    limb = b.thigh if knees else b.thigh + b.shank
    pivot = np.array([0.0, 0.0, 0.055 if knees else ankle_z + foot_z])
    length = limb + trunk_length
    sag, tilt_ext = d(-0.06, 0.10), d(-4, 10) * D
    wrist_z = hand_z + (0.075 if grip == "fists" else 0.0 if straight_wrist else 0.035)
    lateral = np.array([width - b.clavicle, back])
    top = wrist_z + _above(lateral, lock * (b.arm + (b.hand if straight_wrist else 0)))
    depth_left = d(0.02, 0.13) + max(0, 1 - d.lifter.depth) * 0.1
    bottom = min(max(b.chest + depth_left, 0.14) + (0 if grip in ("deficit", "handles") else hand_z), top - 0.09)
    if variant == "strict-slow":
        bottom = top - (top - bottom) * rng.uniform(0.35, 0.8)
    angle_top = np.arcsin(np.clip((top - pivot[2]) / length, -0.6, 0.95))
    hand_x = length * np.cos(angle_top) - back
    hop = d(0.02, 0.09) if variant == "explosive" else 0.0
    fold = d(15, 80) * D

    def body_at(s: np.ndarray, rise: np.ndarray | float = 0.0) -> Trunk:
        height = bottom + (top - bottom) * s + rise
        angle = np.arcsin(np.clip((height - pivot[2]) / length, -0.6, 0.98))
        line = np.stack([np.cos(angle), 0 * angle, np.sin(angle)], axis=1)
        root = pivot + limb * line + np.stack([slide * (1 - s), 0 * s, 0 * s], axis=1)
        blades = np.stack([-0.04 + 0 * s, 0.12 - 0.32 * (1 - s)], axis=1)
        return trunk(b, root, rot_y(np.pi / 2 - angle), np.array([sag * 0.5, 0, 0]), blades)

    def hands_down(t: Trunk, lift: np.ndarray | float = 0.0):
        arms = []
        for side in range(2):
            m = FLIP if side else np.ones(3)
            place = np.array([hand_x, width, wrist_z]) + np.multiply.outer(np.broadcast_to(lift, len(t.root_pos)), UP)
            hint = np.array([-np.cos(flare), np.sin(flare), 0.35])
            if straight_wrist:
                axis = np.array([-np.cos(parallel), np.sin(parallel), 0.0])
                arms.append(arm_to_grip(b, t, side, place * m, axis * m, hint * m, tilt_ext))
            else:
                fingers = np.array([np.cos(turn), np.sin(turn), 0.0])
                hand = frame_xy(fingers, np.cross(UP, fingers))
                if side:
                    hand = hand * FLIP[:, None] * FLIP[None, :]
                arms.append(arm_to_hand(b, t, side, place * m, hand, hint * m))
        return arms[0], arms[1]

    def leg_angles(t: Trunk):
        n = len(t.root_pos)
        hip = np.zeros((n, 2, 3))
        hip[:, :, 1] = 0.05
        if knees:
            return hip, np.full((n, 2), fold), np.full((n, 2), -0.5)
        point = np.arccos(np.clip((ankle_z - 0.03) / toe, -1, 1))
        return hip, np.zeros((n, 2)), np.full((n, 2), -point)

    def motion(r: Reps) -> Motion:
        s = by_elbow(r.progress.mean(axis=1))
        air = np.zeros(len(r))
        for second, level in r.turns:
            if hop and level > 0.5:
                # Leaves the floor just before the arms lock, and lands half a second later or so.
                flight = 2 * np.sqrt(2 * hop / 9.81)
                u = (np.arange(len(r)) / 100 - (second - 0.06)) / flight
                air = np.maximum(air, 4 * hop * u * (1 - u))
        t = body_at(s, np.maximum(air, 0))
        return compose(t, hands_down(t, np.maximum(air, 0) * 0.92), leg_angles(t))

    def crouch(n_or_blend: np.ndarray) -> Motion:
        """From all fours (0) to the top of the push-up (1), with the hands already down."""
        w = np.clip(np.asarray(n_or_blend, float), 0, 1)
        plank = body_at(np.ones(1))
        start = np.array([hand_x - 0.42, 0, max(0.52, hand_z + 0.35)])
        root = start + (plank.root_pos[0] - start) * w[:, None]
        lean = lerp(62 * D, np.arctan2(plank.root_rot[0, 0, 2], plank.root_rot[0, 2, 2]), w)
        t = trunk(
            b,
            root,
            rot_y(lean),
            np.stack([0.35 * (1 - w) + sag * 0.5 * w, 0 * w, 0 * w], axis=1),
            np.array([[-0.04, 0.1]] * 2),
        )
        feet = np.array([[-0.02, 0.1, pivot[2] if not knees else 0.12], [-0.02, -0.1, pivot[2] if not knees else 0.12]])
        folded = legs_to_feet(b, t.root_pos, t.root_rot, feet, 0.3)
        final = leg_angles(plank)
        mixed = tuple(a + (c - a) * w.reshape(-1, *[1] * (a.ndim - 1)) for a, c in zip(folded, final, strict=True))
        return compose(t, hands_down(t), mixed)

    slow = variant == "strict-slow"
    tempo = {
        "strict-slow": Tempo((1.3, 2.6), (1.5, 3.2), (0.0, 0.5), (0.0, 0.6), begins_at_end=True, sticking=0.35),
        "explosive": Tempo((0.4, 0.65), (0.5, 0.95), (0.0, 0.05), (0.35, 0.6), begins_at_end=True, sticking=0.35),
    }.get(
        variant, Tempo((0.45, 1.5), (0.5, 1.8), (0.0, 0.3), (0.0, 0.5), begins_at_end=True, sticking=0.35, reps=(4, 18))
    )
    recipe = Recipe(
        variant if not slow else f"strict-slow-{grip}",
        motion,
        tempo,
        "floor",
        effort=1.5,
        wander=0.42,
        options={
            "body": b,
            "crouch": crouch,
            "knees": knees,
            "hop": hop,
            "straight_wrist": straight_wrist,
            "platform": [(np.array([hand_x, 0, hand_z - 0.02 if grip != "handles" else -1]), 0.45)] if hand_z else [],
            "feet_z": foot_z,
        },
        pace=0.75 + 0.25 / max(d.lifter.pace, 0.3) if slow else 1.0,
    )
    _measure(recipe, d.lifter.side)
    return recipe


def _above(lateral: np.ndarray, reach: float) -> float:
    return float(np.sqrt(max(reach**2 - float(np.sum(np.square(lateral))), 0.02)))


# MARK: Pull-ups


def pull_up(d: Draw, slug: str, variant: str | None = None) -> Recipe:
    variant = variant or d.pick(PULL_UPS)
    if variant == "strict-slow":
        return _pick_tilt(lambda: _pull_up(d, variant), (d.rng.uniform(1.5, 3.5), d.rng.uniform(4.5, 8)))
    return _pull_up(d, variant)


def _pull_up(d: Draw, variant: str) -> Recipe:
    b, rng = d.lifter.body, d.rng
    grip = (
        variant
        if variant in ("wide", "chin-up", "neutral")
        else d.pick({"overhand": 0.5, "wide": 0.15, "chin-up": 0.2, "neutral": 0.15})
        if variant != "overhand"
        else "overhand"
    )
    width = b.clavicle * {"wide": d(1.7, 2.3), "chin-up": d(0.75, 1.15), "neutral": d(0.5, 1.3)}.get(
        grip, d(1.05, 1.55)
    )
    axis = {"chin-up": np.array([0, -1.0, 0]), "neutral": np.array([1.0, 0, 0])}.get(grip, np.array([0, 1.0, 0]))
    chin = d(0.10, 0.23) + max(0, 1 - d.lifter.depth) * 0.35  # shoulders this far below the bar at the top
    behind, start_back = d(0.11, 0.25), d(0.0, 0.04)  # the bar is in front of the chest at the top
    # The elbows stay more or less under the hands. Overhand they flare out a little further.
    under_hand = np.arctan2(max(width - b.clavicle, 0.0), behind)
    flare = under_hand + {"chin-up": d(-15, 18), "neutral": d(-10, 22), "wide": d(-15, 25)}.get(grip, d(-8, 38)) * D
    hint = (np.cos(flare), np.sin(flare), -0.4)
    lean = d(4, 24) * D
    lock, ext = d(0.985, 0.999), d(-12, 8) * D
    active = d(0.4, 1.0)  # share of the pull over which the shoulder blades come down
    knee, hips = (d(0, 12), d(4, 14)) if d.chance(0.45) else (d(40, 100), d(-8, 12))
    if variant == "hollow-body":
        knee, hips = d(0, 6), d(14, 30)
    kip = d(10, 24) * D if variant == "kipping" else 0.0
    reach = lock * (b.arm + b.hand)
    lateral = width - b.clavicle
    hang = float(np.sqrt(max(reach**2 - lateral**2 - start_back**2, 0.05)))
    if variant == "strict-slow":
        chin = hang - (hang - chin) * rng.uniform(0.22, 0.85)
    level = b.standing + 0.14 + hang + b.lumbar + b.thorax + 0.02  # the bar, with the feet off the floor

    def body_at(s: np.ndarray, r: Reps | None = None) -> tuple[Trunk, np.ndarray]:
        pulled = np.sin(np.pi / 2 * np.clip(s / active, 0, 1)) ** 2
        blades = np.stack([0.42 * (1 - pulled) - 0.05 * pulled, 0.05 - 0.2 * s], axis=1)
        pitch = -lean * np.clip(s, 0, 1) ** 0.8
        drive = np.zeros(len(s))
        if kip and r is not None and r.count:
            speed = np.gradient(s) * 100
            drive = speed / max(np.abs(speed).max(), 1e-6)
            drive = np.roll(drive, -12)  # the hips lead the pull
        rot = rot_y(pitch)
        spine = np.stack([0.05 + 0.12 * drive * (kip > 0), 0 * s, 0 * s], axis=1)
        middle = np.stack([-start_back - (behind - start_back) * s, 0 * s, level - hang + (hang - chin) * s], axis=1)
        root = middle - shoulder_offset(b, rot, spine, np.stack([blades, blades], axis=1))
        return trunk(b, root, rot, spine, np.stack([blades, blades], axis=1)), drive

    def motion(r: Reps) -> Motion:
        s = 1 - by_elbow(1 - r.progress.mean(axis=1))
        t, drive = body_at(s, r)
        arms = []
        for side in range(2):
            m = FLIP if side else np.ones(3)
            arms.append(
                arm_to_grip(
                    b, t, side, np.tile(np.array([0, width, level]) * m, (len(s), 1)), axis * m, np.array(hint) * m, ext
                )
            )
        n = len(s)
        hip, bent, ankle = np.zeros((n, 2, 3)), np.zeros((n, 2)), np.full((n, 2), -0.6)
        hip[:, :, 0] = (hips * D + kip * drive)[:, None]
        hip[:, :, 1] = 0.04
        bent[:] = (knee * D + 0.5 * kip * np.clip(drive, 0, 1))[:, None]
        return compose(t, (arms[0], arms[1]), (hip, bent, ankle))

    slow, grind = variant == "strict-slow", variant == "weighted-grind"
    tempo = (
        Tempo((1.4, 2.8), (1.6, 3.6), (0.0, 0.6), (0.0, 0.7), sticking=0.75, reps=(3, 9))
        if slow
        else Tempo((1.3, 2.9), (0.9, 2.4), (0.1, 1.1), (0.0, 0.4), sticking=0.7, reps=(3, 6))
        if grind
        else Tempo((0.45, 0.75), (0.5, 0.9), (0.0, 0.05), (0.0, 0.1), sticking=0.8, reps=(4, 15))
        if kip
        else Tempo((0.7, 1.7), (0.8, 2.3), (0.0, 0.7), (0.0, 0.5), sticking=0.75, reps=(3, 13))
    )
    recipe = Recipe(
        variant if variant == grip or variant not in ("strict-slow",) else f"strict-slow-{grip}",
        motion,
        tempo,
        "bar",
        load=d(8, 30) if grind else 0.0,
        effort=1.6,
        wander=0.4,
        options={
            "body": b,
            "level": level,
            "width": width,
            "axis": axis,
            "swing": abs(rng.normal(0, 0.02)) + (0.03 if kip else 0),
            "give_hz": rng.uniform(5.5, 12),
            "give_damping": rng.uniform(0.06, 0.2),
            "neutral": grip == "neutral",
            "grip": grip,
            "calm": variant == "strict-slow",
            "swing_damping": rng.uniform(0.04, 0.1)
            if kip
            else rng.uniform(0.4, 0.8)
            if variant == "strict-slow"
            else rng.uniform(0.12, 0.55),
        },
        pace=0.75 + 0.25 / max(d.lifter.pace, 0.3) if slow else 1.0,
    )
    _measure(recipe, d.lifter.side)
    return recipe


# MARK: Dips


def tricep_dip(d: Draw, slug: str, variant: str | None = None) -> Recipe:
    variant = variant or d.pick(DIPS)
    if variant == "strict-slow":
        return _pick_tilt(lambda: _dip(d, variant), (d.rng.uniform(6, 9), d.rng.uniform(12, 17)))
    return _dip(d, variant)


def _dip(d: Draw, variant: str) -> Recipe:
    b, rng = d.lifter.body, d.rng
    leaning = variant == "chest-lean" or (variant == "strict-slow" and d.chance(0.5))
    width, level = b.clavicle * d(1.05, 1.5), 1.35
    lock, ext = d(0.985, 0.999), d(-4, 14) * D
    lean_top, lean_low = (d(6, 18) * D, d(24, 46) * D) if leaning else (d(0, 8) * D, d(6, 20) * D)
    ahead_top = d(0.0, 0.05)
    flare = (d(18, 45) if leaning else d(2, 22)) * D
    reach = lock * (b.arm + b.hand)
    top = float(np.sqrt(max(reach**2 - (width - b.clavicle) ** 2 - ahead_top**2, 0.05)))
    # At the bottom the forearm leans back a little and the upper arm is about level.
    recline, level_arm = d(0, 20) * D if leaning else d(6, 28) * D, d(-6, 26) * D
    fore = b.forearm + b.hand
    ahead_low = b.upper_arm * np.cos(level_arm) - fore * np.sin(recline)
    low = b.upper_arm * np.sin(level_arm) + fore * np.cos(recline) + max(0, 1 - d.lifter.depth) * 0.25
    if variant == "strict-slow":
        share = rng.uniform(0.35, 0.85)
        low, ahead_low = top - (top - low) * share, ahead_top + (ahead_low - ahead_top) * share
    knee, hips, turn = d(10, 100), d(-12, 14), d(-12, 12) * D

    def motion(r: Reps) -> Motion:
        s = by_elbow(r.progress.mean(axis=1))
        deep = 1 - s
        blades = np.stack([-0.10 + 0.22 * deep, 0.02 - 0.12 * deep], axis=1)
        both = np.stack([blades, blades], axis=1)
        rot = rot_y(lean_top + (lean_low - lean_top) * deep)
        middle = np.stack([ahead_top + (ahead_low - ahead_top) * deep, 0 * s, level + top - (top - low) * deep], axis=1)
        t = trunk(b, middle - shoulder_offset(b, rot, None, both), rot, None, both)
        arms = []
        axis, hint = np.array([-np.cos(turn), np.sin(turn), 0]), np.array([-np.cos(flare), np.sin(flare), 0.15])
        for side in range(2):
            m = FLIP if side else np.ones(3)
            arms.append(
                arm_to_grip(b, t, side, np.tile(np.array([0, width, level]) * m, (len(s), 1)), axis * m, hint * m, ext)
            )
        n = len(s)
        hip, bent, ankle = np.zeros((n, 2, 3)), np.full((n, 2), knee * D), np.full((n, 2), -0.5)
        hip[:, :, 0] = hips * D
        return compose(t, (arms[0], arms[1]), (hip, bent, ankle))

    slow, assisted = variant == "strict-slow", variant == "assisted"
    tempo = (
        Tempo((1.2, 2.4), (1.5, 3.2), (0.0, 0.4), (0.0, 0.7), begins_at_end=True, sticking=0.35, reps=(3, 10))
        if slow
        else Tempo((0.9, 1.8), (1.0, 2.2), (0.0, 0.4), (0.0, 0.7), begins_at_end=True, sticking=0.3)
        if assisted
        else Tempo((0.5, 1.6), (0.7, 2.2), (0.0, 0.3), (0.0, 0.7), begins_at_end=True, sticking=0.35)
    )
    recipe = Recipe(
        variant,
        motion,
        tempo,
        "dips",
        effort=1.6,
        wander=0.4,
        options={
            "body": b,
            "level": level,
            "width": width,
            "firm": assisted,
            "give_hz": rng.uniform(8, 16),
            "give_damping": rng.uniform(0.05, 0.2),
            "swing": abs(rng.normal(0, 0.015)),
            "calm": True,
            "swing_damping": 0.3,
        },
        pace=0.75 + 0.25 / max(d.lifter.pace, 0.3) if slow else 1.0,
    )
    _measure(recipe, d.lifter.side)
    return recipe
