"""Everything a watch sees in a gym that is not a set. All of it is labelled null.

Many of these are rhythmic on purpose, such as clapping, wiping a bench or swinging on a bar. A detector that
only looks for rhythm fails on them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .kinematics import REF_RATE, rot_x, rot_y, rot_z
from .physics import smooth_noise
from .rig import D, Shape
from .stage import BEHIND, CROSSED, IDLE, ON_HIP, ON_THIGH, ArmSpec, Point, Stage, fidget_arm, pose, walk

Activity = Callable[[Stage, np.random.Generator, float], None]

PHONE = Point(0.30, 0.02, -0.22, -48, (-0.25, 0.45, -1.0), 5)
READ_WATCH = Point(0.27, -0.10, -0.14, pinky=(0.85, 0.0, 0.5), hint=(0.1, 0.7, -1.0))
FOREHEAD = Point(0.17, 0.04, 0.24, -25, (0.3, 1.0, -0.6), 5)
MOUTH = Point(0.15, 0.0, 0.10, -5, (0.3, 0.8, -1.0), 0)
KEYS = Point(0.40, 0.09, -0.36, 55, (-0.4, 0.5, -1.0), 15)
IN_FRONT = Point(0.32, 0.05, -0.28, 5, (-0.3, 0.6, -1.0), 0)


def _pair(stage: Stage, watch: ArmSpec, other: ArmSpec) -> tuple[ArmSpec, ArmSpec]:
    """Orders the watch arm and the other one as left, right."""
    return (watch, other) if stage.lifter.side == 0 else (other, watch)


def _stand(stage: Stage, watch: ArmSpec, other: ArmSpec, **options):
    return pose(stage.lifter, *_pair(stage, watch, other), **options)


def _settle(stage: Stage, target, rng: np.random.Generator, low=0.5, high=1.1) -> None:
    if stage.parts:
        stage.go(target, rng.uniform(low, high), work=0.6)
    else:
        stage.add(target.held(20))


def _until(stage: Stage, seconds: float):
    end = stage.now + seconds
    while stage.now < end - 0.3:
        yield end - stage.now


def _wave(
    stage: Stage,
    rng: np.random.Generator,
    base: ArmSpec,
    other: ArmSpec,
    seconds: float,
    hertz: float,
    change,
    **options,
) -> None:
    """Holds a pose and moves one or more joints of the watch arm in a rhythm. `change(motion, side, phase, on)`."""
    target = _stand(stage, base, other, **options)
    _settle(stage, target, rng)
    n = max(int(seconds * REF_RATE), 40)
    motion = target.held(n)
    t = np.arange(n) / REF_RATE
    phase = 2 * np.pi * np.cumsum(hertz * (1 + 0.10 * smooth_noise(rng, n, 1.0, 1)[:, 0])) / REF_RATE
    on = np.clip(np.minimum(t, t[-1] - t) / 0.25, 0, 1)
    change(motion, stage.lifter.side, phase, on)
    stage.add(motion, 0.9)


# MARK: Standing around


def standing_rest(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    choices = [
        (IDLE, IDLE),
        (ON_HIP, ON_HIP),
        (ON_HIP, IDLE),
        (IDLE, ON_HIP),
        (CROSSED, CROSSED),
        (BEHIND, BEHIND),
        (IN_FRONT, IN_FRONT),
    ]
    for left in _until(stage, seconds):
        watch, other = choices[rng.choice(len(choices), p=[0.38, 0.17, 0.1, 0.1, 0.1, 0.05, 0.1])]
        _settle(
            stage,
            _stand(
                stage,
                fidget_arm(watch, rng),
                fidget_arm(other, rng),
                pitch=rng.uniform(-2, 7),
                yaw=rng.uniform(-15, 15),
            ),
            rng,
            0.6,
            1.6,
        )
        stage.hold(min(rng.uniform(1.5, 9), max(left - 1, 0.4)))


def sitting_rest(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    for left in _until(stage, seconds):
        arm = [ON_THIGH, IN_FRONT, Point(0.36, 0.05, -0.42, 20, (-0.4, 0.8, -0.8)), IDLE][
            rng.choice(4, p=[0.5, 0.2, 0.2, 0.1])
        ]
        _settle(
            stage,
            _stand(stage, fidget_arm(arm, rng), fidget_arm(ON_THIGH, rng), base="seat", pitch=rng.uniform(-3, 32)),
            rng,
            0.8,
            1.6,
        )
        stage.hold(min(rng.uniform(2, 9), max(left - 1, 0.4)))


def walking(
    stage: Stage,
    rng: np.random.Generator,
    seconds: float,
    jog: float = 0.0,
    carrying: bool = False,
    arms=None,
    work: float = 0.7,
) -> None:
    motion, effort, strikes = walk(stage.lifter, rng, seconds, jog=jog, carrying=carrying, arms=arms)
    _settle(stage, motion.at(0), rng, 0.4, 0.8)
    for at, size in strikes:
        stage.nudge(stage.now + at, size)
    stage.add(motion, effort * work / 0.7)


def brisk_walking(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    walking(stage, rng, seconds)


def jogging(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    walking(stage, rng, seconds, jog=1.0)


def phone_walking(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    arm = fidget_arm(PHONE, rng)
    walking(stage, rng, seconds, arms=_pair(stage, arm, None))


def farmers_walk(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    """Carries two dumbbells from one place to another."""
    mass = rng.uniform(6, 34)
    low = _low_reach(stage, rng)
    _settle(stage, low, rng, 0.8, 1.3)
    for side in range(2):
        stage.bring(f"bell{side}", "dumbbell", mass, shelf=0.13)
        stage.grab(side, f"bell{side}")
    stage.effort = max(stage.effort, 1 + mass / 20)
    stage.hold(0.3)
    walking(stage, rng, max(seconds - 3.5, 3), carrying=True, work=1.1)
    stage.go(low, rng.uniform(0.8, 1.3))
    stage.hold(0.15)
    stage.release()
    stage.go(_stand(stage, IDLE, IDLE), 0.9)


def _low_reach(
    stage: Stage,
    rng: np.random.Generator,
    pitch: float | None = None,
    drop: float | None = None,
    out: float = 0.14,
    roll: float | None = None,
):
    """Bent forward with straight arms, as when picking something up."""
    pitch = rng.uniform(25, 62) if pitch is None else pitch
    drop = rng.uniform(0.04, 0.30) if drop is None else drop
    a, roll = pitch * D, rng.uniform(-5, 60) if roll is None else roll
    arm = Shape((np.sin(a + 0.12), out, -np.cos(a + 0.12)), (np.cos(a), -0.3, np.sin(a)), rng.uniform(8, 24), roll)
    return pose(stage.lifter, arm, arm, pitch=pitch, drop=drop)


# MARK: Small tasks


def scrolling_phone(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    base = "seat" if rng.random() < 0.4 else "stand"
    holding = rng.random() < 0.6  # the watch arm holds the phone, or does the scrolling
    watch = fidget_arm(PHONE if holding else replace(PHONE, x=0.33, y=-0.02, roll=25), rng)
    target = _stand(stage, watch, fidget_arm(PHONE if not holding else IDLE, rng), base=base, pitch=rng.uniform(0, 14))
    _settle(stage, target, rng, 0.8, 1.5)
    n = max(int(seconds * REF_RATE), 60)
    motion, side = target.held(n), stage.lifter.side
    flick, k = np.zeros(n), 0
    while k < n:
        width = int(rng.uniform(0.15, 0.4) * REF_RATE)
        stop = min(n, k + width)
        flick[k:stop] += (np.sin(np.linspace(0, np.pi, width)) * rng.uniform(0.3, 1))[: stop - k]
        k += width + int(rng.exponential(0.9) * REF_RATE)
    size = (3 if holding else 9) * D
    motion.extension[:, side] += size * flick
    motion.elbow[:, side] += 0.5 * size * flick
    motion.roll[:, side] += 0.6 * size * flick * rng.choice([-1, 1])
    stage.add(motion, 0.5)


def checking_watch(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    for left in _until(stage, seconds):
        rest = fidget_arm([IDLE, ON_HIP, IN_FRONT][rng.integers(3)], rng)
        _settle(stage, _stand(stage, rest, fidget_arm(IDLE, rng)), rng, 0.4, 1.0)
        stage.hold(min(rng.uniform(0.3, 4), left / 2))
        tapping = rng.random() < 0.5
        other = Point(0.27, -0.06, -0.10, 30, (-0.1, 0.8, -1.0)) if tapping else IDLE
        stage.go(_stand(stage, fidget_arm(READ_WATCH, rng, 0.02), other, spine=(8, 0, 0)), rng.uniform(0.4, 1.0))
        stage.hold(rng.uniform(0.8, 4.5))


def wiping_sweat(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    for left in _until(stage, seconds):
        across = rng.uniform(0.05, 0.11)
        spots = [
            replace(FOREHEAD, y=FOREHEAD.y + k * across, z=FOREHEAD.z + rng.normal(0, 0.03))
            for k in (1, -1, 1, -1)[: rng.integers(2, 5)]
        ]
        for spot in spots:
            stage.go(
                _stand(stage, fidget_arm(spot, rng, 0.01), IDLE, spine=(6, 0, 0)), rng.uniform(0.3, 0.8)
            ) if stage.parts else _settle(stage, _stand(stage, spot, IDLE), rng)
        stage.go(_stand(stage, fidget_arm(IDLE, rng), IDLE), rng.uniform(0.6, 1.2))
        stage.hold(min(rng.uniform(0.5, 4), max(left - 4, 0.3)))


def drinking(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    side, base = stage.lifter.side, "seat" if rng.random() < 0.3 else "stand"
    low = _stand(stage, replace(IN_FRONT, x=0.38, y=0.16, z=-0.42, roll=5), IDLE, base=base)
    _settle(stage, low, rng, 0.8, 1.4)
    stage.bring("bottle", "bottle", rng.uniform(0.35, 1.3), shelf=0.08)
    stage.grab(side, "bottle", turn_stiffness=0.2)
    stage.hold(0.3)
    for left in _until(stage, seconds - 2.5):
        stage.go(_stand(stage, fidget_arm(MOUTH, rng, 0.015), IDLE, base=base, pitch=-2), rng.uniform(0.7, 1.4))
        tip = replace(MOUTH, x=0.20, z=0.17, roll=rng.uniform(5, 35), hint=(0.5, 1.0, -0.3))
        stage.go(_stand(stage, fidget_arm(tip, rng, 0.015), IDLE, base=base, pitch=-6), rng.uniform(0.4, 0.9))
        stage.hold(rng.uniform(0.6, 3.0))
        stage.go(_stand(stage, fidget_arm(IN_FRONT, rng), IDLE, base=base), rng.uniform(0.7, 1.3))
        stage.hold(min(rng.uniform(0.4, 4), max(left - 4, 0.3)))
    stage.go(low, rng.uniform(0.6, 1.1))
    stage.hold(0.12)
    stage.release()
    stage.go(_stand(stage, IDLE, IDLE, base=base), 0.8)


def wrapping_wrists(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    """Winds a wrap round one wrist, watch arm holding still or doing the winding."""
    winding = rng.random() < 0.6
    still = replace(IN_FRONT, x=0.30, y=0.06, roll=rng.uniform(-60, 40))
    target = _stand(stage, still, still, pitch=4)
    _settle(stage, target, rng)
    n, side = max(int(seconds * REF_RATE), 80), stage.lifter.side
    motion, t = target.held(n), np.arange(n) / REF_RATE
    phase = 2 * np.pi * np.cumsum(rng.uniform(0.7, 1.5) * (1 + 0.25 * smooth_noise(rng, n, 1.2, 1)[:, 0])) / REF_RATE
    on = np.clip(np.minimum(t, t[-1] - t) / 0.4, 0, 1) * np.clip(0.8 + 0.7 * smooth_noise(rng, n, 2.0, 1)[:, 0], 0, 1.4)
    mover, holder = (side, 1 - side) if winding else (1 - side, side)
    motion.elbow[:, mover] += 0.16 * on * np.sin(phase)
    motion.shoulder[:, mover] = rot_x(0.12 * on * np.cos(phase)) @ motion.shoulder[:, mover]
    motion.roll[:, mover] += 0.45 * on * np.sin(phase + 0.6)
    motion.extension[:, mover] += 0.3 * on * np.cos(phase)
    motion.roll[:, holder] += 0.08 * on * np.sin(phase + 1)
    stage.add(motion, 0.8)


def adjusting_belt(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    waist = Point(0.13, 0.13, -0.47, 10, (-0.7, 0.8, -0.3), 5)
    for _ in _until(stage, seconds):
        stage_pose = _stand(stage, fidget_arm(waist, rng, 0.03), fidget_arm(waist, rng, 0.03), pitch=rng.uniform(0, 14))
        _settle(stage, stage_pose, rng, 0.3, 0.9)
        if rng.random() < 0.4:  # a hard tug
            tug = _stand(stage, replace(waist, y=waist.y + rng.uniform(0.06, 0.16)), waist, pitch=2)
            stage.go(tug, rng.uniform(0.2, 0.4), work=1.5)
        stage.hold(rng.uniform(0.1, 1.5))


def clapping(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    hertz, size = rng.uniform(2.0, 4.2), rng.uniform(4, 13) * D
    hands = Point(rng.uniform(0.28, 0.4), 0.03, rng.uniform(-0.25, 0.05), rng.uniform(-60, -20), (-0.1, 0.9, -1.0))

    def change(motion, _, phase, on) -> None:
        apart = 1 - np.abs(np.sin(phase / 2)) ** 0.6  # stops dead where the hands meet
        for k in range(2):
            motion.shoulder[:, k] = rot_z(-(1 - apart - 0.3) * size * on * 1.2) @ motion.shoulder[:, k]
            motion.elbow[:, k] -= (1 - apart) * size * 0.4 * on

    _wave(stage, rng, hands, hands, seconds, hertz, change)


def waving(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    raised = Point(0.12, rng.uniform(0.24, 0.42), rng.uniform(0.05, 0.42), rng.uniform(-10, 40), (0.0, 1.0, -0.8))
    size = rng.uniform(8, 24) * D

    def change(motion, side, phase, on) -> None:
        motion.shoulder[:, side] = rot_x(0.4 * size * on * np.sin(phase)) @ motion.shoulder[:, side]
        motion.deviation[:, side] += 0.6 * size * on * np.sin(phase)
        motion.roll[:, side] += 0.7 * size * on * np.sin(phase + 0.3)

    for _ in _until(stage, seconds):
        _wave(stage, rng, raised, IDLE, rng.uniform(1.2, 4), rng.uniform(1.4, 3.2), change)
        _settle(stage, _stand(stage, fidget_arm(IDLE, rng), IDLE), rng)
        stage.hold(rng.uniform(0.4, 3))


def talking(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    for _ in _until(stage, seconds):
        spot = Point(
            rng.uniform(0.18, 0.42),
            rng.uniform(-0.02, 0.28),
            rng.uniform(-0.35, 0.02),
            rng.uniform(-75, 40),
            (-0.3, 0.7, -1.0),
        )
        mirrored = spot if rng.random() < 0.5 else fidget_arm(IDLE, rng)
        _settle(
            stage,
            _stand(stage, fidget_arm(spot, rng), fidget_arm(mirrored, rng), yaw=rng.uniform(-8, 8)),
            rng,
            0.25,
            0.8,
        )
        stage.hold(rng.exponential(0.5))


def typing(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    keys = fidget_arm(KEYS, rng)
    target = _stand(stage, keys, KEYS, base="seat", pitch=rng.uniform(-4, 8))
    _settle(stage, target, rng)
    n, side = max(int(seconds * REF_RATE), 60), stage.lifter.side
    motion, taps, k = target.held(n), np.zeros(n), 0
    while k < n:
        for _ in range(int(rng.integers(3, 28))):
            stop = min(n, k + 7)
            if k >= n:
                break
            taps[k:stop] += np.sin(np.linspace(0, np.pi, 7))[: stop - k] * rng.uniform(0.4, 1)
            k += max(int(rng.uniform(0.09, 0.28) * REF_RATE), 1)
        k += int(rng.exponential(1.2) * REF_RATE)
    motion.extension[:, side] += 2.2 * D * taps
    motion.shoulder[:, side] = rot_z(3 * D * smooth_noise(rng, n, 0.7, 1)[:, 0]) @ motion.shoulder[:, side]
    stage.add(motion, 0.4)


def shaking_out(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    hertz = rng.uniform(2.6, 5.6)  # the faster, the smaller
    loose, rolling = (min(rng.uniform(low, high), 110 / hertz) * D for low, high in ((10, 34), (6, 30)))

    def change(motion, side, phase, on) -> None:
        for k in range(2):
            motion.extension[:, k] += loose * on * np.sin(phase)
            motion.roll[:, k] += rolling * on * np.sin(phase + 0.9)
            motion.elbow[:, k] += 0.35 * loose * on * (1 + np.sin(phase + 0.4))

    arm = Shape((0.12, 0.2, -1), (1, -0.3, 0), rng.uniform(12, 50), rng.uniform(-10, 40))
    for _ in _until(stage, seconds):
        _wave(stage, rng, arm, arm, rng.uniform(0.8, 3.5), hertz * rng.uniform(0.9, 1.1), change)
        stage.hold(rng.uniform(0.2, 2.5))


def rubbing_chalk(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    hands, size = Point(0.30, 0.02, -0.24, -35, (-0.2, 0.9, -1.0)), rng.uniform(5, 13) * D

    def change(motion, side, phase, on) -> None:
        for k, sign in ((side, 1), (1 - side, -1)):
            motion.elbow[:, k] += sign * size * on * np.sin(phase)
            motion.shoulder[:, k] = rot_y(-sign * 0.5 * size * on * np.sin(phase)) @ motion.shoulder[:, k]
            motion.roll[:, k] += 0.8 * size * on * np.cos(phase)

    _wave(stage, rng, hands, hands, seconds, rng.uniform(1.2, 3.0), change)


def wiping_bench(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    """Long strokes over the pad with a towel. The nearest thing to a set that is not one."""
    size, pitch = rng.uniform(8, 20) * D, rng.uniform(35, 62)
    a = pitch * D
    arm = Shape(
        (np.sin(a + 0.4), 0.06, -np.cos(a + 0.4)),
        (np.cos(a), -0.4, np.sin(a)),
        rng.uniform(20, 55),
        rng.uniform(40, 80),
    )

    def change(motion, side, phase, on) -> None:
        motion.shoulder[:, side] = (
            rot_x(size * on * np.sin(phase)) @ rot_y(-0.5 * size * on * np.cos(0.5 * phase)) @ motion.shoulder[:, side]
        )
        motion.elbow[:, side] += 0.4 * size * on * np.cos(phase)

    brace = replace(arm, elbow=8)
    for _ in _until(stage, seconds):
        _wave(stage, rng, arm, brace, rng.uniform(2, 6), rng.uniform(0.7, 1.7), change, pitch=pitch, drop=0.08)
        stage.hold(rng.uniform(0.2, 1.5))


def tying_shoes(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    for _ in _until(stage, seconds):
        arm = Point(
            rng.uniform(0.18, 0.32),
            rng.uniform(0.0, 0.1),
            -rng.uniform(0.46, 0.54),
            rng.uniform(-30, 40),
            (0.0, 1.0, 0.2),
        )
        target = _stand(stage, arm, fidget_arm(arm, rng, 0.02), pitch=rng.uniform(58, 74), drop=rng.uniform(0.28, 0.36))
        _settle(stage, target, rng, 0.25, 0.8)
        stage.hold(rng.exponential(0.35))
    stage.go(_stand(stage, IDLE, IDLE), rng.uniform(0.9, 1.4))


# MARK: Stretching and moving


def stretching(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    poses = {
        "across": (Shape((1, -0.75, 0.0), (0, -1, 0.1), 12, 20), Point(0.20, -0.12, -0.04, 0, (0.4, 0.6, -1.0))),
        "overhead": (Shape((0.1, 0.1, 1), (-1, -0.4, 0), 132, 0), Point(-0.02, -0.12, 0.28, 0, (0.2, 0.9, 0.8))),
        "chest": (Shape((-0.45, 1, -0.05), (1, 0, 0.1), 10, -20), Shape((-0.45, 1, -0.05), (1, 0, 0.1), 10, -20)),
        "side": (Shape((0.1, -0.15, 1), (0, -1, 0.2), 18, 10), ON_HIP),
        "toes": (Shape((1, 0.05, -0.3), (0.2, -0.3, 1), 6, 60), Shape((1, 0.05, -0.3), (0.2, -0.3, 1), 6, 60)),
        "wrist": (
            Shape((1, 0.05, -0.1), (0, -0.4, 1), 5, 70, extension=60),
            Point(0.42, -0.10, -0.06, 0, (0.0, 0.8, -1.0)),
        ),
    }
    for left in _until(stage, seconds):
        name = str(rng.choice(list(poses)))
        watch, other = poses[name]
        if rng.random() < 0.4:
            watch, other = other, watch
        lean = {"toes": rng.uniform(55, 80), "side": 2}.get(name, 0)
        target = _stand(
            stage,
            fidget_arm(watch, rng, 0.02),
            fidget_arm(other, rng, 0.02),
            pitch=lean,
            spine=(0, 12 if name == "side" else 0, 0),
        )
        _settle(stage, target, rng, 0.8, 1.8)
        stage.hold(min(rng.uniform(2, 8), max(left - 1.2, 0.5)), work=1.1)
        if rng.random() < 0.5:
            _settle(stage, _stand(stage, fidget_arm(IDLE, rng), IDLE), rng, 0.7, 1.3)


def arm_circles(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    """Warm-up circles. As rhythmic as any set, with the arm going all the way round."""
    big, backwards = rng.random() < 0.5, rng.choice([-1, 1])
    arm = Shape((0.05, 1, 0.0), (1, 0, 0), 6, 15) if not big else Shape((0.05, 0.25, -1), (1, -0.2, 0), 8, 15)
    size, hertz = (1.0, rng.uniform(0.4, 0.9)) if big else (rng.uniform(8, 22) * D, rng.uniform(0.8, 1.8))
    target = _stand(stage, arm, arm)
    _settle(stage, target, rng)
    n = max(int(seconds * REF_RATE), 80)
    motion, t = target.held(n), np.arange(n) / REF_RATE
    phase = backwards * 2 * np.pi * hertz * t
    on = np.clip(np.minimum(t, t[-1] - t) / 0.6, 0, 1)
    for k in range(2):
        if big:
            whole = np.floor(hertz * t[-1])
            progress = t / t[-1]
            progress = progress - np.sin(2 * np.pi * progress) / (2 * np.pi) * 0.6
            motion.shoulder[:, k] = rot_y(-backwards * 2 * np.pi * whole * progress) @ motion.shoulder[:, k]
        else:
            motion.shoulder[:, k] = (
                rot_x(size * on * np.sin(phase)) @ rot_z(size * on * np.cos(phase)) @ motion.shoulder[:, k]
            )
    stage.add(motion, 0.9)


def sit_and_stand(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    for _ in _until(stage, seconds):
        stage_pose = _stand(
            stage, fidget_arm(ON_THIGH, rng), fidget_arm(ON_THIGH, rng), base="seat", pitch=rng.uniform(2, 25)
        )
        if stage.parts:
            forward = _stand(
                stage, replace(ON_THIGH, x=0.36), ON_THIGH, base="stand", pitch=rng.uniform(32, 48), drop=0.28
            )
            stage.go(forward, rng.uniform(0.5, 0.9))
            stage.go(stage_pose, rng.uniform(0.5, 0.9))
        else:
            stage.add(stage_pose.held(20))
        stage.hold(rng.uniform(0.5, 5))
        stage.go(
            _stand(stage, replace(ON_THIGH, x=0.36), ON_THIGH, base="stand", pitch=rng.uniform(32, 48), drop=0.28),
            rng.uniform(0.4, 0.8),
        )
        stage.go(_stand(stage, fidget_arm(IDLE, rng), fidget_arm(IDLE, rng)), rng.uniform(0.6, 1.1))
        stage.hold(rng.uniform(0.5, 4))


def talking_on_phone(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    ear = Point(0.03, 0.12, 0.17, -30, (0.4, 0.7, -1.0))
    if rng.random() < 0.5:
        walking(stage, rng, seconds, arms=_pair(stage, fidget_arm(ear, rng, 0.01), None))
        return
    for left in _until(stage, seconds):
        _settle(
            stage,
            _stand(stage, fidget_arm(ear, rng, 0.012), fidget_arm(IDLE, rng), yaw=rng.uniform(-20, 20)),
            rng,
            0.6,
            1.4,
        )
        stage.hold(min(rng.uniform(1.5, 6), max(left - 1, 0.4)))


# MARK: Handling equipment


def loading_plates(stage: Stage, rng: np.random.Generator, seconds: float, unloading: bool = False) -> None:
    """Takes plates from a stand, turns, and pushes them onto a bar, or the other way round."""
    side = stage.lifter.side
    for index, _ in enumerate(_until(stage, seconds)):
        mass = float(rng.choice([2.5, 5, 10, 15, 20], p=[0.15, 0.2, 0.3, 0.15, 0.2]))
        pitch = rng.uniform(20, 58)
        stand_low = _low_reach(
            stage, rng, pitch, rng.uniform(0.05, 0.25), out=rng.uniform(-0.05, 0.1), roll=rng.uniform(-20, 30)
        )
        reach = Point(
            rng.uniform(0.38, 0.52),
            rng.uniform(-0.05, 0.12),
            rng.uniform(-0.42, -0.02),
            rng.uniform(-30, 30),
            (-0.2, 0.7, -1.0),
        )
        both = rng.random() < 0.6
        on_bar = _stand(stage, reach, reach if both else IDLE, pitch=rng.uniform(5, 25), yaw=rng.uniform(-70, 70))
        first, second = (on_bar, stand_low) if unloading else (stand_low, on_bar)
        _settle(stage, first, rng, 0.8, 1.5)
        name = stage.bring(f"plate{index}", "plate", mass, size=0.10 + 0.006 * mass, repark=False)
        stage.effort = max(stage.effort, 1 + mass / 20)
        stage.grab(side, name)
        stage.hold(rng.uniform(0.15, 0.5))
        carry = _stand(stage, IN_FRONT, IN_FRONT if both else IDLE, pitch=4, yaw=rng.uniform(-30, 30))
        stage.go(carry, rng.uniform(0.6, 1.1), work=1.4)
        if rng.random() < 0.6:
            walking(
                stage, rng, rng.uniform(1, 3), carrying=True, arms=_pair(stage, IN_FRONT, IN_FRONT if both else None)
            )
        stage.go(second, rng.uniform(0.7, 1.3), work=1.4)
        if not unloading:
            slide = _stand(stage, replace(reach, y=reach.y - 0.10), reach if both else IDLE, pitch=15, yaw=10)
            stage.go(slide, rng.uniform(0.3, 0.6), work=1.4)
        stage.nudge(stage.now, rng.uniform(0.002, 0.008))
        stage.hold(rng.uniform(0.1, 0.4))
        stage.release(name)
        stage.hold(rng.uniform(0.1, 0.8))
    stage.go(_stand(stage, IDLE, IDLE), rng.uniform(0.7, 1.2))


def unloading_plates(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    loading_plates(stage, rng, seconds, unloading=True)


def moving_dumbbells(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    """Picks dumbbells up and puts them back, without a set in between."""
    for index, left in enumerate(_until(stage, seconds)):
        mass = rng.uniform(3, 28)
        low = _low_reach(stage, rng)
        _settle(stage, low, rng, 0.8, 1.4)
        hands = (0, 1) if rng.random() < 0.6 else (stage.lifter.side,)
        for side in hands:
            stage.bring(f"bell{index}{side}", "dumbbell", mass, shelf=0.13)
            stage.grab(side, f"bell{index}{side}")
        stage.effort = max(stage.effort, 1 + mass / 18)
        stage.hold(rng.uniform(0.15, 0.5))
        stage.go(_stand(stage, fidget_arm(IDLE, rng), fidget_arm(IDLE, rng)), rng.uniform(0.7, 1.3), work=1.3)
        if rng.random() < 0.5:
            walking(stage, rng, rng.uniform(1.5, 4), carrying=True, work=1.1)
        stage.hold(min(rng.uniform(0.3, 3), left / 3), work=1.1)
        stage.go(low, rng.uniform(0.7, 1.3), work=1.2)
        stage.hold(0.15)
        for side in hands:
            stage.release(f"bell{index}{side}")
        stage.hold(rng.uniform(0.1, 0.5))
        stage.go(_stand(stage, IDLE, IDLE), rng.uniform(0.7, 1.2))
        stage.hold(rng.uniform(0.3, 2))


def holding_dumbbells(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    """Ready to start, but never starting: bells at the shoulders, at the sides, or at the chest."""
    mass = rng.uniform(4, 22)
    low = _low_reach(stage, rng)
    _settle(stage, low, rng, 0.8, 1.3)
    for side in range(2):
        stage.bring(f"bell{side}", "dumbbell", mass, shelf=0.13)
        stage.grab(side, f"bell{side}")
    stage.effort = max(stage.effort, 1 + mass / 14)
    stage.hold(0.3)
    ready = [
        Point(0.06, 0.32, 0.06, 40, (0.3, 1.0, -1.0)),
        Shape((0.05, 0.15, -1), (1, -0.2, 0), 18, 10),
        Shape((0.05, 0.12, -1), (1, 0, 0), 92, -40),
    ][rng.integers(3)]
    stage.go(_stand(stage, ready, ready), rng.uniform(0.8, 1.4), work=1.3)
    stage.hold(max(seconds - 5, 2), work=1.5)
    stage.go(low, rng.uniform(0.9, 1.4), work=1.2)
    stage.hold(0.15)
    stage.release()
    stage.go(_stand(stage, IDLE, IDLE), 0.9)


STANDING_REST: dict[str, tuple[Activity, float]] = {
    "standing-rest": (standing_rest, 0.3),
    "walking": (brisk_walking, 0.2),
    "checking-watch": (checking_watch, 0.12),
    "wiping-sweat": (wiping_sweat, 0.08),
    "phone": (scrolling_phone, 0.1),
    "shaking-out": (shaking_out, 0.07),
    "sitting-rest": (sitting_rest, 0.08),
    "talking": (talking, 0.05),
}

ACTIVITIES: dict[str, Activity] = {
    "standing-rest": standing_rest,
    "sitting-rest": sitting_rest,
    "walking": brisk_walking,
    "jogging": jogging,
    "phone-walking": phone_walking,
    "farmers-walk": farmers_walk,
    "scrolling-phone": scrolling_phone,
    "talking-on-phone": talking_on_phone,
    "checking-watch": checking_watch,
    "wiping-sweat": wiping_sweat,
    "drinking": drinking,
    "wrapping-wrists": wrapping_wrists,
    "adjusting-belt": adjusting_belt,
    "clapping": clapping,
    "waving": waving,
    "talking": talking,
    "typing": typing,
    "shaking-out": shaking_out,
    "rubbing-chalk": rubbing_chalk,
    "wiping-bench": wiping_bench,
    "tying-shoes": tying_shoes,
    "stretching": stretching,
    "arm-circles": arm_circles,
    "sit-and-stand": sit_and_stand,
    "loading-plates": loading_plates,
    "unloading-plates": unloading_plates,
    "moving-dumbbells": moving_dumbbells,
    "holding-dumbbells": holding_dumbbells,
}


def rest(stage: Stage, rng: np.random.Generator, seconds: float) -> str:
    """What someone does right after a set."""
    names = list(STANDING_REST)
    shares = np.array([share for _, share in STANDING_REST.values()])
    name = str(rng.choice(names, p=shares / shares.sum()))
    STANDING_REST[name][0](stage, rng, seconds)
    return name
