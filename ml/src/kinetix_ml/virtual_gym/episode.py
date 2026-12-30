"""Whole episodes: arriving, setting up, the set with its fatigue, putting things back, and resting.

`null` episodes come from the same world. That includes holding a plank, hanging from the bar and standing under
a loaded bar, which look exactly like the first second of a set.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..datasets import SAMPLE_RATE
from . import daily
from .anthropometry import Lifter
from .kinematics import REF_RATE, Motion, legs_to_feet
from .lifts import draw_recipe
from .model import Cable
from .physics import Plan, Unstable, run
from .rig import D, Draw, Recipe, Shape
from .sensor import SensorErrors, core_motion
from .stage import IDLE, IN_LAP, Point, Stage, pose
from .tempo import Reps, minimum_jerk, perform

SETTLE = 1.0  # seconds dropped from the start, while the strap springs take up the watch's weight
WOOD, PAD, STEEL = "0.55 0.42 0.3 1", "0.2 0.21 0.25 1", "0.72 0.74 0.78 1"


@dataclass
class Episode:
    name: str  # the exercise, or the null activity
    variant: str
    is_lift: bool
    plan: Plan
    start: float = 0.0  # seconds, the first movement of the set, or getting into a hold
    stop: float = 0.0  # the end of the last rep, or of the hold
    reps: int = 0
    options: dict = field(default_factory=dict)


@dataclass
class Recorded:
    """What a Kinetix Watch would have saved."""

    channels: np.ndarray  # [T, 9] at 50 Hz in the canonical frame
    name: str
    variant: str
    is_lift: bool
    start: float  # seconds from the first sample
    stop: float
    reps: int


# Which way gravity points along the forearm while the hand holds the body up. Past 75 degrees someone has fallen.
STAYS_UPRIGHT = {"push-up": 1.0, "tricep-dip": 1.0, "pull-up": -1.0}


# MARK: Set-up and put-down


def _still(recipe: Recipe, level: float, **shift) -> Motion:
    return recipe.motion(Reps.still(level, 0.05), **shift).at(0)


def _moved(p: Motion, shift, lifter: Lifter | None = None, feet: np.ndarray | None = None, hint=None) -> Motion:
    """The same pose somewhere else. With `feet` the legs bend to make up for it."""
    p = replace(p, root_pos=p.root_pos + np.asarray(shift, float))
    if feet is not None and lifter is not None:
        p.hip, p.knee, p.ankle = legs_to_feet(lifter.body, p.root_pos, p.root_rot, feet, 0.3, hint)
    return p


def _arrive(stage: Stage, rng: np.random.Generator, seconds: float) -> None:
    """Whatever comes before a set: walking over, standing about, or fiddling with something."""
    kind = rng.choice(4, p=[0.5, 0.25, 0.15, 0.1])
    stage.add(pose(stage.lifter, IDLE, IDLE).held(int(0.3 * REF_RATE)))
    if kind == 0:
        daily.walking(stage, rng, seconds)
    elif kind == 1:
        daily.standing_rest(stage, rng, seconds)
    elif kind == 2:
        daily.shaking_out(stage, rng, min(seconds, 3))
    else:
        daily.adjusting_belt(stage, rng, min(seconds, 3))


def _bench(stage: Stage, incline: float) -> None:
    """The bench, for the pictures."""
    b = stage.lifter.body
    from .kinematics import rot_y

    length = b.lumbar + b.thorax + 0.16 * b.height
    along = rot_y(-(np.pi / 2 - incline))
    centre = np.array([0, 0, 0.43]) + along @ np.array([-0.045, 0, length / 2])
    stage.scenery.tilted.append((centre, np.array([0.035, 0.14, length / 2]), along, PAD))
    stage.scenery.boxes.append((np.array([0.12, 0, 0.385]), np.array([0.18, 0.15, 0.035]), PAD))
    stage.scenery.boxes.append((np.array([0.05, 0, 0.17]), np.array([0.05, 0.05, 0.18]), "0.3 0.31 0.35 1"))


def _seat(stage: Stage, height: float = 0.47) -> None:
    stage.scenery.boxes.append(
        (np.array([-0.02, 0, height / 2 - 0.01]), np.array([0.18, 0.18, height / 2 - 0.02]), PAD)
    )


def _sit(stage: Stage, watch: Shape | Point = IN_LAP, pitch: float = 8) -> Motion:
    return pose(stage.lifter, watch, watch, base="seat", pitch=pitch)


def _with_rack(stage: Stage, recipe: Recipe, r: Reps, rng: np.random.Generator) -> float:
    """A loaded bar on hooks: get under it, lift it out, and rack it again after the set."""
    first, final = recipe.motion(r).at(0), None
    level = float(r.progress[0, 0])
    kind = recipe.options.get("bar", "barbell")
    lying, sitting = recipe.posture == "bench", recipe.posture == "seat"
    on_back = recipe.kit == "backrack"
    if lying:
        _bench(stage, recipe.options["incline"])
        rest = _still(recipe, level, shift=recipe.options["rack_shift"])
    elif sitting:
        _seat(stage)
        rest = _still(recipe, level, shift=(0.05, 0.0, -0.04))
    else:
        step_back = rng.uniform(0.15, 0.4) if on_back else rng.uniform(0.0, 0.3)
        rest = _moved(first, (step_back, 0, -rng.uniform(0.035, 0.06)), stage.lifter, recipe.feet + [step_back, 0, 0])
    if lying or sitting:
        stage.go(_sit(stage), rng.uniform(0.9, 1.5))
        stage.hold(rng.uniform(0.2, 1.5))
        stage.go(rest, rng.uniform(1.3, 2.3))
    else:
        stage.go(rest, rng.uniform(1.0, 1.9))
    size = 0.225 if kind == "barbell" and recipe.load > 60 else 0.115 + 0.0011 * recipe.load
    stage.bring("bar", kind, recipe.load, hooks=True, size=size)
    stage.hold(rng.uniform(0.2, 1.2))
    for side in range(2):
        stage.grab(side, "bar", turn_stiffness=0.25)
    if on_back:
        stage.grab(2, "bar")
    stage.hold(rng.uniform(0.25, 0.7), work=1.0)

    def carry(target: Motion) -> None:
        if lying or sitting or abs(target.root_pos[0, 0] - stage.last.root_pos[0, 0]) < 0.05:
            stage.go(target, rng.uniform(0.6, 1.3), work=1.3)
            return
        # Up and out of the hooks first, then a step or two.
        away = target.root_pos[0, 0] - stage.last.root_pos[0, 0]
        lifted = _moved(first, (stage.last.root_pos[0, 0] - first.root_pos[0, 0], 0, 0))
        if away < 0:
            stage.go(lifted, rng.uniform(0.4, 0.8), work=1.4)
        for step in range(steps := int(rng.integers(1, 3))):
            stage.nudge(stage.now + 0.45, rng.uniform(0.001, 0.003))
            stage.go(
                _moved(first, (step_back * (1 - (step + 1) / steps if away < 0 else (step + 1) / steps), 0, 0)),
                rng.uniform(0.45, 0.8),
                work=1.2,
            )

    carry(first)
    begin = stage.now
    motion = recipe.motion(r)
    stage.add(motion, r.work)
    final = motion.at(-1)
    if not (lying or sitting):
        carry(_moved(final, (step_back, 0, 0)))
    stage.go(rest, rng.uniform(0.5, 1.1), work=1.4)
    stage.nudge(stage.now, rng.uniform(0.001, 0.005))
    stage.hold(rng.uniform(0.1, 0.4))
    stage.release()
    stage.hold(rng.uniform(0.1, 0.5))
    if lying or sitting:
        stage.go(_sit(stage), rng.uniform(0.9, 1.6))
        stage.hold(rng.uniform(0.2, 1.0))
    return begin


def _from_floor(stage: Stage, recipe: Recipe, r: Reps, rng: np.random.Generator) -> float:
    first = recipe.motion(r).at(0)
    if recipe.options.get("straight_from_floor"):
        low = first
    else:
        from .kinematics import Arm, hand_pose, trunk

        t = trunk(stage.lifter.body, first.root_pos, first.root_rot, first.spine, first.clavicle)
        arm = Arm(*(getattr(first, name)[:, 0] for name in Arm.__dataclass_fields__))
        drop = hand_pose(stage.lifter.body, t, 0, arm)[1][0, 2] - 0.225
        low = _moved(first, (0, 0, -max(drop, 0)), stage.lifter, recipe.feet)
    stage.go(low, rng.uniform(1.0, 2.0))
    stage.bring("bar", "barbell", recipe.load, on_floor=True, size=0.225)
    stage.hold(rng.uniform(0.3, 1.6))
    for side in range(2):
        stage.grab(side, "bar", turn_stiffness=0.25, give=0.03)  # a hook grip gives when the plates land
    stage.hold(rng.uniform(0.2, 0.6), work=1.1)
    if low is not first:
        stage.go(first, rng.uniform(0.7, 1.3), work=1.6)
    begin = stage.now
    motion = recipe.motion(r)
    stage.add(motion, r.work)
    if low is not first:
        stage.go(low, rng.uniform(0.7, 1.4), work=1.2)
    stage.hold(rng.uniform(0.05, 0.4))
    stage.release()
    stage.hold(rng.uniform(0.1, 0.6))
    return begin


def _with_dumbbells(stage: Stage, recipe: Recipe, r: Reps, rng: np.random.Generator) -> float:
    motion = recipe.motion(r)
    first, level = motion.at(0), float(r.progress[0, 0])
    low = daily._low_reach(stage, rng, roll=rng.uniform(-5, 65))
    stage.go(low, rng.uniform(0.8, 1.6))
    for side in recipe.hands:
        stage.bring(f"bell{side}", "dumbbell", recipe.load, shelf=0.13)
        stage.grab(side, f"bell{side}", turn_stiffness=0.35)
    stage.hold(rng.uniform(0.2, 0.7))
    carried = tuple(replace(IDLE, elbow=12) for _ in range(2))
    lying, sitting = recipe.posture == "bench", recipe.posture == "seat"
    if lying or sitting:
        stage.go(pose(stage.lifter, *carried), rng.uniform(0.7, 1.2), work=1.3)
        _bench(stage, recipe.options["incline"]) if lying else _seat(stage)
        on_thighs = pose(stage.lifter, IN_LAP, IN_LAP, base="seat", pitch=6)
        stage.go(on_thighs, rng.uniform(0.9, 1.5), work=1.2)
        stage.hold(rng.uniform(0.2, 1.2))
        if lying or level > 0.5:
            stage.go(_still(recipe, 0.06), rng.uniform(1.0, 1.7), work=1.5)
            stage.hold(rng.uniform(0.0, 0.5), work=1.2)
        stage.go(first, rng.uniform(0.6, 1.3), work=1.5)
    else:
        if rng.random() < 0.6:
            stage.go(pose(stage.lifter, *carried), rng.uniform(0.7, 1.2), work=1.3)
            stage.hold(rng.uniform(0.0, 1.0))
        stage.go(first, rng.uniform(0.7, 1.4), work=1.3)
    begin = stage.now
    stage.add(motion, r.work)
    for at, _ in r.turns:
        if recipe.options.get("step"):
            stage.nudge(begin + at - 0.1, 0.15 * recipe.options["step"] * rng.uniform(0.5, 1.4))
    if lying and rng.random() < 0.18:  # drops them beside the bench
        stage.go(_still(recipe, 0.05), rng.uniform(0.5, 0.9))
        for side in recipe.hands:
            stage.items[f"bell{side}"]["repark"] = False
        stage.release()
        stage.nudge(stage.now + 0.3, 0.002)
        stage.go(_sit(stage), rng.uniform(1.0, 1.6))
        return begin
    if lying or sitting:
        if lying:
            stage.go(_still(recipe, 0.06), rng.uniform(0.6, 1.1), work=1.1)
        stage.go(on_thighs, rng.uniform(0.9, 1.5), work=1.2)
        stage.hold(rng.uniform(0.2, 1.0))
    stage.go(pose(stage.lifter, *carried), rng.uniform(0.7, 1.3), work=1.2)
    stage.hold(rng.uniform(0.0, 0.8))
    stage.go(low, rng.uniform(0.7, 1.4), work=1.1)
    stage.nudge(stage.now, rng.uniform(0.001, 0.004))
    stage.hold(0.15)
    stage.release()
    stage.hold(rng.uniform(0.05, 0.4))
    return begin


def _with_one_bell(stage: Stage, recipe: Recipe, r: Reps, rng: np.random.Generator) -> float:
    """One weight in both hands. One hand picks it up and the other joins, or both take it off the floor."""
    motion, kind = recipe.motion(r), recipe.options.get("item", "dumbbell")
    first = motion.at(0)
    if recipe.options.get("from_floor"):
        close = Point(rng.uniform(0.05, 0.12), 0.04, -0.62, pinky=(0, 1, 0), hint=(-0.8, 0.7, 0.2))
        pitch = rng.uniform(48, 62)
        low = pose(stage.lifter, close, close, pitch=pitch, drop=rng.uniform(0.2, 0.3))
        stage.go(low, rng.uniform(0.9, 1.6))
        stage.bring("bell", kind, recipe.load, shelf=0.12, size=0.0, seat=None, upright=True)
        stage.hold(rng.uniform(0.2, 0.8))
        for side in range(2):
            stage.grab(side, "bell", turn_stiffness=0.12)
        stage.hold(rng.uniform(0.1, 0.4))
        stage.go(first, rng.uniform(0.5, 0.9), work=1.4)
        begin = stage.now
        stage.add(motion, r.work)
        stage.go(low, rng.uniform(0.6, 1.1), work=1.2)
    else:
        picker = int(rng.integers(2))
        low = daily._low_reach(stage, rng, roll=rng.uniform(-5, 40))
        stage.go(low, rng.uniform(0.8, 1.5))
        stage.bring("bell", kind, recipe.load, size=0.0, seat=_hang_between(stage.lifter, first, picker, kind))
        stage.grab(picker, "bell", turn_stiffness=0.35)
        stage.hold(rng.uniform(0.2, 0.6))
        if recipe.posture == "seat":
            _seat(stage)
            stage.go(pose(stage.lifter, IN_LAP, IN_LAP, base="seat", pitch=6), rng.uniform(1.0, 1.6), work=1.2)
            stage.hold(rng.uniform(0.2, 1.0))
        stage.go(first, rng.uniform(0.9, 1.6), work=1.4)
        stage.release("bell")
        for side in range(2):  # between two hands it hangs and tilts as it likes
            stage.grab(side, "bell", turn_stiffness=0.08)
        begin = stage.now
        stage.add(motion, r.work)
        stage.release("bell")
        stage.grab(picker, "bell", turn_stiffness=0.35)
        if recipe.posture == "seat":
            stage.go(pose(stage.lifter, IN_LAP, IN_LAP, base="seat", pitch=6), rng.uniform(1.0, 1.6), work=1.2)
        stage.go(low, rng.uniform(0.9, 1.6), work=1.1)
    stage.hold(0.15)
    stage.release()
    stage.hold(rng.uniform(0.05, 0.4))
    return begin


def _hang_between(lifter: Lifter, at: Motion, side: int, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Where a weight hangs that both hands hold together, in the frame of one of them."""
    from .kinematics import Arm, hand_pose, rot_x, trunk

    t = trunk(lifter.body, at.root_pos, at.root_rot, at.spine, at.clavicle)
    hands = []
    for k in range(2):
        arm = Arm(*(getattr(at, name)[:, k] for name in Arm.__dataclass_fields__))
        _, grip, rot = hand_pose(lifter.body, t, k, arm)
        hands.append((grip[0], rot[0]))
    middle = (hands[0][0] + hands[1][0]) / 2
    upright = np.eye(3) if kind == "kettlebell" else rot_x(np.pi / 2)
    centre = middle - np.array([0, 0, 0.0 if kind == "kettlebell" else 0.06])
    pos, rot = hands[side]
    return rot.T @ (centre - pos), rot.T @ upright


def _with_cable(stage: Stage, recipe: Recipe, r: Reps, rng: np.random.Generator) -> float:
    motion, o = recipe.motion(r), recipe.options
    first = motion.at(0)
    seated = recipe.posture == "seat"
    hint = np.array([0.4, 0.25, 1.0]) if seated else None
    near = _moved(first, o["grab_shift"], stage.lifter, recipe.feet, hint)
    if seated:
        _seat(stage, 0.36 if "small" in o else 0.47)
        if "small" in o:
            stage.go(_sit(stage, Point(0.42, 0.1, -0.32, 20)), rng.uniform(0.9, 1.5))
    stage.go(near, rng.uniform(0.9, 1.6))
    pulley = np.array(o["pulley"], float)
    if o["handles"] == "latbar":
        stage.bring("handle", "latbar", 3.0, size=max(o["width"] + 0.08, 0.1), cable=Cable(pulley, recipe.load))
        names = ["handle", "handle"]
    else:
        names = ["rope0", "rope1"]
        for k, sign in enumerate((0.03, -0.03)):
            stage.bring(names[k], "handle", 0.35, cable=Cable(pulley + [0, sign, 0], recipe.load))
    stage.hold(rng.uniform(0.1, 0.8))
    for side in range(2):
        stage.grab(side, names[side], turn_stiffness=0.15)
    stage.hold(rng.uniform(0.1, 0.4))
    stage.go(first, rng.uniform(0.5, 1.2), work=1.2)
    begin = stage.now
    stage.add(motion, r.work)
    stage.go(near, rng.uniform(0.4, 1.0), work=1.0)
    stage.hold(rng.uniform(0.05, 0.3))
    stage.release()
    stage.hold(rng.uniform(0.0, 0.5))
    return begin


def _get_down(stage: Stage, recipe: Recipe, rng: np.random.Generator) -> None:
    """From standing to the top of a push-up. The hands meet the floor before the feet go back."""
    crouch = recipe.options["crouch"]
    for centre, half in recipe.options["platform"]:
        low = max(centre[2], 0.02)
        stage.scenery.boxes.append((np.array([centre[0], 0, low / 2]), np.array([0.12, half, low / 2]), WOOD))
    if recipe.options["feet_z"]:
        z = recipe.options["feet_z"]
        stage.scenery.boxes.append((np.array([-0.05, 0, z / 2]), np.array([0.2, 0.3, z / 2]), WOOD))
    down = crouch(np.zeros(1)).at(0)
    kneel = pose(
        stage.lifter,
        Point(0.3, 0.12, -0.5, 60),
        Point(0.3, 0.12, -0.5, 60),
        pitch=rng.uniform(35, 55),
        drop=rng.uniform(0.25, 0.4),
        x=float(down.root_pos[0, 0]) - 0.15,
    )
    if rng.random() < 0.6:
        stage.go(kneel, rng.uniform(0.6, 1.1))
    stage.go(down, rng.uniform(0.6, 1.2))
    for side in range(2):
        stage.bring(f"floor{side}", "fixed")
        stage.grab(side, f"floor{side}", turn_stiffness=0.6, give=float(rng.uniform(0.012, 0.03)))
    stage.nudge(stage.now, rng.uniform(0.002, 0.006))
    stage.hold(rng.uniform(0.05, 0.8))
    stage.add(crouch(minimum_jerk(int(rng.uniform(0.7, 1.5) * REF_RATE))), 1.2)


def _get_up(stage: Stage, recipe: Recipe, rng: np.random.Generator) -> None:
    crouch = recipe.options["crouch"]
    back = crouch(1 - minimum_jerk(int(rng.uniform(0.6, 1.4) * REF_RATE)))
    stage.go(back.at(0), 0.2)
    stage.add(back, 1.0)
    stage.hold(rng.uniform(0.0, 0.8))
    stage.release()
    stage.go(pose(stage.lifter, IDLE, IDLE, x=float(back.root_pos[-1, 0]) - 0.1), rng.uniform(0.9, 1.7))


def _on_floor(stage: Stage, recipe: Recipe, r: Reps, rng: np.random.Generator) -> float:
    _get_down(stage, recipe, rng)
    soft_from = stage.now
    stage.go(recipe.motion(r).at(0), 0.3)
    begin, hop = stage.now, recipe.options["hop"]
    stage.add(recipe.motion(r), r.work)
    if hop:
        stage.touch["hands_touch"] = True
        flight = 2 * np.sqrt(2 * hop / 9.81)
        regrips = []
        for at, level in r.turns:
            if level > 0.5:
                regrips.append((begin + at - 0.05, begin + at - 0.05 + flight))
        for held in [h for h in stage.held if h.item.startswith("floor")]:
            held.stop, resume = regrips[0][0], [b for _, b in regrips]
            for index, back in enumerate(resume):
                until = regrips[index + 1][0] if index + 1 < len(regrips) else np.inf
                stage.held.append(type(held)(held.side, held.item, back, until, dict(held.options)))
    stage.soft.append((soft_from, stage.now))
    stage.touch["knees_touch" if recipe.options["knees"] else "feet_touch"] = True
    _get_up(stage, recipe, rng)
    return begin


def _take_the_bar(stage: Stage, recipe: Recipe, rng: np.random.Generator, level: float) -> float:
    o = recipe.options
    dips = recipe.kit == "dips"
    stage.soft_give = rng.uniform(0.038, 0.058) if dips else stage.soft_give
    stage.swing_damping = o["swing_damping"]
    if dips:
        entry = _still(recipe, rng.uniform(0.3, 0.75))
    else:
        entry = _still(recipe, rng.uniform(0.04, 0.14))
        # The legs trail the jump, which starts a swing. Strict lifters step up from a box and hang still.
        entry.hip[:, :, 0] += 0.03 if o["calm"] else rng.uniform(0.0, 0.3) + 4 * o["swing"]
    ready = pose(
        stage.lifter,
        *([Point(0.12, 0.2, 0.3, 30, (0.3, 1.0, -0.5))] * 2 if not dips else [Point(0.2, 0.3, -0.35, 10)] * 2),
        drop=rng.uniform(0.02, 0.12),
    )
    stage.go(ready, rng.uniform(0.6, 1.2))
    stage.go(entry, rng.uniform(0.45, 0.9), work=1.4)
    for side in range(2):
        stage.bring(
            f"anchor{side}",
            "sprung",
            axis=np.array([1.0, 0, 0]) if dips or o.get("neutral") else np.array([0, 1.0, 0]),
            give_hz=o["give_hz"],
            give_damping=o["give_damping"],
        )
        stage.grab(
            side, f"anchor{side}", turn_stiffness=0.4 if dips else 0.05 if o.get("neutral") else 0.15, give=0.018
        )
    stage.hold(rng.uniform(0.1, 0.5), work=1.3)
    begins = stage.now
    stage.go(_still(recipe, level), rng.uniform(0.35, 0.9), work=1.6 if dips else 1.0)
    w, h = o["width"], o["level"]
    if dips:
        for sign in (-1, 1):
            stage.scenery.boxes.append((np.array([0, sign * w, h]), np.array([0.32, 0.019, 0.019]), STEEL))
            stage.scenery.boxes.append(
                (np.array([0.3, sign * w, h / 2]), np.array([0.022, 0.022, h / 2]), "0.3 0.31 0.35 1")
            )
    else:
        if o.get("neutral"):
            for sign in (-1, 1):
                stage.scenery.boxes.append((np.array([0, sign * w, h]), np.array([0.12, 0.016, 0.016]), STEEL))
            stage.scenery.boxes.append((np.array([0.12, 0, h]), np.array([0.018, 0.75, 0.018]), STEEL))
        else:
            stage.scenery.boxes.append((np.array([0, 0, h]), np.array([0.016, 0.75, 0.016]), STEEL))
        for sign in (-1, 1):
            stage.scenery.boxes.append(
                (np.array([0.0, sign * 0.77, h / 2]), np.array([0.03, 0.03, h / 2]), "0.3 0.31 0.35 1")
            )
    return begins


def _let_go(stage: Stage, recipe: Recipe, rng: np.random.Generator, since: float) -> None:
    dips = recipe.kit == "dips"
    if not (dips and recipe.options.get("firm")):
        (stage.soft if dips else stage.free).append((since, stage.now))
    if not dips:
        stage.hold(rng.uniform(0.1, 0.3))
    stage.release()
    stage.go(
        pose(stage.lifter, *[Point(0.15, 0.25, 0.1, 20)] * 2, drop=rng.uniform(0.05, 0.16)), rng.uniform(0.35, 0.6)
    )
    stage.nudge(stage.now - 0.05, rng.uniform(0.004, 0.012))
    stage.go(pose(stage.lifter, IDLE, IDLE), rng.uniform(0.6, 1.2))


def _on_bar(stage: Stage, recipe: Recipe, r: Reps, rng: np.random.Generator) -> float:
    motion = recipe.motion(r)
    since = _take_the_bar(stage, recipe, rng, float(r.progress[0, 0]))
    begin = stage.now
    stage.add(motion, r.work)
    _let_go(stage, recipe, rng, since)
    return begin


def _bare(stage: Stage, recipe: Recipe, r: Reps, rng: np.random.Generator) -> float:
    motion = recipe.motion(r)
    stage.go(motion.at(0), rng.uniform(0.6, 1.2))
    begin = stage.now
    stage.add(motion, r.work)
    for at, _ in r.turns:
        stage.nudge(begin + at - 0.1, 0.15 * recipe.options.get("step", 0) * rng.uniform(0.5, 1.4))
    return begin


KITS: dict[str, Callable[[Stage, Recipe, Reps, np.random.Generator], float]] = {
    "rack": _with_rack,
    "backrack": _with_rack,
    "floorbar": _from_floor,
    "dumbbells": _with_dumbbells,
    "onebell": _with_one_bell,
    "cable": _with_cable,
    "floor": _on_floor,
    "bar": _on_bar,
    "dips": _on_bar,
    "none": _bare,
}


# MARK: Episodes


def plan_lift(
    lifter: Lifter, slug: str, rng: np.random.Generator, variant: str | None = None, reps: int | None = None
) -> Episode:
    """A whole set of `slug`: 3 to 15 reps, with everything before and after."""
    recipe = draw_recipe(slug, Draw(lifter, rng, slug), variant)
    r = perform(recipe.tempo, lifter, rng, reps or recipe.reps, recipe.pace)
    stage = Stage(lifter, rng)
    stage.effort, stage.wander = recipe.effort, recipe.wander
    _arrive(stage, rng, rng.uniform(1.8, 5.0))
    begin = KITS[recipe.kit](stage, recipe, r, rng)
    stage.go(pose(lifter, IDLE, IDLE), rng.uniform(0.7, 1.4))
    after = daily.rest(stage, rng, rng.uniform(5.5, 10.0))
    options = {
        "after": after,
        "load": round(recipe.load, 1),
        **{k: recipe.options[k] for k in ("tilt",) if k in recipe.options},
    }
    return Episode(slug, recipe.variant, True, stage.plan(), begin + r.start, begin + r.stop, r.count, options)


def _hold_level(rng: np.random.Generator, level: float, seconds: float, shift: float) -> Reps:
    """Staying at one depth. With `shift` the lifter moves their weight about, never twice in the same way."""
    r = Reps.still(level, seconds)
    n = len(r)
    if shift:
        for _ in range(max(int(rng.poisson(seconds / 3.0)), 1)):
            move = minimum_jerk(int(rng.uniform(0.4, 1.8) * REF_RATE)) * rng.normal(0, shift)
            at = int(rng.integers(0, max(n - 10, 1)))
            stop = min(n, at + len(move))
            r.progress[at:stop] += move[: stop - at, None]
            r.progress[stop:] += move[-1]
        r.progress = np.clip(r.progress, 0, 1)
    r.work = np.linspace(rng.uniform(0.7, 1.1), rng.uniform(1.1, 2.4), n)  # shakes more as it gets harder
    return r


def _plank(stage: Stage, rng: np.random.Generator, seconds: float, shift: float = 0.0) -> str:
    if not shift and rng.random() < 0.4:
        return _elbow_plank(stage, rng, seconds)
    recipe = draw_recipe(
        "push-up",
        Draw(stage.lifter, rng, "push-up"),
        str(
            rng.choice(
                ["standard", "wide", "diamond", "knees", "handles", "incline"], p=[0.5, 0.12, 0.12, 0.1, 0.08, 0.08]
            )
        ),
    )
    stage.effort, stage.wander = recipe.effort, recipe.wander * (2.2 if shift else 1.2)
    _arrive(stage, rng, rng.uniform(1.0, 3.0))
    _get_down(stage, recipe, rng)
    level = 1.0 if rng.random() < 0.75 else rng.uniform(0.1, 0.8)
    since = stage.now
    held = _hold_level(rng, level, seconds, shift)
    motion = recipe.motion(held)
    stage.go(motion.at(0), 0.4 + 1.2 * (1 - level))
    stage.marks["hold"] = stage.now
    if shift:  # rocks over the hands and from side to side, as people do when it burns
        n = len(motion)
        rock = np.cumsum(np.zeros((n, 2)), axis=0) + daily.smooth_noise(rng, n, rng.uniform(0.8, 2.0), 2) * [
            0.018,
            0.022,
        ]
        stage.add(motion, held.work, np.concatenate([rock, np.zeros((n, 1))], axis=1))
    else:
        stage.add(motion, held.work)
    if level < 1:
        stage.go(_still(recipe, 1.0), rng.uniform(0.6, 1.4))
    stage.soft.append((since, stage.now))
    stage.touch["knees_touch" if recipe.options["knees"] else "feet_touch"] = True
    _get_up(stage, recipe, rng)
    return recipe.variant if level == 1 else f"{recipe.variant}-bent"


def _elbow_plank(stage: Stage, rng: np.random.Generator, seconds: float) -> str:
    from .kinematics import compose, rot_y, trunk

    b = stage.lifter.body
    stage.wander = 0.6
    _arrive(stage, rng, rng.uniform(1.0, 3.0))
    z = b.upper_arm + 0.04
    angle = np.arcsin((z - 0.17) / (b.thigh + b.shank + b.lumbar + b.thorax))
    root = np.array([0, 0, 0.17]) + (b.thigh + b.shank) * np.array([np.cos(angle), 0, np.sin(angle)])
    t = trunk(b, root[None], rot_y(np.pi / 2 - angle)[None])
    # Forearms flat, palms down, facing each other, or fists together.
    arm = Shape((1, 0.02, 0.05), (0, -rng.uniform(0.0, 0.7), 1), 88, rng.uniform(-10, 90))
    from .rig import swing

    arms = tuple(swing(t, k, arm, arm, np.zeros(1)) for k in range(2))
    down = compose(t, arms, (np.zeros((1, 2, 3)), np.zeros((1, 2)), np.full((1, 2), -0.9)))
    kneel = pose(
        stage.lifter,
        Point(0.3, 0.12, -0.5, 60),
        Point(0.3, 0.12, -0.5, 60),
        pitch=50,
        drop=0.38,
        x=float(root[0]) - 0.3,
    )
    stage.go(kneel, rng.uniform(0.7, 1.3))
    stage.go(down, rng.uniform(0.9, 1.5))
    stage.nudge(stage.now, rng.uniform(0.001, 0.004))
    stage.marks["hold"] = stage.now
    stage.hold(seconds, work=1.6)
    stage.go(kneel, rng.uniform(0.9, 1.4))
    stage.go(pose(stage.lifter, IDLE, IDLE, x=float(root[0]) - 0.3), rng.uniform(0.9, 1.4))
    return "elbows"


def _shifting_plank(stage: Stage, rng: np.random.Generator, seconds: float) -> str:
    return _plank(stage, rng, seconds, shift=0.07)


def _bar_hold(stage: Stage, rng: np.random.Generator, seconds: float, slug: str, sway: float = 0.0) -> str:
    variants = {"pull-up": ["overhand", "wide", "chin-up", "neutral"], "tricep-dip": ["upright", "chest-lean"]}[slug]
    recipe = draw_recipe(slug, Draw(stage.lifter, rng, slug), str(rng.choice(variants)))
    stage.effort, stage.wander = recipe.effort, recipe.wander
    if not sway:
        recipe.options["swing"] *= 0.4
        recipe.options["calm"] = rng.random() < 0.5
    dips = recipe.kit == "dips"
    easy = 1.0 if dips else 0.0
    level = easy if rng.random() < 0.8 or sway else rng.uniform(0.15, 0.95)
    held = _hold_level(rng, level, seconds, 0.0 if sway else 0.02)
    _arrive(stage, rng, rng.uniform(1.0, 3.0))
    motion = recipe.motion(held)
    since = _take_the_bar(stage, recipe, rng, level)
    if sway:  # keeps swinging the legs at the body's own pace
        stage.swing_damping = rng.uniform(0.02, 0.08)
        n = len(motion)
        t = np.arange(n) / REF_RATE
        pace = rng.uniform(0.40, 0.52) * (1 + 0.03 * daily.smooth_noise(rng, n, 3.0, 1)[:, 0])
        beat = np.sin(2 * np.pi * np.cumsum(pace) / REF_RATE + rng.uniform(0, 6.28)) * np.clip(t / 1.5, 0, 1)
        motion.hip[:, :, 0] += (sway * D * beat)[:, None]
        motion.spine[:, 0] += 0.4 * sway * D * beat
    stage.marks["hold"] = stage.now
    stage.add(motion, held.work)
    _let_go(stage, recipe, rng, since)
    return recipe.variant if level == easy else f"{recipe.variant}-bent"


def _dead_hang(stage: Stage, rng: np.random.Generator, seconds: float) -> str:
    return _bar_hold(stage, rng, seconds, "pull-up")


def _swaying_hang(stage: Stage, rng: np.random.Generator, seconds: float) -> str:
    return _bar_hold(stage, rng, seconds, "pull-up", sway=rng.uniform(2.0, 5.0))


def _dip_support(stage: Stage, rng: np.random.Generator, seconds: float) -> str:
    return _bar_hold(stage, rng, seconds, "tricep-dip")


def _loaded_hold(stage: Stage, rng: np.random.Generator, seconds: float) -> str:
    """Sets up for a lift, stands or lies there with the weight, and puts it back without a rep."""
    slug = str(
        rng.choice(
            [
                "barbell-back-squat",
                "barbell-bench-press",
                "barbell-deadlift",
                "barbell-overhead-press",
                "dumbbell-goblet-squat",
                "barbell-bicep-curl",
                "dumbbell-shoulder-press",
                "lat-pulldown",
                "barbell-shrug",
            ]
        )
    )
    recipe = draw_recipe(slug, Draw(stage.lifter, rng, slug))
    stage.effort, stage.wander = recipe.effort, recipe.wander
    level = 1.0 if recipe.tempo.begins_at_end else 0.0
    _arrive(stage, rng, rng.uniform(1.0, 3.0))
    stage.marks["hold"] = KITS[recipe.kit](stage, recipe, _hold_level(rng, level, seconds, 0.01), rng)
    stage.go(pose(stage.lifter, IDLE, IDLE), rng.uniform(0.7, 1.3))
    return slug


HOLDS: dict[str, Callable[[Stage, np.random.Generator, float], str]] = {
    "plank": _plank,
    "shifting-plank": _shifting_plank,
    "dead-hang": _dead_hang,
    "swaying-dead-hang": _swaying_hang,
    "dip-support-hold": _dip_support,
    "loaded-hold": _loaded_hold,
}

NULL_NAMES: tuple[str, ...] = (*HOLDS, *daily.ACTIVITIES)


def plan_null(lifter: Lifter, name: str, rng: np.random.Generator, seconds: float | None = None) -> Episode:
    stage = Stage(lifter, rng)
    if name in HOLDS:
        seconds = seconds or rng.uniform(6, 16)
        variant = HOLDS[name](stage, rng, seconds)
        daily.rest(stage, rng, rng.uniform(2, 5))
    else:
        variant = name
        daily.ACTIVITIES[name](stage, rng, seconds or rng.uniform(12, 24))
        stage.hold(0.5)
    start = stage.marks.get("hold", 0.0)
    return Episode(name, variant, False, stage.plan(), start, start + seconds if start else 0.0)


def record(episode: Episode, lifter: Lifter, rng: np.random.Generator, errors: SensorErrors | None = None) -> Recorded:
    """Runs the physics and the watch's sensors."""
    felt = run(episode.plan, lifter, rng)
    if np.abs(felt.specific_force).max() > 160 or np.abs(felt.gyro).max() > 45:
        raise Unstable("moves harder than a person can")  # 16 g and 2500 degrees a second
    channels = core_motion(
        felt.specific_force, felt.gyro, felt.attitude, lifter.wrist, errors or SensorErrors.random(rng), rng
    )[int(SETTLE * SAMPLE_RATE) :]
    if not np.isfinite(channels).all():
        raise Unstable("not a number")
    if episode.name in STAYS_UPRIGHT and episode.is_lift:
        first, last = (round((at - SETTLE) * SAMPLE_RATE) for at in (episode.start, episode.stop))
        along = channels[max(first, 0) : last, 6] * STAYS_UPRIGHT[episode.name]
        if len(along) == 0 or along.min() < 0.25:
            raise Unstable("tipped over")
    return Recorded(
        channels=channels,
        name=episode.name,
        variant=episode.variant,
        is_lift=episode.is_lift,
        start=episode.start - SETTLE,
        stop=episode.stop - SETTLE,
        reps=episode.reps,
    )
