"""What Phase D adds to the training data, on top of the Phase C corpus of `distill_champion.build_split`.

- **RecoFit as whole workouts.** `load_recofit` cuts at every label, so the model never saw a real person start or finish a
  set. Here every set keeps up to six seconds of what came before and after, and every stretch of rest remembers what the
  person was doing, so that stretches and warm-ups can be drawn more often than sitting about.
- **Mobility drills.** Arm circles, shoulder dislocates, arm swings, trunk twists, leg swings, hip hinges and jogging or
  marching on the spot. All of them are as even as a set and none of them is one.
- **Unracking.** A bar or a pair of dumbbells is taken, held and put back. That is how a set begins, without a rep.
- **Short sets.** One to six reps with the walk, the reach and the hang or the rack before them, joined to the first rep.

Only training people of RecoFit are asked for by `split="train"`. MM-Fit and test people are never touched, and nothing
here is shared with `strict_suite.py` or the short sets in `eval_e2e.py`, which are what candidates are judged by.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import prepare_streams
from corpus import Item
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from kinetix_ml import synthetic_bootstrap as sim
from kinetix_ml.datasets import WINDOW, Recording
from kinetix_ml.labels import CLASS_LABELS, NULL_INDEX, index_of

HERE = Path(__file__).resolve().parent
RATE = 50
SPLITS = ("train", "val")

# RecoFit's names for rest that repeats itself. "Non-Exercise" is most of the hours and none of the trouble.
STRETCHES = (
    "Dynamic Stretch (at your own pace)", "Repetitive Stretching", "Static Stretch (at your own pace)", "Static stretch",
    "Arm Band Adjustment",
)  # fmt: skip
CARDIO = ("Running (treadmill)", "Jump Rope", "Elliptical machine", "Rowing machine", "Walk")


# MARK: RecoFit


def pieces_of(
    item: Item, around: float = 6.0, longest: float = 60.0, margin: float = 1.5, source: str = "recofit"
) -> tuple[list[Recording], list[str]]:
    """One workout as recordings with one label each. Sets keep their surroundings and rest keeps its name."""
    n, x = len(item.channels), item.channels
    taken = sorted((s["start"], s["end"]) for s in item.sets)
    taken += [(a, b) for a, b in item.ignore]
    recordings, kinds = [], []

    def add(first: float, last: float, label: int, span: tuple[float, float] | None, kind: str) -> None:
        a, b = max(0, round(first * RATE)), min(n, round(last * RATE))
        if b - a < WINDOW:
            return
        active = np.zeros(b - a, bool)
        if span:
            active[round(span[0] * RATE) - a : round(span[1] * RATE) - a] = True
        recordings.append(Recording(x[a:b], np.where(active, label, NULL_INDEX), active, item.group, source))
        kinds.append(kind)

    for s in item.sets:
        before = max([b for a, b in taken if b <= s["start"] + 0.05] + [s["start"] - around, 0.0])
        after = min([a for a, b in taken if a >= s["end"] - 0.05] + [s["end"] + around, n / RATE])
        add(before, after, index_of(s["slug"] or "?"), (s["start"], s["end"]), s["name"])
    for d in item.doing:
        if [d["start"], d["end"]] in item.ignore:
            continue
        # Into the next activity a little, because nobody stops moving when the label changes.
        first = max([b for a, b in taken if b <= d["start"] + 0.05] + [d["start"] - margin, 0.0])
        last = min([a for a, b in taken if a >= d["end"] - 0.05] + [d["end"] + margin, n / RATE])
        count = max(1, round((last - first) / longest))
        edges = np.linspace(first, last, count + 1)
        for a, b in zip(edges, edges[1:], strict=False):
            add(a, b, NULL_INDEX, None, d["name"])
    return recordings, kinds


def recofit_workouts(split: str, public: Path = prepare_streams.PUBLIC) -> tuple[list[Recording], list[str]]:
    """Whole workouts of the training or the validation people, by the division the benchmark uses."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    files = prepare_streams._recofit_files(public / "recofit")
    people = prepare_streams.split_people(prepare_streams.recofit_people(files), prepare_streams.RECOFIT_FRACTIONS)
    listed = {m["group"] for m in json.loads((HERE / "streams/recofit_val.json").read_text())}
    if not listed <= people[1] or people[0] & (people[1] | people[2]):
        raise SystemExit("RecoFit is divided differently from the benchmark")
    recordings, kinds = [], []
    for item in prepare_streams.recofit_items(files, people[SPLITS.index(split)]):
        for into, more in zip((recordings, kinds), pieces_of(item), strict=True):
            into.extend(more)
    return recordings, kinds


# MARK: Simulated drills

Track = tuple[Rotation, np.ndarray, np.ndarray]


def _phase(rng: np.random.Generator, n: int, period: float, wander: float = 0.25) -> np.ndarray:
    t = np.arange(n) / RATE
    drift = sim.smooth_noise(rng, n, rng.uniform(0, wander), 3, 1)[:, 0]
    return 2 * np.pi * t / period + drift + rng.uniform(0, 2 * np.pi)


def _arm(lifter: sim.Lifter, upper: np.ndarray, fore: np.ndarray, dorsal: np.ndarray) -> tuple[Rotation, np.ndarray]:
    """The watch and where it is, from the directions of the upper arm and the forearm."""
    upper, fore = sim.unit(upper), sim.unit(fore)
    return sim.frame(fore, dorsal), lifter.upper_arm * upper + lifter.forearm * fore


def _wobble(rng: np.random.Generator, n: int, wrist: Rotation, degrees: float) -> Rotation:
    return wrist * Rotation.from_rotvec(np.deg2rad(sim.smooth_noise(rng, n, degrees, 0.7)))


def _turn(axis: np.ndarray, angle: np.ndarray, v: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(angle[:, None] * sim.unit(axis)).apply(v)


def _along(degrees: float) -> np.ndarray:
    """A hanging arm's direction once raised this far forward."""
    a = np.deg2rad(degrees)
    return np.array([np.sin(a), 0.0, -np.cos(a)])


def arm_circles(lifter: sim.Lifter, rng: np.random.Generator, n: int) -> Track:
    """Small ones with the arms out to the sides, or whole turns of the shoulder, either way round."""
    way = rng.choice([-1.0, 1.0])
    if rng.random() < 0.5:
        phase = way * _phase(rng, n, rng.uniform(0.5, 1.6))
        size = np.deg2rad(rng.uniform(5, 28))
        out = sim.unit(np.array([rng.normal(0.05, 0.12), 1, rng.normal(0, 0.15)]))
        a = sim.unit(np.cross(out, [0, 0, 1.0]))
        b = np.cross(out, a)
        along = out + np.tan(size) * (np.cos(phase)[:, None] * a + np.sin(phase)[:, None] * b)
        dorsal = np.array([0.1, 0.0, rng.choice([1.0, 1.0, -1.0])]) + rng.normal(0, 0.2, 3)
    else:
        phase = way * _phase(rng, n, rng.uniform(0.8, 2.6))
        lean = rng.uniform(0.05, 0.5)  # how far out from the body the circle leans
        along = np.stack([np.sin(phase), np.full(n, lean), -np.cos(phase)], axis=1)
        # The back of the hand looks out to the side the whole way round, more or less.
        dorsal = np.array([rng.normal(0, 0.25), 1, rng.normal(0, 0.2)])
    bent = np.deg2rad(rng.uniform(0, 25))
    fore = _turn(np.array([0, -1.0, 0.0]), np.full(n, bent), along)
    wrist, position = _arm(lifter, along, fore, dorsal)
    return _wobble(rng, n, wrist, rng.uniform(1, 4)), position, np.zeros((n, 3))


def dislocates(lifter: sim.Lifter, rng: np.random.Generator, n: int) -> Track:
    """A stick or band is carried on straight arms from the thighs over the head to the back, and home again."""
    phase = _phase(rng, n, rng.uniform(2.4, 5.5))
    reach = rng.uniform(170, 215)
    raised = np.deg2rad(reach * (0.5 - 0.5 * np.cos(phase)))
    wide = rng.uniform(0.35, 0.9) * np.ones(n)
    along = np.stack([np.sin(raised), wide, -np.cos(raised)], axis=1)
    dorsal = np.stack([np.cos(raised), np.zeros(n), np.sin(raised)], axis=1)
    wrist, position = _arm(lifter, along, along, dorsal)
    return _wobble(rng, n, wrist, rng.uniform(1, 3)), position, np.zeros((n, 3))


def arm_swings(lifter: sim.Lifter, rng: np.random.Generator, n: int) -> Track:
    """Open wide and hug yourself, or swing the arms forward and back."""
    phase = _phase(rng, n, rng.uniform(0.8, 2.2))
    if rng.random() < 0.6:
        opening = np.deg2rad(rng.uniform(20, 45) + rng.uniform(45, 75) * np.sin(phase))
        height = rng.normal(-0.05, 0.15)
        along = np.stack([np.cos(opening), np.sin(opening), np.full(n, height)], axis=1)
        elbow = np.deg2rad(rng.uniform(10, 70)) * (0.5 - 0.5 * np.sin(phase))  # bends as the arms cross
        fore = _turn(np.array([0, 0, -1.0]), elbow, along)
        dorsal = np.array([0, 0, 1.0]) if rng.random() < 0.5 else np.stack([-np.sin(opening), np.cos(opening), 0 * opening], 1)
    else:
        raised = np.deg2rad(rng.uniform(0, 30) + rng.uniform(25, 70) * np.sin(phase))
        along = np.stack([np.sin(raised), np.full(n, 0.1), -np.cos(raised)], axis=1)
        fore, dorsal = along, np.array([0.1, 1.0, 0.0]) + rng.normal(0, 0.25, 3)
    wrist, position = _arm(lifter, along, fore, dorsal)
    return _wobble(rng, n, wrist, rng.uniform(1, 4)), position, np.zeros((n, 3))


def trunk_twists(lifter: sim.Lifter, rng: np.random.Generator, n: int) -> Track:
    """The body turns from side to side with the arms out, folded, on the hips or held in front."""
    phase = _phase(rng, n, rng.uniform(1.0, 3.2))
    turn = np.deg2rad(rng.uniform(25, 70)) * np.sin(phase)
    lean = np.deg2rad(rng.uniform(0, 20)) * np.sin(phase + rng.uniform(-0.5, 0.5))
    pose = int(rng.integers(4))
    upper = np.array([(0.1, 1, 0.0), (0.6, 0.4, -0.6), (-0.3, 0.7, -0.7), (1, 0.1, 0.0)][pose], float)
    fore = np.array([(0.1, 1, 0.0), (0.5, -1, 0.1), (0.4, -0.7, -0.5), (1, -0.2, 0.0)][pose], float)
    dorsal = np.array([(0, 0, 1), (0.7, 0.3, 0.6), (0.6, 0.8, 0.1), (0, 0.8, 0.6)][pose], float) + rng.normal(0, 0.15, 3)
    body = Rotation.from_rotvec(np.stack([lean, np.zeros(n), turn], axis=1))
    wrist, position = _arm(lifter, upper + rng.normal(0, 0.08, 3), fore + rng.normal(0, 0.08, 3), dorsal)
    shoulder = np.array([0.0, 0.2, 0.4])
    return _wobble(rng, n, body * wrist, rng.uniform(1, 4)), body.apply(position + shoulder), np.zeros((n, 3))


def hip_hinges(lifter: sim.Lifter, rng: np.random.Generator, n: int) -> Track:
    """Reaching for the toes and coming up again, arms hanging or overhead at the top."""
    phase = _phase(rng, n, rng.uniform(2.2, 6))
    down = 0.5 - 0.5 * np.cos(phase)
    hinge, top = np.deg2rad(rng.uniform(50, 100)) * down, rng.uniform(150, 180) if rng.random() < 0.5 else rng.uniform(0, 15)
    raised = np.deg2rad(top) * (1 - down) + hinge * rng.uniform(0.0, 0.4)
    along = np.stack([np.sin(raised), np.full(n, rng.uniform(0.02, 0.2)), -np.cos(raised)], axis=1)
    dorsal = np.array([1.0, 0.4, 0.0]) if rng.random() < 0.5 else np.array([0.1, 1.0, 0.1])
    dorsal = _turn(np.array([0, -1.0, 0]), raised, dorsal)
    wrist, position = _arm(lifter, along, along, dorsal)
    torso = 0.5 * np.stack([np.sin(hinge), np.zeros(n), np.cos(hinge)], axis=1)
    return _wobble(rng, n, wrist, rng.uniform(1, 4)), position + torso, np.zeros((n, 3))


def leg_swings(lifter: sim.Lifter, rng: np.random.Generator, n: int) -> Track:
    """One hand on a post or the wall while a leg swings. The arm only takes up the sway."""
    phase = _phase(rng, n, rng.uniform(1.0, 2.0))
    raised = rng.uniform(60, 110)
    along = _along(raised) + np.array([0, rng.uniform(-0.2, 0.5), 0])
    sway = np.deg2rad(rng.uniform(1.5, 7))
    axis = sim.unit(rng.normal(0, 1, 3))
    fore = _turn(axis, sway * np.sin(phase), sim.unit(along))
    dorsal = np.array([0.1, 0.3, 1.0]) + rng.normal(0, 0.3, 3)
    wrist, position = _arm(lifter, along, fore, dorsal)
    position = position + 0.02 * np.sin(phase + rng.uniform(-1, 1))[:, None] * rng.normal(0, 1, 3)
    return _wobble(rng, n, wrist, rng.uniform(0.5, 2)), position, np.zeros((n, 3))


def on_the_spot(lifter: sim.Lifter, rng: np.random.Generator, n: int) -> Track:
    """Marching, jogging, high knees and skipping without going anywhere, at any pace from a walk to a sprint."""
    stride = sim.log_uniform(rng, (0.42, 1.1))  # seconds for one swing there and back
    phase = _phase(rng, n, stride, 0.35)
    beat = np.sin(phase) + rng.uniform(0, 0.25) * np.sin(2 * phase + rng.uniform(0, 2 * np.pi))
    shoulder = np.deg2rad(rng.uniform(-20, 10) + rng.uniform(6, 38) * beat)
    # Elbows are bent to run and hang down to march.
    elbow = np.deg2rad((rng.uniform(60, 120) if rng.random() < 0.75 else rng.uniform(5, 45)) + rng.uniform(0, 15) * np.sin(phase + rng.uniform(-1, 1)))
    fore = shoulder + elbow
    inward = -np.sin(np.deg2rad(rng.uniform(-10, 40)))
    zero = np.zeros(n)
    along = np.stack([np.sin(shoulder), zero, -np.cos(shoulder)], axis=1)
    fore = np.stack([np.sin(fore), np.full(n, inward), -np.cos(fore)], axis=1)
    roll = np.deg2rad(rng.uniform(-15, 100))
    wrist, position = _arm(lifter, along, fore, np.array([0.2, np.cos(roll), np.sin(roll)]))
    position[:, 2] += rng.uniform(0.01, 0.07) * np.cos(2 * phase + rng.uniform(-0.8, 0.8))
    extra, landing = np.zeros((n, 3)), sim.log_uniform(rng, (0.01, 0.8))
    for strike in np.arange(rng.uniform(0, 0.4), n / RATE, stride / 2):
        sim.add_at(extra, int(strike * RATE), sim.knock(rng, landing))
    return _wobble(rng, n, wrist, rng.uniform(0.5, 4)), position, extra


DRILLS: dict[str, Callable[[sim.Lifter, np.random.Generator, int], Track]] = {
    "drill-arm-circles": arm_circles,
    "drill-dislocates": dislocates,
    "drill-arm-swings": arm_swings,
    "drill-trunk-twists": trunk_twists,
    "drill-hip-hinges": hip_hinges,
    "drill-leg-swings": leg_swings,
    "drill-on-the-spot": on_the_spot,
}


def drills(count: int, seed: int, group: str) -> tuple[list[Recording], list[str]]:
    recordings, kinds = [], []
    for number, child in enumerate(np.random.SeedSequence([seed, 707]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter, kind = sim.Lifter.random(rng), list(DRILLS)[number % len(DRILLS)]
        n = int(rng.uniform(8, 24) * RATE)
        wrist, position, extra = DRILLS[kind](lifter, rng, n)
        position = position + sim.smooth_noise(rng, n, rng.uniform(0.003, 0.02), 0.8)
        channels = sim.imu_from_motion(wrist * lifter.strap, position, rng, extra)
        recordings.append(Recording.uniform(channels, NULL_INDEX, False, f"{group}-{number}", "synthetic"))
        kinds.append(kind)
    return recordings, kinds


# MARK: Simulated beginnings


def reach(before: np.ndarray, after: np.ndarray, seconds: float, rng: np.random.Generator) -> np.ndarray:
    """`[T, 9]` the way from one pose of the wrist to another, as when a hand goes up to the bar.

    The arm turns by the shortest way, so gravity and rotation rate belong together, and the hand speeds up and slows down.
    """
    n = max(4, round(seconds * RATE))
    a, b = (v / np.linalg.norm(v) for v in (before.astype(float), after.astype(float)))
    axis = np.cross(a, b)
    if np.linalg.norm(axis) < 1e-3:  # the same way or the opposite one
        axis = np.cross(a, np.eye(3)[np.abs(a).argmin()])
    axis /= np.linalg.norm(axis)
    angle = np.arccos(np.clip(a @ b, -1, 1)) * sim.minimum_jerk(n + 2)[1:-1]
    gravity = Rotation.from_rotvec(angle[:, None] * axis).apply(a)
    # Gravity stands still in the world. Seen from the watch it turns the other way than the watch does.
    gyro = -np.gradient(angle, 1 / RATE)[:, None] * axis
    s = np.linspace(0, 1, n)[:, None]
    push = (0.4 / seconds**2 / 9.81) * np.sin(2 * np.pi * s) * 2 * np.pi * rng.normal(0, 0.6, 3)
    return np.concatenate([push + rng.normal(0, 0.01, (n, 3)), gyro + rng.normal(0, 0.02, (n, 3)), gravity], axis=1)


def joined(parts: list[np.ndarray], rng: np.random.Generator) -> tuple[np.ndarray, list[int]]:
    """One recording after the other with the reach from each to the next, and where each of them starts."""
    whole, starts = [parts[0]], [0]
    for part in parts[1:]:
        whole.append(reach(whole[-1][-1, 6:9], part[0, 6:9], rng.uniform(0.6, 1.6), rng))
        starts.append(sum(map(len, whole)))
        whole.append(part)
    return np.concatenate(whole).astype(np.float32), starts


HEAVY = ("barbell-bench-press", "barbell-overhead-press", "barbell-back-squat", "barbell-deadlift", "barbell-bicep-curl",
         "barbell-incline-bench-press", "barbell-bent-over-row", "barbell-romanian-deadlift")  # fmt: skip
BEFORE = ("idle", "walking", "plate-loading", "fidgeting", "shaking-out", "checking-watch")


def slowed(channels: np.ndarray, active: np.ndarray, factor: float) -> tuple[np.ndarray, np.ndarray]:
    """The same movement in `factor` times the time: a heavy weight, for which the simulator's lifts are too brisk."""
    n = len(channels)
    at = np.linspace(0, n - 1, round(n * factor))
    x = np.stack([np.interp(at, np.arange(n), c) for c in channels.T], axis=1)
    x[:, 0:3] /= factor**2
    x[:, 3:6] /= factor
    return x.astype(np.float32), np.interp(at, np.arange(n), active.astype(float)) >= 0.5


def short_sets(count: int, seed: int, group: str) -> tuple[list[Recording], list[str]]:
    """Sets of one to six reps, a third of them pull-ups, a quarter heavy barbell lifts and the rest everything."""
    recordings, kinds = [], []
    for number, child in enumerate(np.random.SeedSequence([seed, 808]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter, reps = sim.Lifter.random(rng), int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.05, 0.1, 0.35, 0.2, 0.2, 0.1]))
        chance = rng.random()
        if chance < 0.33:
            slug = "pull-up"
        elif chance < 0.5:
            slug = str(rng.choice(["push-up", "tricep-dip"]))
        elif chance < 0.75:
            slug = str(rng.choice(HEAVY))
        else:
            slug = str(rng.choice(CLASS_LABELS[1:]))
        if slug in sim.SUPPORTED_LIFTS:
            x, active = sim.simulate_supported_set(slug, lifter, rng, reps, depth=(0.3, 1.05))
        else:
            x, active = sim.simulate_set(slug, lifter, rng, reps)
            if slug in HEAVY:
                x, active = slowed(x, active, rng.uniform(1.0, 1.7))
        before, after = (sim.simulate_null(str(rng.choice(BEFORE)), lifter, rng, rng.uniform(3, 7)) for _ in range(2))
        whole, starts = joined([before, x, after], rng)
        mask = np.zeros(len(whole), bool)
        mask[starts[1] : starts[1] + len(active)] = active
        label = np.where(mask, index_of(slug), NULL_INDEX)
        recordings.append(Recording(whole, label, mask, f"{group}-{number}", "synthetic"))
        kinds.append("around")
    return recordings, kinds


def unracking(count: int, seed: int, group: str) -> tuple[list[Recording], list[str]]:
    """Takes the weight, stands or lies there with it, and puts it back, once or twice. No rep in between."""
    recordings = []
    slugs = [s for s in CLASS_LABELS[1:] if s not in sim.SUPPORTED_LIFTS]
    for number, child in enumerate(np.random.SeedSequence([seed, 909]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter, lift = sim.Lifter.random(rng), sim.LIFTS[str(rng.choice(slugs))]
        ready = lift.end if lift.begins_at_end else lift.start
        upper, held = sim._varied(ready, np.deg2rad(rng.normal(0, lift.roll_deg)), rng.normal(0, 0.12, 3), rng)
        turns, places, knocks, clock = [], [], [], 0
        now, place = sim._random_pose(rng), rng.normal(0, 0.25, 3)
        home = lifter.upper_arm * upper + lifter.forearm * held.apply([1, 0, 0])

        def go(target: Rotation, to: np.ndarray, seconds: float, stay: float) -> None:
            nonlocal now, place, clock
            s = np.concatenate([sim.minimum_jerk(int(seconds * RATE)), np.ones(max(1, int(stay * RATE)))])
            turns.append((now * Rotation.from_rotvec(s[:, None] * (now.inv() * target).as_rotvec())).as_quat())
            places.append(place + s[:, None] * (to - place))
            clock += len(s)
            now, place = target, to

        go(now, place, 0.5, rng.uniform(1, 3))
        for _ in range(int(rng.integers(1, 3))):
            rack = held * Rotation.from_rotvec(np.deg2rad(rng.normal(0, 6, 3)))
            low = home + np.array([rng.normal(0, 0.05), 0, -rng.uniform(0.04, 0.15)])
            go(rack, low, rng.uniform(0.6, 1.3), rng.uniform(0.5, 2.5))
            knocks.append(clock)
            go(held, home, rng.uniform(0.4, 1.2), rng.uniform(1.5, 7))
            go(rack, low, rng.uniform(0.4, 1.2), rng.uniform(0.3, 1.5))
            knocks.append(clock - 10)
            go(sim._random_pose(rng), rng.normal(0, 0.25, 3), rng.uniform(0.6, 1.4), rng.uniform(1, 4))
        wrist, position = Rotation.from_quat(np.concatenate(turns)), gaussian_filter1d(np.concatenate(places), 2, axis=0)
        n = len(position)
        wrist = _wobble(rng, n, wrist, 1.5 * lifter.steadiness)
        extra = np.zeros((n, 3))
        for at in knocks:
            sim.add_at(extra, min(at, n - 1), sim.knock(rng, rng.uniform(0.1, 0.7)))
        position = position + sim.smooth_noise(rng, n, 0.006 * lifter.steadiness, 0.8)
        channels = sim.imu_from_motion(wrist * lifter.strap, position, rng, extra)
        recordings.append(Recording.uniform(channels, NULL_INDEX, False, f"{group}-{number}", "synthetic"))
    return recordings, ["unracking"] * len(recordings)


def everything_new(split: str) -> tuple[list[Recording], list[str]]:
    """All of the above for one split. The simulated people of the two splits share no random number."""
    seed, share = (0, 1.0) if split == "train" else (1, 0.1)
    recordings, kinds = recofit_workouts(split)
    for make, count, name in ((drills, 4200, "drill"), (short_sets, 4000, "short"), (unracking, 900, "unracking")):
        for into, more in zip((recordings, kinds), make(round(count * share), seed, f"synthetic-{name}-{split}"), strict=True):
            into.extend(more)
    return recordings, kinds
