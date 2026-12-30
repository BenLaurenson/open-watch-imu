"""What Phase F adds to the training data: strict pull-ups that hardly tip the forearm, bodies that sway as far as that and do
nothing, and heavy barbells with everything that comes before the first rep.

The Phase E champion needed 0.3 on its activity logit to pass the gate for strict pull-ups, on one seed out of two. It had
never seen one: the smallest pull-up of `phasee_curriculum` tips the forearm by 10 degrees, and scaling larger ones down
in training keeps the pace of the larger ones. A strict pull-up of 5 to 12 degrees takes 3 to 6.5 s. The same model sees
heavy squats and deadlifts, whose forearm hardly turns at all, with half a doubt, because the simulator's take 3 s and
people grind and breathe between the reps.

- `strict_pull_ups`: 5 to 14 degrees from end to end, slow, in all four grips, out of a hang and back into it.
- `swaying_hangs`: the same grips, the same tremor, the same way up to the bar, and as much tilt. What is missing is what
  makes a rep: leaving the hang to one side, on purpose, and coming back to it.
- `heavy_sets`: one to six reps at 2.5 to 9 s, with breaths at lockout, landing with a knock or without a sound. One in
  five has no name (`hauled`), so that a load going slowly up and down is lifting whatever the grip. The bar
  is taken out of the rack, carried two steps back and settled, or gripped on the floor and pulled tight.
- `heavy_setups`: all of that, and then the lifter puts it back.

None of this shares a line or a number with `strict_suite.py`, `benchmark.py` or the short sets in `eval_e2e.py`, which
candidates are judged by. They write down a tilting forearm. Here an arm is solved between a hand and a shoulder.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from phased_curriculum import BEFORE, HEAVY, reach
from phasee_curriculum import HANGS, _direction, _hanging_forearm, _near, effort_of, shake, still, sway, with_surroundings
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from kinetix_ml import synthetic_bootstrap as sim
from kinetix_ml.datasets import Recording
from kinetix_ml.labels import NULL_INDEX, index_of

RATE = 50
P = sim.Pose
BACK, FORWARD, OUT, UP = sim.BACK, sim.FORWARD, sim.OUT, sim.UP

# MARK: On the bar


def _grip(rng: np.random.Generator) -> tuple:
    shares = np.array([h[0] for h in HANGS.values()])
    return list(HANGS.values())[rng.choice(len(shares), p=shares / shares.sum())]


def _tilt(fore: np.ndarray) -> float:
    """Degrees between the two directions of the forearm that are furthest apart."""
    return float(np.degrees(np.arccos(np.clip(fore @ fore.T, -1, 1)).max()))


def _towards_start(fore: np.ndarray, share: float) -> np.ndarray:
    """The same course of the forearm, but only `share` of the way out from where it hangs."""
    first = fore[0]
    axis = np.cross(first, fore)
    size = np.linalg.norm(axis, axis=1, keepdims=True)
    angle = np.arctan2(size[:, 0], fore @ first)
    return Rotation.from_rotvec(share * angle[:, None] * axis / np.maximum(size, 1e-9)).apply(first)


def slow_reps(rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray]:
    """`[T]` from 0 to 1 and back, and where the reps are, without a jolt and without a hurry."""
    seconds = sim.log_uniform(rng, (2.2, 6.8))
    share, pause = rng.uniform(0.36, 0.64), rng.uniform(0, 0.22)
    top = rng.uniform(0, 0.12)
    lead = int(rng.uniform(0.6, 4.0) * RATE)
    tired, bend_up, bend_down = rng.uniform(0, 0.4), rng.uniform(0.8, 1.25), rng.uniform(0.8, 1.25)
    parts, clock, rest = [np.zeros(lead)], lead, 0
    for rep in range(count):
        whole = seconds * (1 + tired * (rep / max(count - 1, 1)) ** 2) * np.exp(rng.normal(0, 0.08)) * RATE
        moving = whole * (1 - pause - top)
        high = rng.uniform(0.86, 1.0)
        up = high * sim.minimum_jerk(max(8, round(moving * share))) ** bend_up
        down = high * (1 - sim.minimum_jerk(max(8, round(moving * (1 - share)))) ** bend_down)
        cycle = [up, np.full(round(whole * top), high), down, np.zeros(round(whole * pause))]
        parts += cycle
        clock, rest = clock + sum(map(len, cycle)), len(cycle[-1])
    active = np.zeros(clock, bool)
    active[lead : clock - rest] = True
    parts.append(np.zeros(int(rng.uniform(0.6, 3.0) * RATE)))
    s = gaussian_filter1d(np.concatenate(parts), 2, mode="nearest")
    return s, np.concatenate([active, np.zeros(len(s) - clock, bool)])


def _sway(rng: np.random.Generator, n: int, degrees: float) -> np.ndarray:
    """`[n, 3]` radians by which a hanging body moves over its hands, `degrees` from end to end and never on purpose."""
    t = np.arange(n) / RATE
    kind = rng.random()
    if kind < 0.4:  # a pendulum that somebody set going, dying down or not
        period = rng.uniform(1.9, 3.2)
        beat = np.sin(2 * np.pi * t / period + rng.uniform(0, 2 * np.pi)) * np.exp(-t / rng.uniform(8, 90))
        beat += rng.uniform(0, 0.35) * np.sin(2 * np.pi * t / rng.uniform(1.4, 4.5) + rng.uniform(0, 2 * np.pi))
    elif kind < 0.8:  # drifts about as the shoulders tire and the hands re-grip
        beat = sim.smooth_noise(rng, n, 1.0, sim.log_uniform(rng, (0.9, 3.5)), 1)[:, 0]
    else:  # shifts its weight, once in a while and for good
        beat = np.zeros(n)
        for at in np.sort(rng.integers(0, n, rng.integers(1, 5))):
            step = sim.minimum_jerk(int(rng.uniform(0.5, 2.5) * RATE)) * rng.normal(0, 1)
            beat[at:] += np.concatenate([step, np.full(max(n - at - len(step), 0), step[-1])])[: n - at]
    beat = gaussian_filter1d(beat, 3, mode="nearest")
    beat = (beat - beat.mean()) / max(np.ptp(beat), 1e-6)
    axis = np.array([rng.normal(0, 0.4), 1, rng.normal(0, 0.25)])
    return np.deg2rad(degrees) * beat[:, None] * axis / np.linalg.norm(axis)


def _on_the_bar(lifter: sim.Lifter, rng: np.random.Generator, s: np.ndarray, degrees: float, swaying: float) -> np.ndarray:
    """`[T, 9]` a hand that stays on the bar while the body goes through `s` and sways by `swaying` degrees."""
    grip, n, pivot = _grip(rng), len(s), rng.uniform(0.07, 0.13)
    seed, course = int(rng.integers(2**32)), np.linspace(0, 1, 24)
    whole = _tilt(_hanging_forearm(lifter, np.random.default_rng(seed), course, pivot, grip))
    fore = _hanging_forearm(lifter, np.random.default_rng(seed), s, pivot, grip)
    fore = _towards_start(np.concatenate([_hanging_forearm(lifter, np.random.default_rng(seed), course[:1], pivot, grip), fore]), degrees / whole)[1:]
    wrist = sim.frame(fore, Rotation.from_rotvec([0, 0, np.deg2rad(rng.normal(0, 12))]).apply(grip[1]))
    roll = np.deg2rad(rng.normal(0, 5)) * s + sway(rng, n, rng.uniform(0.2, 2.0))
    wrist = Rotation.from_rotvec(_sway(rng, n, swaying)) * wrist * Rotation.from_rotvec(np.stack([roll, 0 * roll, 0 * roll], axis=1))
    wrist = wrist * Rotation.from_rotvec(np.deg2rad(sim.smooth_noise(rng, n, rng.uniform(0.05, 0.4) * lifter.steadiness, 1.2)))
    # Steel does not give. Wandering by 1.5 mm, as elsewhere, is already as much acceleration as the whole pull makes.
    position = -pivot * wrist.apply([1, 0, 0]) + sim.smooth_noise(rng, n, sim.log_uniform(rng, (0.00005, 0.0015)), 0.8)
    extra = sim.tremor(rng, n) * sim.log_uniform(rng, (0.002, 0.02))
    # Where the body turns around the bar gives a little. Somebody who hangs and re-grips makes it give as well.
    turns = np.flatnonzero(np.diff(np.sign(np.gradient(s))) != 0) if degrees else rng.integers(0, n, rng.integers(0, 5))
    peak = sim.log_uniform(rng, (0.01, 0.09))
    for at in turns:
        if rng.random() < 0.7:
            sim.add_at(extra, max(int(at) - 4, 0), sim.recoil(rng, peak * rng.uniform(0.4, 1.2)))
    return sim.imu_from_motion(wrist * lifter.strap, position, rng, extra)


def strict_pull_ups(count: int, seed: int, group: str) -> tuple[list[Recording], list[str]]:
    recordings = []
    for number, child in enumerate(np.random.SeedSequence([seed, 1414]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter = sim.Lifter.random(rng)
        s, active = slow_reps(rng, int(rng.choice([2, 3, 4, 5, 6, 8, 10], p=[0.05, 0.2, 0.15, 0.2, 0.15, 0.15, 0.1])))
        # The body is never quite still, but what it sways by is less than what it pulls.
        degrees = sim.log_uniform(rng, (5.2, 14))
        x = _on_the_bar(lifter, rng, s, degrees, rng.uniform(0, 0.28) * degrees)
        if rng.random() < 0.5:
            x, active = with_surroundings(x, active, lifter, rng)
        if rng.random() < 0.5:
            x = shake(x, rng, effort_of(active, rng))
        recordings.append(Recording(x, np.where(active, index_of("pull-up"), NULL_INDEX), active, f"{group}-{number}", "synthetic"))
    return recordings, ["getting-ready"] * len(recordings)


def swaying_hangs(count: int, seed: int, group: str) -> tuple[list[Recording], list[str]]:
    recordings = []
    for number, child in enumerate(np.random.SeedSequence([seed, 1515]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter, n = sim.Lifter.random(rng), int(rng.uniform(8, 22) * RATE)
        x = _on_the_bar(lifter, rng, np.zeros(n) + (0 if rng.random() < 0.8 else rng.uniform(0.2, 1)), 0.0, sim.log_uniform(rng, (0.8, 7.0)))
        active = np.zeros(n, bool)
        if rng.random() < 0.4:
            x, active = with_surroundings(x, active, lifter, rng)
        if rng.random() < 0.5:
            x = shake(x, rng, effort_of(active, rng))
        recordings.append(Recording.uniform(x, NULL_INDEX, False, f"{group}-{number}", "synthetic"))
    return recordings, ["swaying-hang"] * len(recordings)


# MARK: Under a barbell

# How else people hold the bar. A bar on the back pins the hand, and how far the elbow can come forward is up to the shoulders.
BAR_WAYS: dict[str, list[sim.Lift]] = {
    "barbell-back-squat": [
        sim.Lift(P((-0.3, 0.4, -0.9), (0.35, 0.1, 0.95), (-0.95, 0.1, 0.35), body=(0.02, 0, -0.55)), P((-0.25, 0.4, -0.9), (0.1, 0.1, 1), (-1, 0.1, 0.1)), begins_at_end=True, tilt_deg=11, roll_deg=12),
        sim.Lift(P((-0.8, 0.5, -0.3), (0.75, 0.15, 0.65), (-0.65, 0.2, 0.75), body=(0.04, 0, -0.48)), P((-0.75, 0.55, -0.5), (0.4, 0.15, 0.9), (-0.9, 0.2, 0.4)), begins_at_end=True, tilt_deg=11, roll_deg=12),
        sim.Lift(P((-0.6, 0.8, -0.4), (0.45, -0.15, 0.9), (-0.9, 0.1, 0.45), body=(0, 0, -0.45)), P((-0.55, 0.8, -0.5), (0.2, -0.15, 1), (-1, 0.1, 0.2)), begins_at_end=True, tilt_deg=11, roll_deg=12),
    ],
    "barbell-deadlift": [
        sim.Lift(P((0.1, 0.05, -1), (0.05, 0.0, -1), FORWARD, body=(0.08, 0, -0.6)), P((0, 0.08, -1), (0.08, 0.03, -1), FORWARD), hold_start=(0.4, 2.4), impact=0.6, roll_deg=12),
        sim.Lift(P((0.05, 0.1, -1), (0.0, 0.05, -1), BACK, body=(0.1, 0, -0.55)), P((0, 0.1, -1), (0.08, 0.05, -1), BACK), hold_start=(0.2, 1.8), impact=0.5, roll_deg=12),
        sim.Lift(P((0.02, 0.0, -1), (0.0, -0.05, -1), FORWARD, body=(0.03, 0, -0.45)), P((0, 0.0, -1), (0.05, -0.03, -1), FORWARD), hold_start=(0.2, 2.0), impact=0.3, roll_deg=12),
    ],
}  # fmt: skip


def grinding(lift: sim.Lift, rng: np.random.Generator) -> sim.Lift:
    """The same lift with a weight that leaves two or three reps at best, and a breath or two at the easy end."""
    up, down = sim.log_uniform(rng, (0.9, 4.2)), sim.log_uniform(rng, (0.9, 3.6))
    breath = (0.0, sim.log_uniform(rng, (0.3, 2.2)))
    easy, hard = ("hold_end", "hold_start") if lift.begins_at_end else ("hold_start", "hold_end")
    # Every simulated deadlift used to land with a knock, and the knock was what the models knew it by. Set down with care,
    # or on rubber, it is silent, and they saw a third of a lift.
    impact = 0.0 if not lift.impact or rng.random() < 0.5 else sim.log_uniform(rng, (0.03, 0.9))
    return replace(lift, concentric=(0.85 * up, 1.15 * up), eccentric=(0.85 * down, 1.15 * down), impact=impact, **{easy: breath, hard: (0.0, 0.5)})


def hauled(rng: np.random.Generator) -> sim.Lift:
    """A load that the legs move while the arm only holds it, in any grip and at any height: trap bars, hack squats, belts,
    sleds, logs. The hand goes up and down by 20 to 65 cm and the forearm hardly turns. It has no name here."""
    upper, fore = _direction(rng) * [1, 0.8, 1], _direction(rng) * [0.8, 0.5, 1]
    dorsal = _direction(rng)
    turned = Rotation.from_rotvec(np.deg2rad(rng.uniform(0, 22)) * _direction(rng))
    path = np.array([rng.normal(0, 0.07), rng.normal(0, 0.03), -rng.uniform(0.2, 0.65)])
    low = P(tuple(turned.apply(upper)), tuple(turned.apply(fore)), tuple(turned.apply(dorsal)), body=tuple(path))
    return sim.Lift(low, P(tuple(upper), tuple(fore), tuple(dorsal)), begins_at_end=bool(rng.random() < 0.5), roll_deg=8, tilt_deg=5)


def _steps(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Two or three small steps back with the bar on: a knock each, and the load settles in between."""
    x, at = x.copy(), rng.uniform(0.1, 0.5)
    for _ in range(int(rng.integers(2, 5))):
        rock = sim.knock(rng, sim.log_uniform(rng, (0.03, 0.3)))
        start = int(at * RATE)
        if start >= len(x) - 4:
            break
        part = slice(start, min(len(x), start + len(rock)))
        x[part, 0:3] += rock[: part.stop - part.start]
        at += rng.uniform(0.5, 1.1)
    return x


def getting_set(first: np.ndarray, rng: np.random.Generator, racked: bool) -> list[np.ndarray]:
    """What an arm does between reaching for a loaded bar and the first rep, as pieces that end near gravity `first`."""
    parts = [still(_near(first, rng), rng.uniform(0.3, 1.5), rng)] if rng.random() < 0.5 else []
    if racked:
        # Under the bar, up with it, and back from the rack.
        parts += [still(_tipped(first, rng, 10), rng.uniform(0.4, 2.5), rng), still(first, rng.uniform(1.2, 3.0), rng)]
        if rng.random() < 0.7:
            parts[-1] = _steps(parts[-1], rng)
    else:
        # Hands on the bar on the floor. The slack comes out in one or two tugs that go nowhere.
        wait = still(first, rng.uniform(1.0, 3.5), rng)
        for _ in range(int(rng.integers(0, 3))):
            pull = np.sin(np.linspace(0, np.pi, int(rng.uniform(0.3, 0.9) * RATE))) * rng.uniform(0.01, 0.06)
            at = int(rng.integers(0, max(1, len(wait) - len(pull))))
            wait[at : at + len(pull), 0:3] -= pull[:, None] * first
        parts.append(wait)
    parts.append(still(first, rng.uniform(0.2, 2.5), rng))
    return parts


def _tipped(gravity: np.ndarray, rng: np.random.Generator, degrees: float) -> np.ndarray:
    axis = np.cross(gravity, _direction(rng))
    return Rotation.from_rotvec(np.deg2rad(rng.uniform(1, degrees)) * axis / np.linalg.norm(axis)).apply(gravity)


def _chain(parts: list[np.ndarray], rng: np.random.Generator) -> tuple[np.ndarray, list[int]]:
    """Recordings one after the other, the hand moving from each to the next, and where each of them starts."""
    whole, starts = [parts[0]], [0]
    for part in parts[1:]:
        a, b = whole[-1][-1, 6:9], part[0, 6:9]
        apart = np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))
        # A bar that comes out of the rack turns the arm by a few degrees in half a second or so.
        whole.append(reach(a, b, rng.uniform(0.35, 1.2) if apart < 20 else rng.uniform(0.6, 1.8), rng))
        starts.append(sum(map(len, whole)))
        whole.append(part)
    return np.concatenate(whole).astype(np.float32), starts


# Hardly any overhead presses. Pressed over four seconds they push no harder than a pull-up, and with 11% of these sets the
# model called real assisted pull-ups presses.
HEAVY_DRAW = {"barbell-back-squat": 3.0, "barbell-deadlift": 3.0, "barbell-bench-press": 1.0, "barbell-incline-bench-press": 0.5, "barbell-overhead-press": 0.2}


HAULED = 0.2  # of the heavy sets


def _heavy(rng: np.random.Generator) -> tuple[str, sim.Lift, bool]:
    chances = np.array([HEAVY_DRAW.get(s, 0.8) for s in HEAVY])
    slug = str(rng.choice(HEAVY, p=chances / chances.sum()))
    ways = [sim.LIFTS[slug], *BAR_WAYS.get(slug, [])]
    return slug, ways[rng.integers(len(ways))], slug not in ("barbell-deadlift", "barbell-bent-over-row", "barbell-bicep-curl")


def heavy_sets(count: int, seed: int, group: str) -> tuple[list[Recording], list[str]]:
    recordings = []
    for number, child in enumerate(np.random.SeedSequence([seed, 1616]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter, (slug, lift, racked) = sim.Lifter.random(rng), _heavy(rng)
        if rng.random() < 0.5:
            # The simulator's arms are as unsteady as RecoFit's. Under a bar on the back there is nothing left to be unsteady with,
            # and a model that has only seen wavering lifts takes a steady one for rest.
            lifter = replace(lifter, steadiness=sim.log_uniform(rng, (0.04, 0.6)))
        if rng.random() < HAULED:
            slug, lift = "hauled", hauled(rng)
        reps = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.05, 0.08, 0.32, 0.2, 0.25, 0.1]))
        x, active = sim.simulate_set(slug, lifter, rng, reps, lift=grinding(lift, rng))
        before, after = (sim.simulate_null(str(rng.choice(BEFORE)), lifter, rng, rng.uniform(2, 5)) for _ in range(2))
        first, last = x[0, 6:9].astype(float), x[-1, 6:9].astype(float)
        into = getting_set(first, rng, racked)
        out = [still(_tipped(last, rng, 10), rng.uniform(0.2, 1.5), rng)] if rng.random() < 0.7 else []
        whole, starts = _chain([before, *into, x, *out, after], rng)
        mask = np.zeros(len(whole), bool)
        at = starts[1 + len(into)]
        mask[at : at + len(active)] = active
        if rng.random() < 0.8:
            whole = shake(whole, rng, effort_of(mask, rng))
        recordings.append(Recording(whole, np.where(mask, index_of(slug), NULL_INDEX), mask, f"{group}-{number}", "synthetic"))
    return recordings, ["getting-ready"] * len(recordings)  # what the time around the sets shows


def heavy_setups(count: int, seed: int, group: str) -> tuple[list[Recording], list[str]]:
    """Takes the bar, sets up, thinks better of it. As heavy, as shaky and as long as the way into a set, and none follows."""
    recordings = []
    for number, child in enumerate(np.random.SeedSequence([seed, 1717]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter, (slug, lift, racked) = sim.Lifter.random(rng), _heavy(rng)
        pose = sim.simulate_set(slug, lifter, rng, 1, lift=lift)[0]
        first, parts = pose[0, 6:9].astype(float), [sim.simulate_null(str(rng.choice(BEFORE)), lifter, rng, rng.uniform(2, 4))]
        for _ in range(int(rng.integers(1, 3))):
            parts += getting_set(first, rng, racked)
            parts.append(still(_tipped(first, rng, 6), rng.uniform(0.5, 4), rng))
        parts.append(sim.simulate_null(str(rng.choice(BEFORE)), lifter, rng, rng.uniform(2, 4)))
        whole = _chain(parts, rng)[0]
        if rng.random() < 0.8:
            whole = shake(whole, rng, effort_of(np.zeros(len(whole), bool), rng) * rng.uniform(1, 2.5))
        recordings.append(Recording.uniform(whole, NULL_INDEX, False, f"{group}-{number}", "synthetic"))
    return recordings, ["heavy-setup"] * len(recordings)
