"""What Phase E adds to the training data: loaded lifts at the pace of a gym, pull-ups in all their ways, and exercise
that has no class.

The simulators were too brisk and too steady. Somebody who trains seriously takes 3 to 7 s for a rep and pauses in between,
and under a load every arm trembles and turns about its own axis. RecoFit's training people all show it. The simulated
lifts did not, so the network took trembling for a mark of the 15 lifts that real people had done for it and would not
believe in a real pull-up, pulldown or cable row, which it knew from the simulators alone.

- `loaded_sets`: pull-ups whose elbows swing out and tuck in again, held apart by a dead hang, in four grips and with or
  without help from a machine; all other lifts at 3 to 8 s a rep; and lifts without a class, from wrist curls to
  machines, that teach what lifting is and nothing about its name.
- A few sets in a great hurry, so that "slow" does not become a mark of lifting.
- `loaded_rest`: a load that is held or carried from one place to the next and not lifted, with the same tremor and the
  same axial turning, so that neither of the two gives a set away.
- `holding_on`: a hand on a rail or a handlebar while the legs run, walk or pedal.
- `shake` adds a loaded arm's tremor to a recording. Its size is that of RecoFit's *training* people.

Nothing here is copied from the Apple Watch validation person, whose windows are what candidates are judged by.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from phased_curriculum import BEFORE, reach, slowed
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from kinetix_ml import synthetic_bootstrap as sim
from kinetix_ml.datasets import Recording
from kinetix_ml.labels import CLASS_LABELS, NULL_INDEX, UNKNOWN_EXERCISE, index_of

RATE = 50
G = 9.80665
P = sim.Pose
BACK, FORWARD, OUT, UP, FLOOR = sim.BACK, sim.FORWARD, sim.OUT, sim.UP, sim.FLOOR

# MARK: A loaded arm

ROUGH = butter(2, (4, 20), "bandpass", fs=RATE, output="sos")


def _rough(rng: np.random.Generator, n: int, axes: int) -> np.ndarray:
    pad = RATE
    noise = sosfiltfilt(ROUGH, rng.normal(size=(n + 2 * pad, axes)), axis=0)[pad : pad + n]
    return noise / noise.std(axis=0)


def shake(x: np.ndarray, rng: np.random.Generator, effort: np.ndarray | None = None) -> np.ndarray:
    """Tremor of 4 to 20 Hz, most of it about the forearm's own axis, where the muscles that hold the grip act.

    The case sits a few centimetres off that axis, so the turning shows as acceleration across the arm as well.
    """
    n = len(x)
    effort = np.ones(n) if effort is None else effort
    turning = np.stack([sim.log_uniform(rng, (0.05, 0.32)) * _rough(rng, n, 1)[:, 0],
                        *(sim.log_uniform(rng, (0.03, 0.14)) * _rough(rng, n, 2).T)], axis=1) * effort[:, None]  # fmt: skip
    out = rng.uniform(0.015, 0.04)
    across = -np.gradient(turning[:, 0], 1 / RATE) * out / G
    jolts = sim.log_uniform(rng, (0.02, 0.08)) * _rough(rng, n, 3) * rng.uniform(0.6, 1.4, 3) * effort[:, None]
    jolts[:, 1] += across
    y = x.copy()
    y[:, 0:3] += jolts
    y[:, 3:6] += turning
    return y.astype(np.float32)


def sway(rng: np.random.Generator, n: int, degrees: float) -> np.ndarray:
    """`[n]` radians by which the forearm turns to and fro about its own axis, without any rhythm."""
    return np.deg2rad(sim.smooth_noise(rng, n, degrees, sim.log_uniform(rng, (0.4, 2.0)), 1)[:, 0])


def effort_of(active: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tremor grows with the load on the arm: less before and after a set, and more from rep to rep."""
    n = len(active)
    done = np.cumsum(active) / max(active.sum(), 1)
    level = np.where(active, 0.8 + rng.uniform(0, 0.7) * done, rng.uniform(0.25, 0.7))
    return gaussian_filter1d(level * np.exp(sim.smooth_noise(rng, n, 0.3, 1.0, 1)[:, 0]), 10, mode="nearest")


# MARK: Pull-ups

# Hands on the bar, facing it, in metres from hand to shoulder, with the arm straight and at the top. `aside` is how far
# the hand is outside the shoulder.
HANGS = {
    "overhand": (0.30, BACK, (0.0, 0.16), (0.35, 1.0)),
    "wide": (0.16, BACK, (0.12, 0.30), (0.7, 1.0)),
    "chin-up": (0.25, FORWARD, (-0.05, 0.08), (0.0, 0.45)),
    "neutral": (0.29, OUT, (-0.05, 0.14), (0.0, 0.6)),
}


def reps_of(rng: np.random.Generator, count: int, pace: str, begins_at_end: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """`[T]` progress from 0 to 1 and back, and where the reps are. Rests of a second or two may lie between them."""
    up, down, bottom, top = {
        "assisted": ((1.0, 2.6), (1.4, 3.6), (0.0, 1.4), (0.0, 0.6)),
        "strict": ((0.8, 2.2), (1.0, 3.2), (0.0, 1.2), (0.0, 0.7)),
        "grinding": ((1.4, 3.4), (1.0, 3.0), (0.3, 3.0), (0.0, 0.5)),
        "brisk": ((0.5, 1.0), (0.6, 1.2), (0.0, 0.4), (0.0, 0.2)),
    }[pace]
    seconds = [sim.log_uniform(rng, up), sim.log_uniform(rng, down), rng.uniform(*bottom), rng.uniform(*top)]
    tired, bend_up, bend_down = rng.uniform(0, 0.6), rng.uniform(0.75, 1.3), rng.uniform(0.75, 1.3)
    lead = int(rng.uniform(0.6, 3.5) * RATE)
    parts, clock = [np.zeros(lead)], lead

    def length(k: int, slower: float = 1.0) -> int:
        return round(seconds[k] * slower * np.exp(rng.normal(0, 0.12)) * RATE)

    for rep in range(count):
        late = (rep / max(count - 1, 1)) ** 2
        high = rng.uniform(0.86, 1.0) * (1 - 0.15 * tired * late)
        rise = high * sim.minimum_jerk(length(0, 1 + tired * late)) ** bend_up
        fall = high * (1 - sim.minimum_jerk(length(1)) ** bend_down)
        cycle = [rise, np.full(length(3), high), fall, np.zeros(length(2, 1 + 2 * tired * late))]
        parts += cycle
        clock += sum(map(len, cycle))
    active = np.zeros(clock, bool)
    active[lead : clock - len(cycle[-1])] = True  # the hang after the last rep belongs to no rep
    parts.append(np.zeros(int(rng.uniform(0.6, 3.0) * RATE)))
    s = gaussian_filter1d(np.concatenate(parts), 2, mode="nearest")
    return s, np.concatenate([active, np.zeros(len(s) - clock, bool)])


def _hanging_forearm(lifter: sim.Lifter, rng: np.random.Generator, s: np.ndarray, pivot: float, grip: tuple) -> np.ndarray:
    """`[T, 3]` direction from elbow to hand while the shoulder rises beneath the bar, solved for the elbow."""
    _, _, aside, outward = grip
    depth = rng.uniform(0.5, 1.0) if rng.random() < 0.4 else rng.uniform(0.85, 1.0)
    upper, fore_length = lifter.upper_arm, lifter.forearm + pivot
    straight, top = (upper + fore_length) * rng.uniform(0.965, 0.998), rng.uniform(0.20, 0.32)
    # From hand to shoulder. The body moves back a little and the shoulders end up behind and below the bar.
    away = -rng.uniform(*aside)
    behind = rng.uniform(0.0, 0.26)
    low = np.array([-rng.uniform(0, 0.05), away, -np.sqrt(max(straight**2 - away**2, 0.05))])
    high = low + depth * (np.array([-behind, away * rng.uniform(0.8, 1.1), -top]) - low)
    shoulder = low + s[:, None] * (high - low)
    # Where the elbow points: out to the side by `flare`, more or less of it half way up.
    base, tuck = np.arccos(np.clip(rng.uniform(*outward), -1, 1)), rng.normal(0, 0.55)
    flare = base + tuck * s + rng.normal(0, 0.5) * np.sin(np.pi * s)
    points = np.stack([np.sin(flare), np.cos(flare), np.zeros(len(s))], axis=1) + rng.normal(0, 0.1, 3)

    reach = np.linalg.norm(shoulder, axis=1)
    toward = shoulder / reach[:, None]
    reach = np.minimum(reach, (upper + fore_length) * 0.999)
    cosine = np.clip((fore_length**2 + reach**2 - upper**2) / (2 * fore_length * reach), -1, 1)[:, None]
    sideways = sim.unit(points - (toward * points).sum(axis=1, keepdims=True) * toward)
    return -(cosine * toward + np.sqrt(1 - cosine**2) * sideways)


def pull_ups(lifter: sim.Lifter, rng: np.random.Generator, reps: int) -> tuple[np.ndarray, np.ndarray]:
    """The arm between a still hand and a shoulder that rises beneath the bar.

    The elbow goes out to the side on the way up and comes in at the top, some lifters' more and some hardly at all. So the
    forearm tips over and back within one rep, and turns about its own axis with the pull. The analytical simulator's
    elbow only ever goes one way. Shapes are drawn until the forearm tilts by about as much as was drawn first, 10 to 45
    degrees from end to end.
    """
    shares = np.array([h[0] for h in HANGS.values()])
    grip = list(HANGS.values())[rng.choice(len(shares), p=shares / shares.sum())]
    pace = str(rng.choice(["assisted", "strict", "grinding", "brisk"], p=[0.36, 0.34, 0.2, 0.1]))
    s, active = reps_of(rng, reps, pace)
    n, pivot = len(s), rng.uniform(0.07, 0.13)
    wanted, course, best = sim.log_uniform(rng, (10, 45)), np.linspace(0, 1, 24), None
    for _ in range(16):
        seed = int(rng.integers(2**32))
        fore = _hanging_forearm(lifter, np.random.default_rng(seed), course, pivot, grip)
        tilt = float(np.degrees(np.arccos(np.clip(fore @ fore.T, -1, 1)).max()))
        if best is None or abs(np.log(tilt / wanted)) < best[0]:
            best = abs(np.log(tilt / wanted)), seed
        if best[0] < 0.15:
            break
    fore = _hanging_forearm(lifter, np.random.default_rng(best[1]), s, pivot, grip)

    wrist = sim.frame(fore, Rotation.from_rotvec([0, 0, np.deg2rad(rng.normal(0, 12))]).apply(grip[1]))
    # A bar or a handle that turns, and hands that give, let the forearm roll with the pull.
    roll = np.deg2rad(rng.normal(0, 14)) * s + np.deg2rad(rng.normal(0, 9)) * np.sin(np.pi * s) + sway(rng, n, rng.uniform(0.3, 3.5))
    swing = sim._hang_swing(rng, n, abs(rng.normal(0, 1.2)) * (0.3 if pace == "assisted" else 1), decay=rng.uniform(3, 20))
    wrist = Rotation.from_rotvec(swing) * wrist * Rotation.from_rotvec(np.stack([roll, 0 * roll, 0 * roll], axis=1))
    wander = sim.smooth_noise(rng, n, rng.uniform(0.1, 0.8) * lifter.steadiness, 1.0)
    wrist = wrist * Rotation.from_rotvec(np.deg2rad(wander))
    position = -pivot * wrist.apply([1, 0, 0]) + sim.smooth_noise(rng, n, 0.0015, 0.8)
    extra = np.zeros((n, 3))
    if pace != "assisted":
        peak = sim.log_uniform(rng, (0.02, 0.1))
        for at in np.flatnonzero(np.diff(np.sign(np.gradient(s))) != 0):
            if rng.random() < 0.5:
                sim.add_at(extra, max(at - 4, 0), sim.recoil(rng, peak * rng.uniform(0.4, 1.2)))
    return sim.imu_from_motion(wrist * lifter.strap, position, rng, extra), active


# MARK: Lifts at the pace of a gym


def unhurried(lift: sim.Lift, rng: np.random.Generator) -> sim.Lift:
    """The same lift as somebody does it who counts the seconds: 3 to 8 s a rep, with pauses at either end.

    Many pull or press as fast as the load lets them and take three or four seconds on the way back. Then most of a rep
    is a slow drift, and a window of it shows hardly any movement at all.
    """
    up = sim.log_uniform(rng, (0.4, 0.9) if rng.random() < 0.4 else (0.8, 2.4))
    down = sim.log_uniform(rng, (1.1, 4.2))
    return replace(
        lift,
        concentric=(0.85 * up, 1.15 * up), eccentric=(0.85 * down, 1.15 * down),
        hold_start=(0.0, 1.2), hold_end=(0.0, 1.2),
        roll_deg=lift.roll_deg * 1.4, tilt_deg=lift.tilt_deg * 1.2,
    )  # fmt: skip


# More ways to do lifts that have a class. Benches and handles change where the arm points.
OTHER_WAYS: dict[str, list[sim.Lift]] = {
    "dumbbell-bicep-curl": [
        # Lying back on an incline bench, the upper arm hangs behind the body.
        sim.Lift(P((-0.35, 0.15, -1), (-0.1, 0.18, -1), (0.1, 1, 0)), P((-0.2, 0.15, -1), (0.35, 0.1, 1), (0.85, 0.5, 0.2)), roll_deg=17),
        sim.Lift(P((-0.3, 0.12, -1), (0.0, 0.12, -1), (-0.6, 0.8, 0)), P((-0.1, 0.12, -1), (0.25, 0.0, 1), (0.9, 0.35, 0)), roll_deg=17),
    ],
    "seated-cable-row": [
        # The close V-shaped handle, and a wider neutral bar. The torso leans in at the reach and back at the pull.
        sim.Lift(P((0.9, 0.0, -0.5), (1, -0.12, -0.25), OUT, body=(0.12, 0, 0)), P((-0.6, 0.15, -0.8), (1, -0.25, 0.05), OUT, body=(-0.08, 0, 0)), hold_end=(0, 1.2), roll_deg=15),
        sim.Lift(P((0.95, 0.12, -0.35), (1, 0.05, -0.28), (0, 1, 0.15), body=(0.06, 0, 0)), P((-0.5, 0.35, -0.8), (1, -0.05, -0.02), (0, 1, 0.15), body=(-0.03, 0, 0)), hold_end=(0, 1.2), roll_deg=15),
    ],
    "lat-pulldown": [
        # The torso leans back and the elbows come forward, so the bar ends up in front of the collarbone.
        sim.Lift(P((0.35, 0.5, 1), (0.25, 0.2, 1), BACK), P((0.1, 0.7, -0.7), (0.4, -0.1, 1), BACK, body=(-0.08, 0, 0)), roll_deg=12),
        sim.Lift(P((0.25, 0.2, 1), (0.2, 0.0, 1), OUT), P((0.1, 0.3, -0.9), (0.35, 0.1, 1), OUT, body=(-0.08, 0, 0)), roll_deg=12),
    ],
    "dumbbell-shoulder-press": [
        # Leaning against a steep bench, arms a little in front of the body.
        sim.Lift(P((0.35, 0.8, -0.5), (0.1, 0.1, 1), (-1, 0.2, 0)), P((0.2, 0.3, 1), (0.02, -0.12, 1), (-1, 0.1, 0)), roll_deg=16),
    ],
    "dumbbell-lateral-raise": [
        sim.Lift(P((0.1, 0.15, -1), (0.15, 0.1, -1), (0.25, 1, 0)), P((0.3, 1, -0.2), (0.45, 1, -0.25), (0, 0.2, 1)), roll_deg=14, tilt_deg=9),
    ],
}  # fmt: skip

# Lifts whose wrist path says "lifting" but that have no class of their own.
UNCLASSED: dict[str, tuple[float, list[sim.Lift]]] = {
    "wrist-curl": (3.0, [
        # The forearm lies on the thigh, a bench or the knee, and only what the hand pulls along moves.
        sim.Lift(P((0.5, 0.1, -0.9), (1, 0.0, -0.15), FLOOR), P((0.5, 0.1, -0.9), (1, 0.0, 0.12), FLOOR), hold_end=(0, 0.8), roll_deg=22, tilt_deg=9),
        sim.Lift(P((0.5, 0.1, -0.9), (1, -0.1, -0.2), UP), P((0.5, 0.1, -0.9), (1, -0.1, 0.05), UP), hold_end=(0, 0.8), roll_deg=22, tilt_deg=9),
        sim.Lift(P((-0.1, 0.1, -1), (0.0, 0.05, -1), BACK), P((-0.1, 0.1, -1), (-0.25, 0.05, -1), BACK), hold_end=(0, 0.8), roll_deg=15),
        sim.Lift(P((0.2, 0.1, -1), (1, 0.0, -0.1), OUT), P((0.2, 0.1, -1), (1, 0.0, 0.2), OUT), hold_end=(0, 0.8), roll_deg=18),
    ]),
    "preacher-curl": (1.5, [
        sim.Lift(P((0.75, 0.1, -0.6), (0.8, 0.1, -0.55), (-0.5, 0.2, -0.8)), P((0.75, 0.1, -0.6), (-0.05, 0.05, 1), (0.9, 0.3, 0.1)), roll_deg=17),
        sim.Lift(P((0.4, -0.3, -0.9), (0.2, -0.1, -1), (-0.3, 1, 0)), P((0.4, -0.3, -0.9), (0.2, -0.6, 0.8), (0.8, 0.4, 0.4)), roll_deg=17),
    ]),
    "cable-curl": (1.0, [
        sim.Lift(P((0.05, 0.1, -1), (0.4, 0.1, -0.9), (-0.8, 0.5, -0.4)), P((0.2, 0.1, -1), (0.3, 0.0, 1), (0.9, 0.3, 0)), roll_deg=15),
    ]),
    "machine-extension": (1.5, [
        # Elbows on a pad, the hands go from beside the head down to straight arms.
        sim.Lift(P((0.8, 0.15, -0.4), (0.1, -0.05, 1), OUT), P((0.8, 0.15, -0.4), (1, 0.05, -0.35), OUT), roll_deg=22, tilt_deg=10),
        sim.Lift(P((0.8, 0.15, -0.4), (-0.3, -0.05, 1), BACK), P((0.8, 0.15, -0.4), (0.9, 0.05, -0.5), UP), roll_deg=18, tilt_deg=10),
    ]),
    "cable-overhead-extension": (0.7, [
        sim.Lift(P((0.7, 0.1, 0.8), (-0.7, -0.2, 0.5), OUT), P((0.7, 0.1, 0.7), (0.9, 0.0, 0.5), OUT), roll_deg=18),
    ]),
    "machine-chest-press": (1.2, [
        sim.Lift(P((-0.3, 0.8, -0.4), (1, 0.05, 0.05), UP), P((0.9, 0.3, -0.05), (1, -0.1, 0.05), UP), roll_deg=15),
        sim.Lift(P((-0.3, 0.5, -0.7), (1, 0.0, 0.1), OUT), P((0.9, 0.2, -0.1), (1, -0.05, 0.05), OUT), roll_deg=15),
    ]),
    "machine-row": (1.2, [
        sim.Lift(P((1, 0.2, -0.1), (1, 0.05, 0.0), UP, body=(0.03, 0, 0)), P((-0.4, 0.8, -0.3), (1, -0.1, 0.1), UP), roll_deg=15),
        sim.Lift(P((0.8, 0.15, 0.6), (0.9, 0.1, 0.5), OUT), P((-0.3, 0.4, -0.8), (0.9, 0.0, 0.6), OUT), roll_deg=15),
    ]),
    "t-bar-row": (1.0, [
        sim.Lift(P((0.4, 0.15, -1), (0.45, 0.0, -0.9), (0.6, 0.7, 0.3)), P((-0.8, 0.4, 0.0), (0.35, -0.3, -0.9), (0.6, 0.7, 0.2), body=(0, 0, 0.04)), roll_deg=18),
        sim.Lift(P((0.3, 0.1, -1), (0.35, 0.0, -0.95), OUT), P((-0.8, 0.2, 0.1), (0.3, -0.05, -1), OUT, body=(0, 0, 0.05)), roll_deg=15),
    ]),
    "cable-lateral-raise": (1.0, [
        sim.Lift(P((0.1, -0.1, -1), (0.1, -0.35, -0.9), (0.3, 0.9, -0.3)), P((0.25, 1, -0.05), (0.3, 1, 0.0), (0, 0.0, 1)), roll_deg=15),
    ]),
    "cable-fly": (1.2, [
        sim.Lift(P((0.0, 1, 0.1), (0.25, 1, 0.15), (-0.8, 0.2, 0.3)), P((0.9, 0.25, -0.2), (1, -0.35, -0.1), (0.2, 0.9, 0.3)), roll_deg=20),
        sim.Lift(P((0.0, 0.9, 0.5), (0.3, 0.9, 0.4), (-0.8, 0.3, 0.2)), P((0.7, 0.3, -0.7), (0.8, -0.3, -0.6), (0.2, 0.9, 0.1)), roll_deg=20),
    ]),
    "calf-raise": (0.8, [
        sim.Lift(P((0, 0.1, -1), (0.08, 0.05, -1), OUT), P((0, 0.1, -1), (0.08, 0.05, -1), OUT, body=(0.02, 0, 0.1)), hold_end=(0.1, 1.2), roll_deg=18),
    ]),
    "upright-row": (0.7, [
        sim.Lift(P((0.1, 0.1, -1), (0.15, -0.05, -1), FORWARD), P((0.1, 1, 0.2), (0.15, -0.6, -0.8), FORWARD), roll_deg=14),
    ]),
    "hip-thrust": (0.7, [
        sim.Lift(P((0.4, 0.4, -0.8), (0.8, 0.1, -0.5), (0.4, 0, 0.9)), P((0.5, 0.4, -0.4), (0.9, 0.1, -0.1), (0.1, 0, 1), body=(0, 0, 0.2)), hold_end=(0.1, 1.2), roll_deg=15),
    ]),
    "pullover": (0.6, [
        sim.Lift(P((-0.8, 0.1, 0.4), (-1, 0.0, 0.3), (-0.3, 0.4, -0.9)), P((-0.05, 0.1, 1), (-0.1, 0.0, 1), (-0.9, 0.4, 0)), roll_deg=15),
        sim.Lift(P((0.7, 0.15, 0.7), (0.8, 0.05, 0.6), (-0.4, 0.2, 0.9)), P((0.25, 0.15, -1), (0.35, 0.05, -1), FORWARD), roll_deg=13),
    ]),
    "landmine-press": (0.5, [
        sim.Lift(P((0.2, 0.3, -0.9), (0.5, 0.0, 0.9), OUT), P((0.75, 0.15, 0.6), (0.7, -0.05, 0.8), OUT), roll_deg=15),
    ]),
}  # fmt: skip


def _direction(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def any_lift(rng: np.random.Generator) -> sim.Lift:
    """A lift nobody has a name for: two poses of the arm that a joint or two can carry a load between."""
    upper = _direction(rng) * [1, 0.8, 1] + [0.3, 0.3, -0.2]
    fore, dorsal = _direction(rng), _direction(rng)
    turn = np.deg2rad(rng.uniform(25, 120))
    axis = np.cross(fore, _direction(rng))
    moved = Rotation.from_rotvec(turn * rng.uniform(0.3, 1) * axis / np.linalg.norm(axis))
    raised = Rotation.from_rotvec(turn * rng.uniform(0, 0.8) * _direction(rng))
    return sim.Lift(P(tuple(upper), tuple(fore), tuple(dorsal)), P(tuple(raised.apply(upper)), tuple(moved.apply(fore)), tuple(moved.apply(dorsal))), roll_deg=10)


HURRIED = {"push-up": 9.0, "tricep-dip": 1.0, "dumbbell-shoulder-press": 1.0, "dumbbell-bicep-curl": 1.0, "dumbbell-lateral-raise": 0.7,
           "dumbbell-single-arm-row": 0.7, "kettlebell-swing": 0.5, "dumbbell-lunge": 0.5}  # fmt: skip


def hurried(lifter: sim.Lifter, rng: np.random.Generator) -> tuple[str, np.ndarray, np.ndarray]:
    """As many as possible, as fast as possible: 0.55 to 1.1 s a rep. So quick that they pass for running on the spot."""
    slug = str(rng.choice(list(HURRIED), p=np.array(list(HURRIED.values())) / sum(HURRIED.values())))
    reps, seconds = int(rng.integers(8, 28)), rng.uniform(0.55, 1.1)
    if slug in sim.SUPPORTED_LIFTS:
        # Whoever hurries does not go all the way. Some hardly do more than pulse.
        x, active = sim.simulate_supported_set(slug, lifter, rng, reps, quiet=True, depth=(0.14, 0.9))
        x, active = slowed(x, active, min(1.0, seconds * reps * RATE / active.sum()))
        # The body falls and is caught, once a rep. When the forearm hardly tilts, that jolt is all there is to see.
        at = np.linspace(0, reps, int(active.sum())) % 1.0
        jolt = np.exp(-(((at - rng.uniform(0.3, 0.7)) / rng.uniform(0.06, 0.16)) ** 2))
        x[active, 0:3] -= sim.log_uniform(rng, (0.05, 0.35)) * (jolt - jolt.mean())[:, None] * x[active, 6:9]
        return slug, x, active
    half = (0.42 * seconds / lifter.pace, 0.5 * seconds / lifter.pace)
    lift = replace(sim.LIFTS[slug], concentric=half, eccentric=half, hold_start=(0, 0.05), hold_end=(0, 0.05))
    return slug, *sim.simulate_set(slug, lifter, rng, reps, lift=lift)


# MARK: Getting ready


def still(gravity: np.ndarray, seconds: float, rng: np.random.Generator) -> np.ndarray:
    """`[T, 9]` an arm that waits with gravity where it is, give or take a degree or two."""
    n = max(8, round(seconds * RATE))
    wander = np.deg2rad(sim.smooth_noise(rng, n, rng.uniform(0.2, 1.6), 1.4))
    turn = Rotation.from_rotvec(wander - wander[0])
    gyro = np.gradient(wander, 1 / RATE, axis=0)
    down = turn.inv().apply(gravity / np.linalg.norm(gravity))
    return np.concatenate([rng.normal(0, 0.006, (n, 3)), gyro + rng.normal(0, 0.01, (n, 3)), down], axis=1).astype(np.float32)


def _near(gravity: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    axis = np.cross(gravity, _direction(rng))
    return Rotation.from_rotvec(np.deg2rad(rng.uniform(12, 70)) * axis / np.linalg.norm(axis)).apply(gravity)


def with_surroundings(x: np.ndarray, active: np.ndarray, lifter: sim.Lifter, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A set and the way into and out of it.

    A hand that has the bar already goes on moving with it for a while: the lifter sits down, kneels on the platform,
    takes the slack out of the cable. All of these go one way and none comes back, which is what tells them from a rep.
    """
    before, after = (sim.simulate_null(str(rng.choice(BEFORE)), lifter, rng, rng.uniform(2, 6)) for _ in range(2))
    into, out = [before], []
    first, last = x[0, 6:9].astype(float), x[-1, 6:9].astype(float)
    for _ in range(int(rng.choice([0, 1, 2], p=[0.3, 0.45, 0.25]))):
        into.append(still(_near(first, rng), rng.uniform(0.3, 2.0), rng))
    into.append(still(first, rng.uniform(0.2, 2.0), rng))
    if rng.random() < 0.8:
        out += [still(last, rng.uniform(0.1, 1.5), rng), still(_near(last, rng), rng.uniform(0.3, 1.8), rng)]
    parts, mask = [], []
    for number, part in enumerate([*into, x, *out, after]):
        if parts:
            quick = number == 1 or part is after
            parts.append(reach(parts[-1][-1, 6:9], part[0, 6:9], rng.uniform(0.5, 1.6) if quick else rng.uniform(0.7, 3.5), rng))
            mask.append(np.zeros(len(parts[-1]), bool))
        parts.append(part)
        mask.append(active if part is x else np.zeros(len(part), bool))
    return np.concatenate(parts).astype(np.float32), np.concatenate(mask)


# How often each lift with a class is drawn, pull-ups aside. The ones that no public dataset has count more.
CLASS_DRAW = {
    "seated-cable-row": 3.5, "lat-pulldown": 3.0, "barbell-overhead-press": 2.0, "dumbbell-shoulder-press": 2.0,
    "dumbbell-bicep-curl": 2.0, "barbell-bicep-curl": 1.5, "dumbbell-lateral-raise": 1.5, "dumbbell-rear-delt-fly": 1.5,
    "barbell-bench-press": 1.5, "barbell-incline-bench-press": 1.5, "dumbbell-hammer-curl": 1.5,
}  # fmt: skip


def loaded_sets(count: int, seed: int, group: str) -> tuple[list[Recording], list[str]]:
    """A quarter pull-ups, half other lifts with a class, a few of them in a hurry, and the rest without. Three in four with what came before and after."""
    recordings, kinds = [], []
    slugs = [s for s in CLASS_LABELS[1:] if s not in sim.SUPPORTED_LIFTS]
    chances = np.array([CLASS_DRAW.get(s, 1.0) for s in slugs])
    nameless = np.array([share for share, _ in UNCLASSED.values()])
    for number, child in enumerate(np.random.SeedSequence([seed, 1111]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter = sim.Lifter.random(rng)
        reps = int(rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12], p=[0.02, 0.04, 0.16, 0.1, 0.13, 0.15, 0.17, 0.14, 0.09]))
        chance = rng.random()
        if chance < 0.25:
            slug, label = "pull-up", index_of("pull-up")
            x, active = pull_ups(lifter, rng, reps)
        elif chance < 0.30:
            # Getting down to the floor and up again looks like one more push-up, above all after two of them.
            slug = "push-up" if rng.random() < 0.75 else "tricep-dip"
            label = index_of(slug)
            x, active = sim.simulate_supported_set(slug, lifter, rng, reps)
        elif chance < 0.40:
            slug, x, active = hurried(lifter, rng)
            label = index_of(slug)
        else:
            if chance < 0.81:
                slug = str(rng.choice(slugs, p=chances / chances.sum()))
                label, ways = index_of(slug), [sim.LIFTS[slug], *OTHER_WAYS.get(slug, [])]
                lift = ways[rng.integers(len(ways))]
            elif chance < 0.95:
                slug, label = str(rng.choice(list(UNCLASSED), p=nameless / nameless.sum())), UNKNOWN_EXERCISE
                lift = UNCLASSED[slug][1][rng.integers(len(UNCLASSED[slug][1]))]
            else:
                slug, label, lift = "any-lift", UNKNOWN_EXERCISE, any_lift(rng)
            x, active = sim.simulate_set(slug, lifter, rng, reps, lift=unhurried(lift, rng))
        if rng.random() < 0.75:
            x, active = with_surroundings(x, active, lifter, rng)
        if rng.random() < 0.8:
            x = shake(x, rng, effort_of(active, rng))
        recordings.append(Recording(x, np.where(active, label, NULL_INDEX), active, f"{group}-{number}", "synthetic"))
        # What the time around the set shows.
        kinds.append("hurried" if 0.30 <= chance < 0.40 else "getting-ready" if label != UNKNOWN_EXERCISE else slug)
    return recordings, kinds


def loaded_rest(count: int, seed: int, group: str) -> tuple[list[Recording], list[str]]:
    """Holding a load, a bar or oneself, with everything a set has but the reps."""
    recordings, kinds = [], []
    slugs = [s for s in CLASS_LABELS[1:] if s not in sim.SUPPORTED_LIFTS]
    for number, child in enumerate(np.random.SeedSequence([seed, 1212]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter, n = sim.Lifter.random(rng), int(rng.uniform(8, 22) * RATE)
        if number % 4 == 3:
            # Takes the bar, settles, waits and lets go again: all of a set but the set. Hands on a bar above the head most
            # of all, because stepping on and off below it tips the forearm as far as half a pull-up does.
            slug = "pull-up" if rng.random() < 0.5 else str(rng.choice(["lat-pulldown", "push-up", "tricep-dip", *slugs]))
            pose = pull_ups(lifter, rng, 1)[0] if slug == "pull-up" else sim.simulate_set(slug, lifter, rng, 1)[0]
            wait = still(pose[0, 6:9].astype(float), rng.uniform(0.8, 5), rng)
            x, _ = with_surroundings(wait, np.zeros(len(wait), bool), lifter, rng)
            kind = "getting-ready"
        elif number % 4 == 0:
            # From one place to the next with something in the hands, slowly and never back.
            here = _direction(rng)
            parts = [still(here, rng.uniform(0.5, 3), rng)]
            while sum(map(len, parts)) < n:
                there = _near(here, rng)
                parts += [reach(here, there, sim.log_uniform(rng, (0.6, 4.0)), rng), still(there, rng.uniform(0.3, 3), rng)]
                here = parts[-1][-1, 6:9].astype(float)
            x, kind = np.concatenate(parts), "settling"
        elif number % 4 == 1:
            name = str(rng.choice(["dead-hang", "dead-hang", "plank", "dip-support"]))
            x = sim.simulate_null(name, lifter, rng, n / RATE)
            kind = {"dip-support": "dip-support-hold"}.get(name, name)
        else:
            lift = sim.LIFTS[str(rng.choice(slugs))]
            pose = lift.end if rng.random() < 0.5 else lift.start
            _, wrist = sim._varied(pose, np.deg2rad(rng.normal(0, 14)), rng.normal(0, 0.12, 3), rng)
            turning = np.stack([sway(rng, n, sim.log_uniform(rng, (0.4, 4.0))), *np.deg2rad(sim.smooth_noise(rng, n, rng.uniform(0.3, 2.0), 1.6, 2)).T], axis=1)
            place = sim.smooth_noise(rng, n, rng.uniform(0.002, 0.012), 1.3)
            x, kind = sim.imu_from_motion(wrist * Rotation.from_rotvec(turning) * lifter.strap, place, rng), "loaded-hold"
        x = shake(x, rng, np.exp(sim.smooth_noise(rng, len(x), 0.3, 1.5, 1)[:, 0]))
        recordings.append(Recording.uniform(x, NULL_INDEX, False, f"{group}-{number}", "synthetic"))
        kinds.append(kind)
    return recordings, kinds


def holding_on(count: int, seed: int, group: str) -> tuple[list[Recording], list[str]]:
    """A hand on the rail of a treadmill, the bars of a bicycle or elliptical, a pram or a trolley, while the legs work.

    The body sways and bounces over a hand that stays put, once for each stride and once for each step. The forearm rocks
    by a few degrees, as evenly as in quick push-ups. It points ahead and not down at the floor.
    """
    recordings = []
    for number, child in enumerate(np.random.SeedSequence([seed, 1313]).spawn(count)):
        rng = np.random.default_rng(child)
        lifter, n = sim.Lifter.random(rng), int(rng.uniform(10, 24) * RATE)
        t = np.arange(n) / RATE
        ahead = np.deg2rad(rng.uniform(-55, 25))  # below or above the horizon
        fore = np.array([np.cos(ahead), rng.normal(0, 0.3), np.sin(ahead)])
        # On top of a bar, around the side of a rail, or however a band sits that is not at the wrist.
        roll = rng.uniform(-np.pi, np.pi) if rng.random() < 0.65 else rng.choice([0.0, np.pi / 2]) + rng.normal(0, 0.35)
        wrist = sim.frame(fore, np.array([0.05, np.sin(roll), np.cos(roll)]))
        stride = sim.log_uniform(rng, (0.6, 1.7))
        phase = 2 * np.pi * stride * t + sim.smooth_noise(rng, n, rng.uniform(0.05, 0.4), 2, 1)[:, 0] + rng.uniform(0, 2 * np.pi)
        sway_, step = np.sin(phase), np.sin(2 * phase + rng.uniform(0, 2 * np.pi))
        size = np.deg2rad(sim.log_uniform(rng, (0.6, 6.0))) * np.exp(sim.smooth_noise(rng, n, 0.25, 3, 1)[:, 0])
        rock = size[:, None] * (sway_[:, None] * _direction(rng) + rng.uniform(0, 0.8) * step[:, None] * _direction(rng))
        rock += np.deg2rad(sim.smooth_noise(rng, n, rng.uniform(0.5, 4), 4))
        rock[:, 0] += sway(rng, n, rng.uniform(0.3, 2))
        wrist = wrist * Rotation.from_rotvec(rock)
        extra, landing = np.zeros((n, 3)), sim.log_uniform(rng, (0.01, 0.25))
        extra[:, 2] = sim.log_uniform(rng, (0.01, 0.12)) * step
        for strike in np.arange(rng.uniform(0, 0.4), n / RATE, 0.5 / stride):
            sim.add_at(extra, int(strike * RATE), sim.knock(rng, landing))
        position = -rng.uniform(0.07, 0.13) * wrist.apply([1, 0, 0])
        x = sim.imu_from_motion(wrist * lifter.strap, position, rng, extra)
        recordings.append(Recording.uniform(shake(x, rng), NULL_INDEX, False, f"{group}-{number}", "synthetic"))
    return recordings, ["holding-on"] * len(recordings)
