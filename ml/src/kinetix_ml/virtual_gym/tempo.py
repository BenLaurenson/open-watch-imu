"""When a lifter moves: rep timing with fatigue, sticking points, pauses and uneven reps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .anthropometry import Lifter
from .kinematics import REF_RATE

Range = tuple[float, float]


@dataclass(frozen=True)
class Tempo:
    """Seconds for each phase. Progress is 0 where the concentric phase begins and 1 where it ends."""

    concentric: Range = (0.7, 1.7)
    eccentric: Range = (0.9, 2.6)
    hold_start: Range = (0.0, 0.4)
    hold_end: Range = (0.0, 0.5)
    begins_at_end: bool = False  # the first rep starts by lowering, as in a bench press
    sticking: float = 0.4  # where along the concentric phase the bar slows down
    alternate: float = 0.0  # share of sets where the arms take turns
    reps: tuple[int, int] = (3, 15)
    rush: Range = (0.45, 0.75)  # pace of the many people who hurry. The whole body cannot hurry as much as an arm.


@dataclass
class Reps:
    """The set as it unfolds, at REF_RATE."""

    progress: np.ndarray  # [T, 2] for each arm
    tired: np.ndarray  # [T] 0 on the first rep, 1 on the last
    work: np.ndarray  # [T] effort, scales tremor
    count: int  # reps of the arm that wears the watch
    start: float  # seconds, first movement
    stop: float  # seconds, end of the last rep
    turns: list[tuple[float, float]]  # (seconds, progress) wherever the direction changes

    def __len__(self) -> int:
        return len(self.tired)

    @classmethod
    def still(cls, level: float, seconds: float) -> Reps:
        n = max(int(seconds * REF_RATE), 2)
        return cls(np.full((n, 2), level), np.zeros(n), np.full(n, 0.8), 0, 0.0, 0.0, [])


def minimum_jerk(n: int) -> np.ndarray:
    """0 to 1 over n samples, the way people move a hand from one point to another."""
    t = np.linspace(0, 1, max(n, 2))
    return t**3 * (10 - 15 * t + 6 * t * t)


def _phase(n: int, skew: float, stick_at: float = 0.5, stick: float = 0.0) -> np.ndarray:
    """0 to 1 over n samples. `skew` below 1 starts quickly, `stick` slows the middle down."""
    n = max(n, 2)
    t = np.linspace(0, 1, 200) ** skew
    speed = (t * (1 - t)) ** 1.5 + 1e-3
    speed = speed * (1 - stick * np.exp(-(((np.linspace(0, 1, 200) - stick_at) / 0.14) ** 2)))
    place = np.concatenate([[0], np.cumsum((speed[1:] + speed[:-1]) / 2)])
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 200), place / place[-1])


def log_uniform(rng: np.random.Generator, bounds: Range) -> float:
    return float(np.exp(rng.uniform(*np.log(bounds))))


def perform(
    tempo: Tempo, lifter: Lifter, rng: np.random.Generator, count: int | None = None, pace: float = 1.0
) -> Reps:
    """One set, with the hold before and after it."""
    count = count or int(rng.integers(tempo.reps[0], tempo.reps[1] + 1))
    seconds = {
        "concentric": log_uniform(rng, tempo.concentric),
        "eccentric": log_uniform(rng, tempo.eccentric),
        "hold_start": rng.uniform(*tempo.hold_start),
        "hold_end": rng.uniform(*tempo.hold_end),
    }
    pace *= lifter.pace
    if tempo.concentric[1] > 1 and rng.random() < 0.35:  # many people rush, above all with light weights
        pace *= rng.uniform(*tempo.rush)
    slowing = rng.uniform(0, 0.75) * (0.5 + 0.5 * min(count / 10, 1.3))  # share of speed lost by the last rep
    jitter = rng.uniform(0.04, 0.13)
    skew_up, skew_down = rng.uniform(0.75, 1.15), rng.uniform(0.8, 1.2)
    stick, end = rng.uniform(0, 0.55), 1.0
    level = 1.0 if tempo.begins_at_end else 0.0
    lead, tail = rng.uniform(0.5, 2.5), rng.uniform(0.3, 1.5)
    if rng.random() < 0.15:
        tail = 0.12  # drops the weight straight after the last rep

    alternate = rng.random() < tempo.alternate
    parts = [np.full(int(lead * REF_RATE), level)]
    tired, work = [np.zeros(len(parts[0]))], [np.full(len(parts[0]), 0.7)]
    turns, clock = [], len(parts[0])
    for rep in range(count):
        fatigue = (rep / max(count - 1, 1)) ** 2
        last = fatigue if rep >= count - 2 else fatigue * 0.6

        def length(name: str, slower: float) -> int:
            return round(seconds[name] * pace * slower * np.exp(rng.normal(0, jitter)) * REF_RATE)

        end = rng.uniform(0.95, 1.0) - 0.08 * slowing * fatigue
        low = rng.uniform(0.0, 0.05) + 0.06 * slowing * fatigue
        up = _phase(
            length("concentric", 1 + slowing * fatigue), skew_up, tempo.sticking, min(stick + 0.45 * last, 0.88)
        )
        down = _phase(length("eccentric", 1 - 0.15 * slowing * fatigue), skew_down)
        top, bottom = length("hold_end", 1), length("hold_start", 1)
        if rep > count * 0.6 and rng.random() < 0.08:  # catches a breath in the easy position
            extra = int(rng.uniform(0.8, 2.2) * REF_RATE)
            top, bottom = (top + extra, bottom) if tempo.begins_at_end else (top, bottom + extra)
        rise, fall = low + (end - low) * up, None
        if tempo.begins_at_end:
            fall = level + (low - level) * down
            cycle = [(fall, 0.9), (np.full(bottom, low), 1.1), (rise, 1.5 + 0.7 * fatigue), (np.full(top, end), 0.8)]
            level = end
        else:
            rise = level + (end - level) * up
            fall = end + (low - end) * down
            cycle = [(rise, 1.5 + 0.7 * fatigue), (np.full(top, end), 1.3), (fall, 0.9), (np.full(bottom, low), 0.7)]
            level = low
        for number, (values, effort) in enumerate(cycle):
            if len(values) == 0:
                continue
            parts.append(values)
            tired.append(np.full(len(values), fatigue))
            work.append(np.full(len(values), effort))
            clock += len(values)
            if number in (0, 2):
                turns.append((clock / REF_RATE, float(values[-1])))
    # The pause after the last rep belongs to the hold that follows, not to the set.
    stop = clock - (len(cycle[-1][0]) if len(cycle[-1][0]) else 0)
    parts.append(np.full(int(tail * REF_RATE), level))
    tired.append(np.ones(len(parts[-1])))
    work.append(np.full(len(parts[-1]), 0.9))

    s = gaussian_filter1d(np.concatenate(parts), 2.5, mode="nearest")
    both = np.stack([s, s], axis=1)
    first, final = len(parts[0]) / REF_RATE, stop / REF_RATE
    if alternate:
        both, final = _take_turns(s, lifter, first, final)
    else:  # one arm is always a touch behind
        lag = int(abs(rng.normal(0, 0.02)) * REF_RATE)
        slow = int(rng.integers(2))
        both[lag:, slow] = s[: len(s) - lag]
    return Reps(
        progress=both,
        tired=np.concatenate(tired),
        work=gaussian_filter1d(np.concatenate(work), 12, mode="nearest"),
        count=count,
        start=first,
        stop=final,
        turns=turns,
    )


def _take_turns(s: np.ndarray, lifter: Lifter, first: float, final: float) -> tuple[np.ndarray, float]:
    """Squeezes each rep into the first half of its cycle so that the other arm can use the second half.

    The watch arm goes first. Each arm does every rep, at about twice the speed of the slow shared timing.
    """
    n, begin, end = len(s), int(first * REF_RATE), int(final * REF_RATE)
    body = s[begin:end]
    rest = s[0]
    # Find the bottoms between the reps and split there.
    low = np.abs(body - rest) < 0.12
    edges = [0, *[i for i in range(1, len(body)) if low[i] and not low[i - 1]], len(body)]
    mine, other = np.full(n, rest), np.full(n, rest)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        half = (b - a) // 2
        if half < 5:
            continue
        squeezed = np.interp(np.linspace(0, b - a - 1, half), np.arange(b - a), body[a:b])
        mine[begin + a : begin + a + half] = squeezed
        other[begin + a + half : begin + a + 2 * half] = squeezed
    both = np.stack([mine, other] if lifter.side == 0 else [other, mine], axis=1)
    return gaussian_filter1d(both, 2.5, axis=0, mode="nearest"), final
