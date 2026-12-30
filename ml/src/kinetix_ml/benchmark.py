"""A distal-wrist test for push-ups, pull-ups and dips that does not come from the training simulator.

`synthetic_bootstrap` solves an arm. This writes down a tilting forearm directly: how far, which way and how
fast, with the give of the bar, muscle tremor and sensor noise on top. A model that has only memorised the
simulator's quirks fails here. It is still made-up data. Passing says the model handles small, slow, clean
reps in every grip, not that it works on a person.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .datasets import SAMPLE_RATE, STANDARD_GRAVITY, Recording, WindowSet, build_windows
from .labels import NULL_INDEX, index_of
from .metrics import predict, softmax
from .model import ExerciseEncoder

Range = tuple[float, float]
FLOOR, BAR = 1.0, -1.0  # sign of gravity along the forearm


@dataclass(frozen=True)
class Case:
    exercise: str  # "null" for holds
    hand: float  # FLOOR or BAR
    elbow: tuple[float, float]  # which way the elbow leaves the vertical, along the watch's +Y and +Z
    tilt: Range  # degrees between the two ends of a rep
    period: Range = (1.4, 4.0)  # seconds per rep
    still: Range = (0.03, 0.07)  # metres from the watch to the still point
    recoil: Range = (0.01, 0.05)  # g
    sway: Range = (0.0, 1.0)  # degrees


CASES: dict[str, Case] = {
    "push-up / standard": Case("push-up", FLOOR, (0.7, -0.7), (15, 35)),
    "push-up / wide": Case("push-up", FLOOR, (0.95, -0.3), (8, 20)),
    "push-up / diamond": Case("push-up", FLOOR, (-0.1, -1), (15, 38)),
    "push-up / slow, small tilt": Case("push-up", FLOOR, (0.7, -0.7), (8, 15), period=(3.2, 5.5)),
    # The same wrist motion as a dip. Only the routine can tell which it is.
    "push-up / handles": Case("push-up", FLOOR, (0.85, 0.5), (12, 30), still=(0.08, 0.13)),
    "pull-up / overhand": Case("pull-up", BAR, (0.9, -0.45), (10, 22), (2.0, 5.0), (0.08, 0.13), (0.03, 0.12), (0, 2)),
    "pull-up / wide": Case("pull-up", BAR, (1, -0.1), (8, 20), (2.0, 5.0), (0.08, 0.13), (0.03, 0.12), (0, 2)),
    "pull-up / chin-up": Case("pull-up", BAR, (-0.25, 1), (8, 22), (2.0, 5.0), (0.08, 0.13), (0.03, 0.12), (0, 2)),
    "pull-up / neutral": Case("pull-up", BAR, (1, 0.3), (8, 22), (2.0, 5.0), (0.08, 0.13), (0.03, 0.12), (0, 2)),
    "pull-up / strict, small tilt": Case(
        "pull-up", BAR, (0.9, -0.45), (6, 12), (3.0, 6.0), (0.08, 0.13), (0.03, 0.08), (0, 1.5)
    ),
    "tricep-dip / parallel bars": Case(
        "tricep-dip", FLOOR, (1, 0.25), (12, 30), (1.6, 4.5), (0.08, 0.13), (0.015, 0.07)
    ),
    "null / plank": Case("null", FLOOR, (0.7, -0.7), (0, 0), sway=(0, 2)),
    "null / dead hang": Case("null", BAR, (0.9, -0.45), (0, 0), still=(0.08, 0.13), sway=(0, 1.5)),
    # Swaying tilts the forearm up to 6 degrees from end to end, which is where a strict pull-up begins.
    "null / dead hang, swaying": Case("null", BAR, (0.9, -0.45), (0, 0), still=(0.08, 0.13), sway=(1.5, 3)),
    "null / dip support": Case("null", FLOOR, (1, 0.25), (0, 0), still=(0.08, 0.13), sway=(0, 2)),
}


def _drift(rng: np.random.Generator, n: int, seconds: float) -> np.ndarray:
    """`[n]` slow random drift between about -1 and 1."""
    sigma = seconds * SAMPLE_RATE
    noise = gaussian_filter1d(rng.normal(size=n + int(8 * sigma)), sigma)[int(4 * sigma) :][:n]
    return noise / max(np.abs(noise).max(), 1e-9)


def _tremor(rng: np.random.Generator, n: int) -> np.ndarray:
    """`[n, 3]` a few sine waves between 4 and 12 Hz, up to about 1."""
    t = np.arange(n)[:, None, None] / SAMPLE_RATE
    waves = np.sin(2 * np.pi * rng.uniform(4, 12, (1, 3, 5)) * t + rng.uniform(0, 2 * np.pi, (1, 3, 5)))
    return waves.mean(axis=2) * 1.6


def _bend(rng: np.random.Generator, n: int, period: float) -> tuple[np.ndarray, list[int]]:
    """`[n]` from 0 with a straight arm to 1 when bent, and the samples where the body turns around."""
    bend, turns, k = np.zeros(n), [], 0
    share, pause = rng.uniform(0.38, 0.62), rng.uniform(0, 0.15)
    while k < n:
        length = max(int(period * rng.uniform(0.9, 1.1) * SAMPLE_RATE), 20)
        phase = np.arange(length) / length / (1 - pause)
        cycle = np.where(phase < share, phase / share, (1 - phase) / (1 - share)).clip(0, 1)
        cycle = 0.5 - 0.5 * np.cos(np.pi * cycle)
        end = min(n, k + length)
        bend[k:end] = (cycle * rng.uniform(0.9, 1))[: end - k]
        turns += [k, k + int(length * (1 - pause) * share)]
        k += length
    return gaussian_filter1d(bend, 2, mode="nearest"), turns


def simulate_case(case: Case, rng: np.random.Generator, seconds: float = 20) -> np.ndarray:
    """`[T, 9]` channels from the middle of a set or a hold."""
    n = int(seconds * SAMPLE_RATE)
    bend, turns = _bend(rng, n, rng.uniform(*case.period))
    lean = rng.uniform(-6, 10)
    tilt = np.deg2rad(lean + rng.uniform(*case.tilt) * bend + rng.uniform(*case.sway) * _drift(rng, n, 1.0))
    rate = np.gradient(tilt) * SAMPLE_RATE

    # In the watch's frame, with the elbow leaning toward the unit vector `e`.
    x, e = np.array([1.0, 0, 0]), np.array([0.0, *case.elbow]) / np.hypot(*case.elbow)
    gravity = case.hand * (np.cos(tilt)[:, None] * x + np.sin(tilt)[:, None] * e)
    gyro = -rate[:, None] * np.cross(x, e)
    still = rng.uniform(*case.still)
    true = still * (np.gradient(rate)[:, None] * SAMPLE_RATE * e + rate[:, None] ** 2 * x)
    user = -true / STANDARD_GRAVITY + rng.uniform(0.004, 0.03) * _tremor(rng, n)
    gyro = gyro + rng.uniform(0.005, 0.05) * _tremor(rng, n)
    if case.exercise != "null":
        peak, hertz = rng.uniform(*case.recoil), rng.uniform(3, 8)
        for turn in turns:
            t = np.arange(max(n - turn, 0))[:25] / SAMPLE_RATE
            ring = peak * np.exp(-t / 0.1) * np.sin(2 * np.pi * hertz * t)
            user[turn : turn + len(t)] += ring[:, None] * gravity[turn : turn + len(t)]

    # The watch turned on the wrist, then what the sensors add.
    roll = np.deg2rad(rng.normal(0, 12))
    turned = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
    channels = np.concatenate([part @ turned.T for part in (user, gyro, gravity)], axis=1)
    noise = np.repeat([rng.uniform(0.002, 0.012), rng.uniform(0.003, 0.02), 0.001], 3)
    return (channels + rng.normal(size=channels.shape) * noise).astype(np.float32)


def case_windows(name: str, sets: int = 40, seed: int = 2026) -> WindowSet:
    case, label = CASES[name], index_of(CASES[name].exercise)
    recordings = [
        Recording.uniform(
            simulate_case(case, np.random.default_rng([seed, i])), label, label != NULL_INDEX, f"{name}-{i}", "wrist"
        )
        for i in range(sets)
    ]
    return build_windows(recordings)


def _opens(active_prob: np.ndarray) -> bool:
    active = active_prob >= 0.5
    return bool((active[1:] & active[:-1]).any())


def score_case(windows: WindowSet, logits: np.ndarray, active_prob: np.ndarray) -> dict[str, Any]:
    """`top1` ignores null, as the watch does once a set is open. `opened` is the share of sets with two active
    windows in a row, which is what makes the watch start one. For holds that is the false alarm rate."""
    result: dict[str, Any] = {
        "windows": len(windows),
        "active_prob_mean": float(active_prob.mean()),
        "active_prob_median": float(np.median(active_prob)),
        "called_active": float((active_prob >= 0.5).mean()),
        "opened": float(np.mean([_opens(active_prob[windows.set_id == s]) for s in np.unique(windows.set_id)])),
    }
    label = int(windows.y[0])
    if label == NULL_INDEX:
        return result
    probability = softmax(logits)
    probability[:, NULL_INDEX] = 0
    sets, member = np.unique(windows.set_id, return_inverse=True)
    pooled = np.zeros((len(sets), probability.shape[1]))
    np.add.at(pooled, member, probability)
    result["window_top1"] = float((probability.argmax(axis=1) == label).mean())
    result["set_top1"] = float((pooled.argmax(axis=1) == label).mean())
    return result


def run(model: ExerciseEncoder, sets: int = 40) -> dict[str, dict[str, Any]]:
    results = {}
    for name in CASES:
        windows = case_windows(name, sets)
        predictions = predict(model, windows)
        results[name] = score_case(windows, predictions.logits, predictions.active_prob)
    return results


def table(results: dict[str, dict[str, Any]]) -> str:
    header = ("", "active_prob, mean", "windows active", "sets opened", "right lift, window", "right lift, set")
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for name, r in results.items():
        cells = [r["active_prob_mean"], r["called_active"], r["opened"], r.get("window_top1"), r.get("set_top1")]
        lines.append(f"| {name} | " + " | ".join("-" if c is None else f"{c:.3f}" for c in cells) + " |")
    return "\n".join(lines)
