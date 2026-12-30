"""Checks that every dataset is in the same wrist frame as a real watch, and writes axis_report.json.

    uv run python hillclimb/verify_axes.py
    uv run python hillclimb/verify_axes.py --phase-e            # lifting datasets, writes axis_report_phase_e.json
    uv run python hillclimb/verify_axes.py --phase-e --export   # and their validation stream, if they pass
    uv run python hillclimb/verify_axes.py --phase-g            # BigThree100 (private use only), axis_report_phase_g.json

`--phase-e` and `--phase-g` never open MM-Fit. Its rulers are RecoFit's validation people and the Virtual Gym. The rest of this text is
about the first command.

MM-Fit serves as the ruler here: two Wear OS watches whose frame the app's own tests pin down. Lining up axes with it
teaches the model nothing about its people or their lifts. Three checks:

1. **Rotation obeys physics.** While the wrist moves slowly, the accelerometer sees gravity turn at -w x g. The slope
   of one against the other is near 1 if the gyro is right, near -1 with a wrong sign and near 57 in degrees.
2. **Gravity points the same way** as on the watch in the same posture.
3. **No other mounting fits better.** Of the 24 ways to put a box on a wrist, the one in use must win.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from corpus import RATE, Item, activity, exists, labelled, read_items, write_stream
from kinetix_ml import bigthree100
from kinetix_ml.datasets import STANDARD_GRAVITY, split_gravity
from kinetix_ml.labels import CLASS_LABELS, ML_ROOT, UNKNOWN_EXERCISE, index_of
from kinetix_ml.real_datasets import (
    LIFTING_AUDIT,
    Session,
    alignment,
    applewatch_gym_sessions,
    applewatch_gym_table,
    realdisp_sessions,
    split_of,
    wisdm_sessions,
)
from prepare_streams import STREAMS

REPORT = Path(__file__).resolve().parent / "axis_report.json"
PHASE_E_REPORT = Path(__file__).resolve().parent / "axis_report_phase_e.json"
PHASE_G_REPORT = Path(__file__).resolve().parent / "axis_report_phase_g.json"

# An activity counts as slow when the hand accelerates by less than this share of how much gravity turns. What the
# accelerometer sees is then mostly gravity. Heaving on a rowing machine is not slow, holding a push-up steady is.
SLOW = 0.45


def physics(channels: np.ndarray) -> tuple[float, float]:
    """Correlation and slope between how the accelerometer sees gravity turn and what the gyro predicts."""
    total, gyro = channels[:, :3] + channels[:, 6:9], channels[:, 3:6]
    down = gaussian_filter1d(total.astype(float), 8, axis=0)
    seen = np.gradient(down, 1 / RATE, axis=0)
    predicted = -np.cross(gaussian_filter1d(gyro.astype(float), 8, axis=0), down)
    both = (seen * predicted).sum()
    return float(both / np.sqrt((seen**2).sum() * (predicted**2).sum())), float(both / (predicted**2).sum())


def mountings() -> list[np.ndarray]:
    """The 24 proper rotations that map axes onto axes."""
    result = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            m[range(3), order] = signs
            if np.linalg.det(m) > 0:
                result.append(m)
    return result


def describe(parts: list[np.ndarray]) -> dict[str, np.ndarray]:
    x = np.concatenate(parts)
    spin = np.concatenate([p[:, 3:6] - p[:, 3:6].mean(axis=0) for p in parts])
    return {"gravity": x[:, 6:9].mean(axis=0), "spin": np.cov(spin.T), "swing": np.cov(x[:, 6:9].T)}


def similarity(a: dict, b: dict, m: np.ndarray) -> float:
    """How alike two activities are once `a` is remounted: direction of gravity, and shape of the two movements."""
    alike = [alignment(m @ a["gravity"], b["gravity"])]
    alike += [alignment((m @ a[k] @ m.T).ravel(), b[k].ravel()) for k in ("spin", "swing")]
    return float(np.mean(alike))


def best_mounting(pairs: list[tuple[dict, dict]]) -> dict:
    scored = sorted(
        ((float(np.mean([similarity(a, b, m) for a, b in pairs])), m) for m in mountings()), key=lambda s: -s[0]
    )
    identity = next(s for s, m in scored if np.array_equal(m, np.eye(3)))
    runner_up = next(s for s, m in scored if not np.array_equal(m, np.eye(3)))
    return {"in_use": round(identity, 3), "best_other": round(runner_up, 3), "in_use_wins": identity > runner_up}


def by_activity(sessions: list[Session]) -> dict[str, list[np.ndarray]]:
    parts: dict[str, list[np.ndarray]] = {}
    for s in sessions:
        for start, end, name, _ in s.spans:
            if end - start >= 4 * RATE:
                parts.setdefault(name, []).append(s.channels[start:end])
    return parts


def mmfit_parts() -> dict[str, list[np.ndarray]]:
    """Every exercise by name, and "rest" for the time between sets."""
    parts: dict[str, list[np.ndarray]] = {"rest": []}
    for m, x in read_items(STREAMS / "mmfit"):
        previous = None
        for s in m["sets"]:
            parts.setdefault(s["name"], []).append(np.array(x[int(s["start"] * RATE) : int(s["end"] * RATE)]))
            if previous is not None and s["start"] - previous > 8:
                parts["rest"].append(np.array(x[int((previous + 2) * RATE) : int((s["start"] - 2) * RATE)]))
            previous = s["end"]
    return parts


def summarise_physics(parts: dict[str, list[np.ndarray]]) -> dict[str, dict[str, float]]:
    """The check for every slow activity in which the wrist turns at all."""
    result = {}
    for name, recordings in sorted(parts.items()):
        pushed = [np.linalg.norm(gaussian_filter1d(p[:, :3], 8, axis=0).std(axis=0)) for p in recordings]
        turned = [np.linalg.norm(p[:, 6:9].std(axis=0)) for p in recordings]
        if np.median(turned) > 0.1 and np.median(pushed) < SLOW * np.median(turned):
            r, slope = np.median([physics(p) for p in recordings], axis=0)
            result[name] = {"correlation": round(r, 3), "slope": round(slope, 3), "recordings": len(recordings)}
    return result


def directions(described: dict[str, dict], names: tuple[str, ...]) -> dict[str, list[float]]:
    return {k: [round(float(v), 3) for v in described[k]["gravity"]] for k in names}


def report() -> dict:
    public = ML_ROOT / "data/public"
    mmfit = mmfit_parts()
    wisdm = by_activity(wisdm_sessions(public / "wisdm"))
    sessions = realdisp_sessions(public / "realdisp")
    sides = {side: by_activity([s for s in sessions if f" {side} " in s.name]) for side in ("left", "right")}
    watch = {k: describe(v) for k, v in wisdm.items()}
    ruler = {k: describe(v) for k, v in mmfit.items()}

    result = {
        "physics": {
            "mmfit": summarise_physics(mmfit),
            "wisdm": summarise_physics(wisdm),
            **{f"realdisp {side}": summarise_physics(p) for side, p in sides.items()},
        },
        "gravity": {"mmfit": directions(ruler, tuple(ruler))},
        "cosine": {},
        "mounting": {},
    }

    # Between sets people stand with their arms down, which is what WISDM calls standing.
    standing = [("standing", "rest"), ("walking", "rest"), ("stairs", "rest")]
    result["cosine"]["wisdm on mmfit"] = {
        f"{a} / {b}": round(alignment(watch[a]["gravity"], ruler[b]["gravity"]), 3) for a, b in standing
    }
    result["mounting"]["wisdm on mmfit"] = best_mounting([(watch["standing"], ruler["rest"])])
    for side, parts in sides.items():
        mine = {k: describe(v) for k, v in parts.items()}
        shared = [("walking", "walking"), ("jogging", "jogging"), ("running", "jogging")]
        result["cosine"][f"realdisp {side} on wisdm"] = {
            f"{a} / {b}": round(alignment(mine[a]["gravity"], watch[b]["gravity"]), 3) for a, b in shared
        }
        direct = [("walking", "rest"), ("jumping jacks", "jumping_jacks")]
        result["cosine"][f"realdisp {side} on mmfit"] = {
            f"{a} / {b}": round(alignment(mine[a]["gravity"], ruler[b]["gravity"]), 3) for a, b in direct
        }
        result["mounting"][f"realdisp {side} on wisdm"] = best_mounting([(mine[a], watch[b]) for a, b in shared])
        result["gravity"][f"realdisp {side}"] = directions(mine, ("walking", "cycling", "rowing machine"))
    result["gravity"]["wisdm"] = directions(watch, ("walking", "standing", "typing", "writing"))
    return result


# MARK: Lifting datasets (Phase E)

# How a watch can sit on an arm: which wrist, and whether the crown faces the hand. Each matrix takes what a watch worn
# like that would report as if it sat on the left wrist, crown to the hand. Rotation rate turns with det(m) * m.
WEARINGS = {
    "left wrist, crown to the hand": np.diag([1.0, 1.0, 1.0]),
    "left wrist, crown to the elbow": np.diag([-1.0, -1.0, 1.0]),
    "right wrist, crown to the elbow": np.diag([-1.0, 1.0, 1.0]),
    "right wrist, crown to the hand": np.diag([1.0, -1.0, 1.0]),
}
RULERS = {"recofit people": STREAMS / "recofit_val", "virtual gym": ML_ROOT / "data/virtual_gym/episodes_val"}


def lifts(sessions: list[Session]) -> dict[str, list[np.ndarray]]:
    """The sets by class, and by the dataset's own name in brackets when there is no class."""
    parts = defaultdict(list)
    for s in sessions:
        for start, end, name, label in s.spans:
            if label is not None:
                parts[f"({name})" if label == UNKNOWN_EXERCISE else CLASS_LABELS[label]].append(s.channels[start:end])
    return dict(parts)


def ruler_parts(prefix: Path) -> dict[str, list[np.ndarray]]:
    parts = defaultdict(list)
    for m, x in read_items(prefix):
        for s in m["sets"]:
            if s["slug"] and s["end"] - s["start"] >= 4:
                parts[s["slug"]].append(np.array(x[int(s["start"] * RATE) : int(s["end"] * RATE)]))
    return dict(parts)


def gravity_share(accel: np.ndarray, gyro: np.ndarray, seconds: float = 2.0, rate: float = RATE) -> tuple[float, float]:
    """How much of the acceleration is one fixed direction that turns with the gyro, and how long that is.

    Gravity stays put while the watch turns. So over two seconds the gyro says how a fixed direction moves in the
    watch's axes, and the best such direction is fitted. With gravity in the signal it explains most of what changes
    and has the length of 1 g. Without gravity it explains nothing. Median over all stretches, 1 is everything.
    """
    n, explained, length = int(seconds * rate), [], []
    for s in range(0, len(accel) - n + 1, n):
        a, w = accel[s : s + n].astype(float), gyro[s : s + n].astype(float) / rate
        turns = np.empty((n, 3, 3))
        turn = np.eye(3)
        for k in range(n):
            turns[k] = turn
            angle = np.linalg.norm(w[k])
            x, y, z = w[k] / max(angle, 1e-12)
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            # The watch turns by w, so a fixed direction turns the other way in its axes.
            turn = (np.eye(3) - np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross) @ turn
        fixed = np.linalg.lstsq(turns.reshape(-1, 3), a.ravel(), rcond=None)[0]
        change = ((a - a.mean(axis=0)) ** 2).sum()
        explained.append(1 - ((a - turns @ fixed) ** 2).sum() / max(change, 1e-12))
        length.append(np.linalg.norm(fixed))
    return float(np.median(explained)), float(np.median(length))


def lever(channels: np.ndarray) -> float:
    """Metres from the joint the forearm turns about to the watch. Negative when acceleration has the wrong sign.

    A wrist on a circle accelerates towards the elbow, and Core Motion reports that negated, along +X.
    """
    smooth = gaussian_filter1d(channels[:, :6].astype(float), 2.5, axis=0)
    swing = smooth[:, 4] ** 2 + smooth[:, 5] ** 2
    return float(np.polyfit(swing, smooth[:, 0], 1)[0] * STANDARD_GRAVITY)


def fusion_error(parts: list[np.ndarray]) -> np.ndarray:
    """Degrees between the watch's own gravity and what `split_gravity` rebuilds from total acceleration and gyro.

    RecoFit, WISDM and RealDISP rely on that function, and here is a watch that knows the answer.
    """
    rebuilt = split_gravity([p[:, :3] + p[:, 6:9] for p in parts], [p[:, 3:6] for p in parts])
    settled = 2 * int(RATE)
    cosines = [(a[settled:, 6:9] * b[settled:, 6:9]).sum(axis=1) for a, b in zip(parts, rebuilt, strict=True)]
    return np.degrees(np.arccos(np.clip(np.concatenate(cosines), -1, 1)))


def gravity_left(channels: np.ndarray, seconds: float = 8.0) -> float:
    """How many g of gravity are left in user acceleration: the length of a fixed direction in it over several reps.

    Comparing the two channels directly would accuse good data. A straight arm that swings like a pendulum speeds up in
    step with its angle, and so with gravity. In cable raises that alone gives -0.22 g for each g, and -0.24 is there.
    """
    return gravity_share(channels[:, :3], channels[:, 3:6], min(seconds, len(channels) / RATE))[1]


def gravity_turns(parts: dict[str, list[np.ndarray]]) -> dict[str, dict[str, float]]:
    """`physics` with nothing but the watch's own gravity in the accelerometer, for every lift that turns the wrist."""
    result = {}
    for name, recordings in sorted(parts.items()):
        if np.median([np.linalg.norm(p[:, 6:9].std(axis=0)) for p in recordings]) > 0.1:
            still = [np.concatenate([np.zeros_like(p[:, :3]), p[:, 3:9]], axis=1) for p in recordings]
            r, slope = np.median([physics(p) for p in still], axis=0)
            result[name] = {"correlation": round(r, 3), "slope": round(slope, 3), "recordings": len(recordings)}
    return result


def summarise_lifts(parts: dict[str, list[np.ndarray]]) -> dict[str, dict]:
    result = {}
    for name, recordings in sorted(parts.items()):
        x = np.concatenate(recordings).astype(float)
        length = np.linalg.norm(x[:, 6:9], axis=1)
        result[name] = {
            "sets": len(recordings),
            "minutes": round(len(x) / RATE / 60, 1),
            "gravity": [round(v, 3) for v in x[:, 6:9].mean(axis=0).tolist()],
            "gravity_length": round(float(length.mean()), 4),
            "gravity_length_worst": round(float(np.abs(length - 1).max()), 5),
            "accel_rms_g": round(float(np.sqrt((x[:, :3] ** 2).sum(axis=1).mean())), 3),
            "gyro_rms_rad_s": round(float(np.sqrt((x[:, 3:6] ** 2).sum(axis=1).mean())), 3),
            "gravity_left_g": round(max(gravity_left(p) for p in recordings), 3),
        }
    return result


def compare_with(ruler: dict[str, list[np.ndarray]], parts: dict[str, list[np.ndarray]]) -> dict:
    """Direction of gravity for every shared exercise, and how it would look had the watch been worn otherwise.

    `spread` is how far apart the ruler's own people are: the cosine that 95% of their sets reach with their mean.
    """
    shared = sorted(set(ruler) & set(parts))
    mean = {k: np.concatenate(parts[k])[:, 6:9].mean(axis=0) for k in shared}
    truth = {k: np.concatenate(ruler[k])[:, 6:9].mean(axis=0) for k in shared}
    exercises = {}
    for k in shared:
        own = [alignment(p[:, 6:9].mean(axis=0), truth[k]) for p in ruler[k]]
        exercises[k] = {
            "cosine": round(alignment(mean[k], truth[k]), 3),
            "spread": round(float(np.percentile(own, 5)), 3),
            "ruler": [round(float(v), 3) for v in truth[k]],
        }
    worn = {
        name: round(float(np.mean([alignment(m @ mean[k], truth[k]) for k in shared])), 3)
        for name, m in WEARINGS.items()
    }
    described = [(describe(parts[k]), describe(ruler[k])) for k in shared]
    return {"exercises": exercises, "mean_cosine_if_worn": worn, "mounting": best_mounting(described)}


def verdict(result: dict) -> dict[str, bool]:
    lifts_, physics_ = result["lifts"].values(), result["physics"].values()
    first = next(iter(WEARINGS))
    return {
        "gravity is 1 g long": all(v["gravity_length_worst"] < 1e-3 for v in lifts_),
        "gyro turns gravity the right way, in rad/s": all(0.9 < v["slope"] < 1.1 for v in physics_),
        "acceleration has Core Motion's sign": result["lever_m"]["share_positive"] > 0.9,
        "hardly any gravity in user acceleration": all(v["gravity_left_g"] < 0.05 for v in lifts_),
        "worn as we think": all(
            max(r["mean_cosine_if_worn"], key=r["mean_cosine_if_worn"].get) == first for r in result["rulers"].values()
        ),
        "no other mounting fits better": all(r["mounting"]["in_use_wins"] for r in result["rulers"].values()),
    }


def check_lifting(sessions: list[Session], rulers: dict[str, dict[str, list[np.ndarray]]]) -> dict:
    """Everything `verdict` looks at, for one dataset in the canonical frame."""
    parts = lifts(sessions)
    recordings = [p for v in parts.values() for p in v]
    # Presses hardly turn the forearm, so they say nothing about the circle it moves on.
    levers = np.array([lever(p) for p in recordings if np.sqrt((p[:, 4:6] ** 2).sum(axis=1).mean()) > 0.8])
    errors = fusion_error(recordings)
    total, user = (
        np.median([gravity_share(p[:, :3] + p[:, 6:9] * with_gravity, p[:, 3:6]) for p in recordings], axis=0)
        for with_gravity in (1, 0)
    )
    result = {
        "lifts": summarise_lifts(parts),
        "physics": gravity_turns(parts),
        "lever_m": {
            "median": round(float(np.median(levers)), 3),
            "share_positive": round(float((levers > 0).mean()), 3),
            "sets": len(levers),
        },
        "gravity_share": {
            "total acceleration": {"explained": round(total[0], 2), "length_g": round(total[1], 3)},
            "user acceleration": {"explained": round(user[0], 2), "length_g": round(user[1], 3)},
        },
        "split_gravity_error_deg": {
            "median": round(float(np.median(errors)), 2),
            "p95": round(float(np.percentile(errors, 95)), 2),
        },
        "rulers": {name: compare_with(ruler, parts) for name, ruler in rulers.items()},
    }
    return result | {"checks": verdict(result)}


def lifting_summary(sessions: list[Session]) -> dict:
    sets = [(s, a, b, label) for s in sessions for a, b, _, label in s.spans if label is not None]
    classes = defaultdict(int)
    for _, _, _, label in sets:
        classes["no class" if label == UNKNOWN_EXERCISE else CLASS_LABELS[label]] += 1
    groups = sorted({s.group for s in sessions})
    return {
        "people": len(groups),
        "split": {g: split_of(g) for g in groups},
        "files": len(sessions),
        "hours": round(sum(len(s.channels) for s in sessions) / RATE / 3600, 2),
        "sets": len(sets),
        "set_hours": round(sum(b - a for _, a, b, _ in sets) / RATE / 3600, 2),
        "sets_with_confirmed_reps": sum(s.reps > 0 for s, *_ in sets),
        "confirmed_reps": sum(s.reps for s, *_ in sets),
        "sets_by_class": dict(sorted(classes.items())),
    }


def phase_e_report(public: Path = ML_ROOT / "data/public") -> dict:
    rulers = {name: ruler_parts(prefix) for name, prefix in RULERS.items() if exists(prefix)}
    sessions = applewatch_gym_sessions(public / "applewatch_gym")
    cache = applewatch_gym_table(public / "applewatch_gym")
    unit, facing = cache["table"][:, 0], cache["table"][:, 1]
    android = facing > 0
    return {
        "mmfit": "not opened",
        "audit": LIFTING_AUDIT,
        "applewatch-gym": lifting_summary(sessions)
        | {
            "exports": {
                "core motion, g": int((~android).sum()),
                "android, m/s2 upwards, converted": cache["names"][android].tolist(),
                "gravity_length_before": [round(float(v), 4) for v in (unit[~android].mean(), unit[android].mean())],
            }
        }
        | check_lifting(sessions, rulers),
    }


# MARK: BigThree100 (Phase G, private use only)

# Where gravity points on a watch worn as `bigthree100.WORN` says, whoever wears it. A bar that hangs from straight arms
# pulls towards the hand, and a bench press holds it above the elbow.
CROWN = {"DL": 1, "BP": -1, "SQ": -1}


def crowns(sets: list[bigthree100.LiftedSet]) -> dict:
    """Whether every single person wore the watch the same way: gravity along X, by person and lift."""
    along = defaultdict(list)
    for s in sets:
        along[s.person, s.lift].append(float(s.channels[s.start : s.end, 6].mean()))
    mean = {k: float(np.mean(v)) for k, v in along.items()}
    return {
        "people": len({p for p, _ in mean}),
        "turned_around": sorted({p for (p, lift), v in mean.items() if v * CROWN[lift] < 0}),
        "gravity_x": {
            lift: {"least": round(min(v), 3), "median": round(float(np.median(v)), 3), "most": round(max(v), 3)}
            for lift in CROWN
            for v in [[m for (_, k), m in mean.items() if k == lift]]
        },
    }


def phase_g_report() -> dict:
    """The lifts are compared on training and validation people. Of the test people only the way they wear the watch is
    looked at, and nothing is chosen by it."""
    everybody = bigthree100.load_sets(None)
    mine = [s for s in everybody if s.split != "test"]
    sessions = [
        Session(s.name, s.group, bigthree100.SOURCE, s.channels[s.start : s.end],
                [(0, s.end - s.start, s.lift, index_of(s.slug) if s.slug else UNKNOWN_EXERCISE)], s.sure_reps)
        for s in mine
    ]  # fmt: skip
    rulers = {name: ruler_parts(prefix) for name, prefix in RULERS.items() if exists(prefix)}
    rates = np.array([s.rate for s in everybody])
    worn = crowns(everybody)
    result = {
        "mmfit": "not opened",
        "terms": "Private, non-commercial use only. See kinetix_ml/bigthree100.py.",
        "native_rate_hz": {"least": round(float(rates.min()), 2), "median": round(float(np.median(rates)), 2), "most": round(float(rates.max()), 2)},
        "summary": bigthree100.summary(everybody),
        "crown": worn,
    } | check_lifting(sessions, rulers)
    # Two checks of `verdict` do not fit a barbell. The forearm hardly turns about the elbow, so `lever` measures the bar's
    # path and not an arm. What gives the sign away is where people rest: standing up in a squat, and not at the bottom.
    # And the worst of 954 sets says more about one odd set than about the watch, so gravity is judged by 99% of them.
    result["squat_time_in_upper_half"] = {
        "median": round(float(np.median(above := [upper_half(s) for s in mine if s.lift == "SQ"])), 3),
        "share_of_sets_above_half": round(float(np.mean(np.array(above) > 0.5)), 3),
    }
    left = np.array([gravity_left(s.channels[s.start : s.end]) for s in mine])
    result["gravity_left_g"] = {"median": round(float(np.median(left)), 3), "p99": round(float(np.percentile(left, 99)), 3)}
    result["checks"] |= {
        "acceleration has Core Motion's sign": result["squat_time_in_upper_half"]["share_of_sets_above_half"] > 0.9,
        "hardly any gravity in user acceleration": bool(np.percentile(left, 99) < 0.05),
        "everybody wore it the same way": not worn["turned_around"],
        "100 Hz": bool(np.abs(rates - 100).max() < 1),
    }
    return result


def upper_half(s: bigthree100.LiftedSet) -> float:
    """Share of the set that the hand spends in the upper half of its way. With the sign of acceleration wrong it is upside down."""
    z = bigthree100.height(s.channels)[0][s.start : s.end]
    return float((z > (np.percentile(z, 5) + np.percentile(z, 95)) / 2).mean())


def validation_items(sessions: list[Session], split: str = "val") -> list[Item]:
    """Whole recordings of one split, each with its set. Nobody labelled the time around the set, so it is ignored."""
    items = []
    for s in sessions:
        if split_of(s.group) != split:
            continue
        sets, ignore, doing = [], [], []
        for a, b, name, label in s.spans:
            if label is None:
                ignore.append([a / RATE, b / RATE])
                doing.append(activity(a / RATE, b / RATE, name))
            else:
                slug = None if label == UNKNOWN_EXERCISE else CLASS_LABELS[label]
                sets.append(labelled(a / RATE, b / RATE, s.reps, name, slug))
        items.append(Item(s.name, s.channels, sets, s.group, ignore, doing=doing))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase-e", action="store_true", help="check the lifting datasets, without MM-Fit")
    parser.add_argument("--export", action="store_true", help="with --phase-e: write applewatch_gym_val as well")
    parser.add_argument("--phase-g", action="store_true", help="check BigThree100, which is for private use only")
    args = parser.parse_args()
    if args.phase_g:
        result = phase_g_report()
        PHASE_G_REPORT.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))
        return
    if args.export and not args.phase_e:
        parser.error("--export needs --phase-e")
    result = phase_e_report() if args.phase_e else report()
    (PHASE_E_REPORT if args.phase_e else REPORT).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "audit"}, indent=1))
    if args.phase_e and not all(result["applewatch-gym"]["checks"].values()):
        sys.exit("applewatch-gym failed a check, so no stream was written")
    if args.export:
        folder = ML_ROOT / "data/public/applewatch_gym"
        items = validation_items(applewatch_gym_sessions(folder))
        print("applewatch_gym_val", write_stream(folder / "applewatch_gym_val", items))


if __name__ == "__main__":
    main()
