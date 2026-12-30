"""What the detector reported against what really happened, down to one number between 0 and 100."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

# MARK: Matching

# A set counts as found when one event covers this much of it.
LEAST_COVERAGE = 0.4


def overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def covered(span: tuple[float, float], others: list[tuple[float, float]]) -> float:
    """Seconds of `span` inside any of `others`."""
    total, edge = 0.0, span[0]
    for start, end in sorted(others):
        start = max(start, edge)
        if (stop := min(end, span[1])) > start:
            total += stop - start
            edge = stop
    return total


def match(events: list[dict], sets: list[dict]) -> dict[int, int]:
    """Set index to event index. Each event stands for one set at most, the one it overlaps longest."""
    pairs = sorted(
        (
            (overlap((e["start"], e["end"]), (s["start"], s["end"])), i, j)
            for i, s in enumerate(sets)
            for j, e in enumerate(events)
        ),
        key=lambda p: (-p[0], p[1], p[2]),
    )
    result: dict[int, int] = {}
    for seconds, i, j in pairs:
        long_enough = seconds > 0 and seconds >= LEAST_COVERAGE * (sets[i]["end"] - sets[i]["start"])
        if long_enough and i not in result and j not in result.values():
            result[i] = j
    return result


# MARK: One stream


def _rates(rows: list[dict]) -> dict[str, Any]:
    """Every rate is over all sets, so a set that was missed is also counted wrong and named wrong."""
    n = len(rows)
    counted = [r for r in rows if r["true_reps"] > 0]
    named = [r for r in rows if r["slug"]]
    found = [r for r in rows if r["found"]]
    errors = [abs(r["reps"] - r["true_reps"]) for r in counted if r["found"]]
    return {
        "sets": n,
        "set_recall": len(found) / n if n else None,
        "exact_reps": sum(e == 0 for e in errors) / len(counted) if counted else None,
        "within_1_rep": sum(e <= 1 for e in errors) / len(counted) if counted else None,
        "rep_mae": sum(errors) / len(errors) if errors else None,
        "set_top1": sum(r["top1"] for r in named) / len(named) if named else None,
        "set_top3": sum(r["top3"] for r in named) / len(named) if named else None,
        "top1_when_found": (
            sum(r["top1"] for r in named) / sum(r["found"] for r in named) if any(r["found"] for r in named) else None
        ),
    }


def score_stream(manifest: list[dict], reports: list[dict]) -> dict[str, Any]:
    """Scores what KinetixReplay wrote for one stream.

    An event is a false alarm when it stands for no set and less than half of it lies in sets or ignored time. One
    that lies mostly inside a set that already has an event is a fragment. Hours are those in which false alarms
    could happen.
    """
    by_name = {r["name"]: r for r in reports}
    if missing := [m["name"] for m in manifest if m["name"] not in by_name]:
        raise ValueError(f"{len(missing)} recordings were not replayed, such as {missing[0]}")

    rows, false, fragments, free_seconds = [], [], 0, 0.0
    opened = reported = hold_count = 0
    hold_kinds: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    activities: dict[str, dict] = {}
    for m in manifest:
        report = by_name[m["name"]]
        events, sets = report["events"], m["sets"]
        matches = match(events, sets)
        for i, s in enumerate(sets):
            e = events[matches[i]] if i in matches else None
            rows.append(
                {
                    "stream": m["name"],
                    "name": s["name"],
                    "slug": s["slug"],
                    "true_reps": s["reps"],
                    "found": e is not None,
                    "reps": e["reps"] if e else 0,
                    "guess": e["exerciseId"] if e else None,
                    "top1": bool(e and s["slug"] and e["exerciseId"] == s["slug"]),
                    "top3": bool(e and s["slug"] and s["slug"] in e["candidates"]),
                }
            )
        busy = [(s["start"], s["end"]) for s in sets] + [tuple(i) for i in m["ignore"]]
        free_seconds += report["seconds"] - covered((0.0, report["seconds"]), busy)
        for a in m["doing"]:
            span = (a["start"], a["end"])
            row = activities.setdefault(a["name"], {"hours": 0.0, "bouts": 0, "reported": 0, "in_rate": False})
            row["hours"] += (span[1] - span[0]) / 3600
            row["bouts"] += 1
            # An event belongs to the activity that takes up most of it.
            row["reported"] += any(overlap((e["start"], e["end"]), span) > 0.5 * (e["end"] - e["start"]) for e in events)
            row["in_rate"] |= covered(span, busy) < 0.5 * (span[1] - span[0])
        for j, e in enumerate(events):
            if j in matches.values():
                continue
            span = (e["start"], e["end"])
            if covered(span, busy) < 0.5 * max(span[1] - span[0], 1e-9):
                false.append(e["exerciseId"])
            else:
                fragments += 1
        for hold in m["holds"]:
            span = (hold["start"], hold["end"])
            shown = any(o["start"] <= span[1] and o["end"] >= span[0] for o in report["openings"])
            kept = any(overlap((e["start"], e["end"]), span) > 0 for e in events)
            hold_count += 1
            opened += shown
            reported += kept
            hold_kinds[hold["name"]][0] += 1
            hold_kinds[hold["name"]][1] += shown

    named = [r for r in rows if r["slug"]]
    per_exercise = {}
    for slug in sorted({r["slug"] for r in named}):
        mine = [r for r in named if r["slug"] == slug]
        wrong = Counter(r["guess"] for r in mine if r["found"] and not r["top1"])
        per_exercise[slug] = _rates(mine) | {"taken_for": wrong.most_common(1)[0][0] if wrong else None}
    unnamed = {}
    for name in sorted({r["name"] for r in rows if not r["slug"]}):
        unnamed[name] = _rates([r for r in rows if not r["slug"] and r["name"] == name])
    hours = free_seconds / 3600
    return {
        "recordings": len(manifest),
        "hours": sum(r["seconds"] for r in reports) / 3600,
        "free_hours": hours,
        # Sets of exercises the model has a class for. Everything the composite uses about sets comes from these.
        "named": _rates(named),
        "all": _rates(rows),
        "macro_set_top1": (
            sum(e["set_top1"] for e in per_exercise.values()) / len(per_exercise) if per_exercise else None
        ),
        "exercises": len(per_exercise),
        "per_exercise": per_exercise,
        "unnamed": unnamed,
        "false_alarms": len(false),
        "fragments": fragments,
        "false_per_hour": len(false) / hours if hours > 0 else None,
        "false_named": dict(Counter(false).most_common(8)),
        # Bouts of each activity, and those in which a set was reported. `in_rate` says whether they count above.
        "activities": dict(sorted(activities.items(), key=lambda a: (-a[1]["reported"], a[0]))),
        "holds": hold_count,
        "hold_false_open_rate": opened / hold_count if hold_count else None,
        "hold_false_set_rate": reported / hold_count if hold_count else None,
        "holds_opened": {k: f"{n} of {total}" for k, (total, n) in hold_kinds.items()},
    }


# MARK: Composite

# Section 5 of docs/CONTRACT_V4_HILLCLIMB.md. The parts of one component count alike.
WEIGHTS = {
    "mmfit_e2e": 0.30,
    "real_heldout": 0.20,
    "vgym_all31": 0.25,
    "fp_suppression": 0.15,
    "few_shot": 0.10,
}
PARTS = {
    "mmfit_e2e": ("mmfit_set_recall", "mmfit_within_1_rep", "mmfit_set_top1", "mmfit_pushup_top1"),
    "real_heldout": ("recofit_e2e", "strengthsense_e2e"),
    "vgym_all31": ("vgym_all31_set_top1", "strict_fixed_hand_recall", "strict_fixed_hand_within_1_rep"),
    "fp_suppression": ("fp_suppression",),
    "few_shot": ("mmfit_few_shot", "recofit_few_shot", "vgym_few_shot"),
}
FULL, VAL = "full", "val"
# Which stream stands for each role. A validation run never opens a test stream.
ROLES = {
    FULL: {
        "mmfit": "mmfit",
        "recofit": "recofit_test",
        "openreal": "openreal_test",
        "strengthsense": "strengthsense_test",
        "vgym": "vgym_test",
        "strict": "strict",
    },
    VAL: {
        "recofit": "recofit_val",
        "openreal": "openreal_val",
        "strengthsense": "strengthsense_val",
        "vgym": "vgym_val",
        "strict": "strict",
    },
}
# Few-shot accuracy counts only with this many sets behind it. RecoFit's held-out people repeated an exercise five
# times between them, and in the composite each of those sets would be worth a whole point.
LEAST_FEW_SHOT_SETS = 30

# Real recordings of people not exercising. The mean of their rates suppresses the score.
FALSE_ALARM_ROLES = ("mmfit", "recofit", "openreal", "strengthsense")


def _mean(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) / len(known) if known else None


def end_to_end(scores: dict[str, Any]) -> float | None:
    """Recall, reps within one, and the right name, all over the sets of known exercises."""
    named = scores["named"]
    return _mean([named["set_recall"], named["within_1_rep"], named["set_top1"]])


def collect_parts(
    streams: dict[str, dict], few_shot: dict[str, tuple[float | None, int]], mode: str
) -> dict[str, float | None]:
    """The leaves of the composite, 0 to 1 each. None where a stream did not run.

    Left out are parts that this kind of run cannot have: MM-Fit when validating, few-shot accuracy with hardly any
    sets behind it, and StrengthSense, whose terms rule it out (see kinetix_ml/real_datasets.py). Should permission
    arrive, adding its stream is enough to count it.

    Args:
        few_shot: Accuracy and the number of sets behind it for each stream.
    """
    at = {role: streams.get(name) for role, name in ROLES[mode].items()}
    mmfit, strict = at.get("mmfit"), at.get("strict")
    rates = [at[r]["false_per_hour"] for r in FALSE_ALARM_ROLES if at.get(r)]
    mean_rate = _mean(rates)
    hold = strict["hold_false_open_rate"] if strict else None
    named = mmfit["named"] if mmfit else {}
    parts: dict[str, float | None] = {}
    if "mmfit" in ROLES[mode]:
        parts |= {
            "mmfit_set_recall": named.get("set_recall"),
            "mmfit_within_1_rep": named.get("within_1_rep"),
            "mmfit_set_top1": named.get("set_top1"),
            "mmfit_pushup_top1": mmfit["per_exercise"].get("push-up", {}).get("set_top1") if mmfit else None,
        }
    if at["strengthsense"]:
        parts["strengthsense_e2e"] = end_to_end(at["strengthsense"])
    for role in ("mmfit", "recofit", "vgym"):
        name = ROLES[mode].get(role)
        accuracy, sets = few_shot.get(name, (None, 0))
        if name and (name not in few_shot or sets >= LEAST_FEW_SHOT_SETS):
            parts[f"{role}_few_shot"] = accuracy
    return parts | {
        "recofit_e2e": end_to_end(at["recofit"]) if at.get("recofit") else None,
        # Every exercise counts alike, however many sets of it there are.
        "vgym_all31_set_top1": at["vgym"]["macro_set_top1"] if at.get("vgym") else None,
        "strict_fixed_hand_recall": strict["named"]["set_recall"] if strict else None,
        "strict_fixed_hand_within_1_rep": strict["named"]["within_1_rep"] if strict else None,
        "fp_suppression": (
            math.exp(-0.5 * mean_rate) * (1 - hold) if mean_rate is not None and hold is not None else None
        ),
    }


def composite(parts: dict[str, float | None], only: set[str] | None = None) -> dict[str, Any]:
    """The score, with weights spread over what is there.

    A component is the mean of its available parts, and the total is the weighted mean of the available components.
    `coverage` says how much of what this kind of run can score has data behind it. `only` restricts it to some parts, to compare two
    runs on what both of them have.
    """
    components: dict[str, float | None] = {}
    coverage = possible = 0.0
    for name, leaves in PARTS.items():
        known = [parts[p] for p in leaves if parts.get(p) is not None and (only is None or p in only)]
        expected = [p for p in leaves if p in parts]
        components[name] = sum(known) / len(known) if known else None
        if expected:
            coverage += WEIGHTS[name] * len(known) / len(expected)
            possible += WEIGHTS[name]
    weight = sum(WEIGHTS[n] for n, v in components.items() if v is not None)
    total = sum(WEIGHTS[n] * v for n, v in components.items() if v is not None)
    return {
        "score": 100 * total / weight if weight else None,
        "components": components,
        "coverage": round(coverage / possible, 4) if possible else 0.0,
        "missing": [p for p, v in parts.items() if v is None],
    }


# MARK: Gates

MAX_PACKAGE_MB = 3.5
MAX_LATENCY_MS = 0.5
MAX_DIFFERENCE = 0.01


def check_gates(
    package_mb: float,
    latency_ms: float,
    difference: float,
    interface_ok: bool,
    clean_training: bool,
    swift_tests: bool | None,
    python_tests: bool | None,
) -> dict[str, bool | None]:
    """None means that a gate was not checked, which is not a pass."""
    return {
        "package_size": package_mb <= MAX_PACKAGE_MB,
        "latency": latency_ms <= MAX_LATENCY_MS,
        "pytorch_coreml_match": difference < MAX_DIFFERENCE,
        "watch_interface": interface_ok,
        "no_test_people_in_training": clean_training,
        "swift_tests": swift_tests,
        "python_tests": python_tests,
    }


def gates_passed(gates: dict[str, bool | None]) -> bool:
    return all(v is True for v in gates.values())


# MARK: Ranking


def may_win(run: dict) -> bool:
    """A full run needs every gate. A tuning run may skip the slow ones, as long as it fails none."""
    return run["gates_passed"] or (run["mode"] == VAL and not any(v is False for v in run["gates"].values()))


def rank(runs: list[dict], mode: str) -> list[dict]:
    """Best first. A run that covers more of the score comes before one that covers less, because leaving out a
    stream must never help. Runs that may not win come last."""
    mine = [r for r in runs if r["mode"] == mode and r["composite_score"] is not None]
    return sorted(mine, key=lambda r: (not may_win(r), -r["coverage"], -r["composite_score"], r["created_at"]))


def champion(runs: list[dict], mode: str) -> dict | None:
    best = next(iter(rank(runs, mode)), None)
    return best if best and may_win(best) else None


def compare(run: dict, other: dict) -> dict[str, Any]:
    """Both runs on the parts they share. Different recordings make that unfair, so they are named."""
    shared = {p for p, v in run["parts"].items() if v is not None and other["parts"].get(p) is not None}
    names = set(run["streams"]) & set(other["streams"])
    return {
        "score": composite(run["parts"], shared)["score"],
        "other_score": composite(other["parts"], shared)["score"],
        "parts": {p: (run["parts"][p], other["parts"][p]) for leaves in PARTS.values() for p in leaves if p in shared},
        "changed_streams": sorted(
            n for n in names if run["streams"][n]["fingerprint"] != other["streams"][n]["fingerprint"]
        ),
        "only_here": sorted(set(run["streams"]) - set(other["streams"])),
    }
