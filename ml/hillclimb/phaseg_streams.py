"""BigThree100 as replay streams for the detector. Private, non-commercial use only, see `kinetix_ml/bigthree100.py`.

    uv run python hillclimb/phaseg_streams.py              # validation people
    uv run python hillclimb/phaseg_streams.py --test       # the 18 blind people. Once, for a model that is locked

Two streams for each split, next to the dataset and not among the public ones:

- `bigthree100_<split>`: every recording as it was made, and nothing else. It starts 0.6 s before the first rep, so the detector
  wakes up in the middle of a set, which no watch in a gym ever does. Naming and recall are judged on this one.
- `bigthree100_<split>_gym`: the same sets with somebody walking up to the bar first. What is put in front and behind is real
  life of WISDM's validation people, then the arm goes to where the set begins and waits there. Reps are judged on this one,
  because the first of them is over before a detector that has just been switched on can hear it.

Each file holds one set and nobody labelled the time around it, so it is ignored and says nothing about false alarms.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from corpus import RATE, Item, activity, exists, labelled, read_items, write_stream
from phased_curriculum import reach
from phasee_curriculum import still

from kinetix_ml import bigthree100
from kinetix_ml.labels import ML_ROOT

STREAMS = ML_ROOT / "data/private_noncommercial/bigthree100_streams"
LIFE = Path(__file__).resolve().parent / "streams/openreal_val"
CALM = ("walking", "standing", "sitting", "drinking")


def prefix_of(split: str, gym: bool = False) -> Path:
    return STREAMS / f"bigthree100_{split}{'_gym' if gym else ''}"


def sets_with_labels(s: bigthree100.LiftedSet, late: int, count: int) -> tuple[list[dict], list[list[float]], list[dict]]:
    """The set, what is ignored, and what the lifter did meanwhile, when the recording starts `late` samples in."""
    start, end = (late + s.start) / RATE, (late + s.end) / RATE
    name = {"BP": "Bench press", "SQ": "Squat", "DL": f"Deadlift, {s.classification.lower()}"}[s.lift]
    around = [[0.0, start], [end, count / RATE]]
    return [labelled(start, end, s.sure_reps, name, s.slug)], around, [activity(a, b, f"around {name}") for a, b in around]


def bare(sets: list[bigthree100.LiftedSet]) -> list[Item]:
    items = []
    for s in sets:
        spans, ignore, doing = sets_with_labels(s, 0, len(s.channels))
        items.append(Item(s.name, s.channels, spans, s.group, ignore, doing=doing))
    return items


def calm_life() -> list[np.ndarray]:
    """Stretches in which WISDM's validation people walk, stand, sit and drink."""
    parts = []
    for m, x in read_items(LIFE):
        for d in m["doing"]:
            if d["name"] in CALM and "wisdm" in m["group"] and d["end"] - d["start"] > 30:
                parts.append(np.array(x[int(d["start"] * RATE) : int(d["end"] * RATE)]))
    return parts


def in_a_gym(sets: list[bigthree100.LiftedSet]) -> list[Item]:
    life, items = calm_life(), []
    for number, s in enumerate(sets):
        rng = np.random.default_rng([number, 2718])

        def some(seconds: float) -> np.ndarray:
            part = life[rng.integers(len(life))]
            at = int(rng.integers(0, len(part) - seconds * RATE))
            return part[at : at + int(seconds * RATE)]

        first, last = s.channels[0, 6:9].astype(float), s.channels[-1, 6:9].astype(float)
        before, after = some(rng.uniform(8, 14)), some(rng.uniform(10, 14))
        into = [before, reach(before[-1, 6:9], first, rng.uniform(1.0, 2.0), rng), still(first, rng.uniform(1.0, 3.0), rng)]
        out = [still(last, rng.uniform(0.3, 1.0), rng), reach(last, after[0, 6:9], rng.uniform(1.0, 2.0), rng), after]
        whole = np.concatenate([*into, s.channels, *out]).astype(np.float32)
        spans, ignore, doing = sets_with_labels(s, sum(map(len, into)), len(whole))
        items.append(Item(s.name, whole, spans, s.group, ignore, doing=doing))
    return items


def build(split: str, again: bool = False) -> dict[str, Path]:
    paths = {p.name: p for p in (prefix_of(split), prefix_of(split, gym=True))}
    for path, make in zip(paths.values(), (bare, in_a_gym), strict=True):
        if again or not exists(path):
            print(path.name, write_stream(path, make(bigthree100.load_sets(split))), flush=True)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true", help="the blind people, for the one final run")
    args = parser.parse_args()
    build("test" if args.test else "val", again=True)


if __name__ == "__main__":
    main()
