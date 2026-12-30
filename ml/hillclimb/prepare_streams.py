"""Builds the recordings that eval_e2e.py streams through the detector, once, into streams/.

    uv run python hillclimb/prepare_streams.py            # whatever is missing
    uv run python hillclimb/prepare_streams.py --force    # all of it again
    uv run python hillclimb/prepare_streams.py strict recofit_val

| Stream         | What                                                                  | Used by       |
|----------------|-----------------------------------------------------------------------|---------------|
| mmfit          | all 21 MM-Fit workouts on both wrists, rest included. The blind test. | full runs     |
| recofit_test   | whole workouts of train.py's held-out RecoFit people                  | full runs     |
| recofit_null   | the same people's stretches without exercise                          | full runs     |
| openreal_test  | WISDM and RealDISP people held out by `real_datasets.split_of`        | full runs     |
| recofit_val    | whole workouts of the RecoFit people who pick the checkpoint          | --val-only    |
| openreal_val   | WISDM and RealDISP people for tuning                                  | --val-only    |
| strict         | made-up strict sets, holds and everyday motion                        | both          |

The Virtual Gym writes its own streams to data/virtual_gym/episodes_{val,test}.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from corpus import RATE, Item, activity, exists, fingerprint, labelled, read_manifest, write_stream
from kinetix_ml import datasets as D
from kinetix_ml.labels import ML_ROOT, NULL_INDEX
from kinetix_ml.real_datasets import REALDISP_ACTIVITIES, REALDISP_WARM_UP, extra_real_sessions, split_of
from strict_suite import strict_items

STREAMS = Path(__file__).resolve().parent / "streams"
PUBLIC = ML_ROOT / "data/public"
SPLIT_SEED = 0  # DataConfig.seed. A model trained with another seed has seen some of the test people.
RECOFIT_FRACTIONS = (0.7, 0.15, 0.15)  # as in train.build_splits

# MARK: MM-Fit

# Curls are done in turn, left and right, and the labels count both arms. The recordings show it without any
# detector: the two forearms move against each other (median correlation -0.55), and one wrist curls 5 times in a set
# labelled 10. A watch can only count its own arm.
MMFIT_IN_TURN = {"bicep_curls"}


def mmfit_reps(name: str, labelled_reps: int) -> int:
    """Reps that one wrist does."""
    return round(labelled_reps / 2) if name in MMFIT_IN_TURN else labelled_reps


def mmfit_items(path: Path = PUBLIC / "mmfit") -> list[Item]:
    """Every workout from the first to the last sample, one recording for each wrist."""
    names, read = D._mmfit_reader(path)
    totals, gyros, items = [], [], []
    for labels_name in sorted(n for n in names if n.endswith("_labels.csv")):
        workout = Path(labels_name).name.removesuffix("_labels.csv")
        rows = [(int(a), int(b), int(r), n) for a, b, r, n in csv.reader(io.StringIO(read(labels_name).decode()))]
        for side in "lr":
            stem = labels_name.removesuffix("labels.csv") + f"sw_{side}_"
            if stem + "acc.npy" not in names or stem + "gyr.npy" not in names:
                continue
            # Columns are video frame, milliseconds, x, y, z. A few samples arrive out of order.
            acc, gyro = (np.load(io.BytesIO(read(stem + kind)), allow_pickle=False) for kind in ("acc.npy", "gyr.npy"))
            acc, gyro = (x[np.argsort(x[:, 1], kind="stable")] for x in (acc, gyro))
            mirror = np.array([1, 1, 1] if side == "l" else [-1, 1, 1])
            spin = np.array([1, 1, 1] if side == "l" else [1, -1, -1])
            start, end = max(acc[0, 1], gyro[0, 1]), min(acc[-1, 1], gyro[-1, 1])
            clock = np.arange(start, end, 1000 / RATE)
            a = np.stack([np.interp(clock, acc[:, 1], acc[:, c]) for c in (2, 3, 4)], axis=1)
            w = np.stack([np.interp(clock, gyro[:, 1], gyro[:, c]) for c in (2, 3, 4)], axis=1)

            sets = []
            for first, last, reps, name in rows:
                # Labels are in video frames, and so is the first column of the sensors.
                s, e = ((np.interp(f, acc[:, 0], acc[:, 1]) - start) / 1000 for f in (first, last))
                # The watch did not record the sets that lie wholly outside its own first and last frame.
                if e - s > 2:
                    sets.append(labelled(max(s, 0), e, mmfit_reps(name, reps), name, D.MMFIT_EXERCISES[name]))
            totals.append(-a / D.STANDARD_GRAVITY * mirror)
            gyros.append(w * spin)
            items.append(Item(f"{workout}-{side}", np.empty(0), sets, f"mmfit-{workout}"))
    return _fuse(items, totals, gyros)


def _fuse(items: list[Item], totals: list[np.ndarray], gyros: list[np.ndarray]) -> list[Item]:
    for item, channels in zip(items, D.split_gravity(totals, gyros), strict=True):
        item.channels = channels
    return items


# MARK: RecoFit


def split_people(people: list[str], fractions: tuple[float, float, float], seed: int = SPLIT_SEED) -> list[set[str]]:
    """Train, validation and test people, from the very function train.py uses."""
    one_each = D.WindowSet(
        x=np.zeros((len(people), 1, 1)),
        y=np.zeros(len(people)),
        active=np.zeros(len(people)),
        group=np.array(people),
        source=np.array(people),
        set_id=np.arange(len(people)),
    )
    return [set(part.group.tolist()) for part in D.split_by_group(one_each, fractions, seed)]


# Shorter ones may still be cut into the odd window, but nobody can lift anything in them.
SHORTEST_NULL = 10.0
_LEFT_ARM = re.compile(r"\(left arm\)|spans both arms")


def recofit_label(name: str) -> tuple[str, str | None]:
    """"set", "null" or "ignore", and the catalog id of a set that has one.

    The band sits on the right arm. Exercise that the left arm may be doing alone says nothing about the band.
    """
    if name in D.RECOFIT_EXERCISES:
        return "set", D.RECOFIT_EXERCISES[name]
    if name in D.RECOFIT_UNKNOWN:
        return "set", None
    return ("null", None) if name in D.RECOFIT_NULL else ("ignore", None)


def _recofit_files(path: Path) -> dict[int, list]:
    from scipy.io import loadmat

    files = defaultdict(list)
    table = loadmat(path / "exercise_data.50.0000_singleonly.mat", squeeze_me=True, struct_as_record=False)
    for cell in table["subject_data"].flat:
        for r in np.atleast_1d(cell):
            if getattr(r, "activityName", None) is not None and r.data.accelDataMatrix.ndim == 2:
                files[int(r.fileIndex)].append(r)
    return files


def recofit_people(files: dict[int, list]) -> list[str]:
    """The people load_recofit finds, because the split depends on who is in the list."""
    known = {*D.RECOFIT_EXERCISES, *D.RECOFIT_UNKNOWN, *D.RECOFIT_NULL}
    return sorted(
        {
            f"recofit-{int(r.subjectID)}"
            for segments in files.values()
            for r in segments
            if r.activityName in known and len(r.data.accelDataMatrix) >= D.WINDOW
        }
    )


def recofit_items(files: dict[int, list], people: set[str]) -> list[Item]:
    """Whole workouts. The dataset comes cut at every label, and the pieces join up without a gap."""
    totals, gyros, items = [], [], []
    for number, segments in sorted(files.items()):
        group = f"recofit-{int(segments[0].subjectID)}"
        if group not in people:
            continue
        segments.sort(key=lambda r: float(np.atleast_1d(r.boundingWindow)[0]))
        parts, sets, ignore, doing, count, previous = [], [], [], [], 0, None

        def close(part_number: int) -> None:
            if count >= 2 * D.WINDOW:
                table = np.concatenate(parts)
                gyro = np.deg2rad(table[:, 3:]) @ D.RECOFIT_TO_CANONICAL.T
                total = D.move_along_forearm(table[:, :3] @ D.RECOFIT_TO_CANONICAL.T, gyro, D.RECOFIT_BAND_TO_WATCH)
                totals.append(total)
                gyros.append(gyro)
                items.append(Item(f"{group} file {number}.{part_number}", np.empty(0), sets, group, ignore, doing=doing))

        cuts = 0
        for r in segments:
            table = np.concatenate([r.data.accelDataMatrix[:, 1:4], r.data.gyroDataMatrix[:, 1:4]], axis=1)
            begins = float(r.data.accelDataMatrix[0, 0])
            broken = previous is not None and abs(begins - previous) > 0.1
            if broken or not np.isfinite(table).all():
                close(cuts)
                parts, sets, ignore, doing, count, cuts = [], [], [], [], 0, cuts + 1
            previous = float(r.data.accelDataMatrix[-1, 0])
            if not np.isfinite(table).all():
                previous = None
                continue
            start, end = count / RATE, (count + len(table)) / RATE
            role, slug = recofit_label(r.activityName)
            if role == "set":
                reps = int(r.activityReps) if np.size(r.activityReps) == 1 else 0
                sets.append(labelled(start, end, max(reps, 0), r.activityName, slug))
            else:
                doing.append(activity(start, end, r.activityName))
                if role == "ignore":
                    ignore.append([start, end])
            parts.append(table)
            count += len(table)
        close(cuts)
    return _fuse(items, totals, gyros)


def null_stretches(items: list[Item], shortest: float = SHORTEST_NULL) -> list[Item]:
    """What lies between the sets and the ignored parts, as recordings of their own."""
    result = []
    for item in items:
        busy = sorted([(s["start"], s["end"]) for s in item.sets] + [tuple(i) for i in item.ignore])
        edge, length = 0.0, len(item.channels) / RATE
        for number, (start, end) in enumerate([*busy, (length, length)]):
            if start - edge >= shortest:
                x = item.channels[int(round(edge * RATE)) : int(round(start * RATE))]
                doing = [
                    activity(max(d["start"], edge) - edge, min(d["end"], start) - edge, d["name"])
                    for d in item.doing
                    if min(d["end"], start) > max(d["start"], edge)
                ]
                result.append(Item(f"{item.name} null {number}", x, [], item.group, doing=doing))
            edge = max(edge, end)
    return result


# MARK: Everyday life


WARM_UPS = {REALDISP_ACTIVITIES[k] for k in REALDISP_WARM_UP}


def openreal_items(public: Path, split: str) -> list[Item]:
    """Everyday life and cardio, to count false alarms. There is no weighted set in it.

    RealDISP is mostly drills of 20 repetitions back to back. A rate per hour of nothing but drills would describe no
    hour of anybody's life and drown out the rest, so drills are left out of the rate. How many of them the detector
    takes for a set is listed under "activities".
    """
    items = []
    for s in extra_real_sessions(public):
        if split_of(s.group) != split:
            continue
        ignore = [[a / RATE, b / RATE] for a, b, name, label in s.spans if label != NULL_INDEX or name in WARM_UPS]
        doing = [activity(a / RATE, b / RATE, name) for a, b, name, _ in s.spans]
        items.append(Item(s.name, s.channels, [], s.group, ignore, doing=doing))
    return items


# MARK: Building


def builders(public: Path = PUBLIC) -> dict[str, Callable[[], list[Item]]]:
    cache: dict[str, object] = {}

    def recofit(split: int) -> list[Item]:
        if "files" not in cache:
            cache["files"] = _recofit_files(public / "recofit")
        files = cache["files"]
        return recofit_items(files, split_people(recofit_people(files), RECOFIT_FRACTIONS)[split])

    return {
        "strict": strict_items,
        "recofit_val": lambda: recofit(1),
        "recofit_test": lambda: recofit(2),
        "recofit_null": lambda: null_stretches(recofit(2)),
        "openreal_val": lambda: openreal_items(public, "val"),
        "openreal_test": lambda: openreal_items(public, "test"),
        "mmfit": lambda: mmfit_items(public / "mmfit"),
    }


NEEDS = {
    "recofit": "recofit/exercise_data.50.0000_singleonly.mat",
    "mmfit": "mmfit/mm-fit.zip",
    "openreal": "wisdm/wisdm.zip",
}


def build(name: str, build_items: Callable[[], list[Item]], force: bool = False) -> None:
    prefix = STREAMS / name
    if exists(prefix) and not force:
        return
    needs = NEEDS.get(name.split("_")[0])
    if needs and not (PUBLIC / needs).exists():
        print(f"{name}: skipped, {PUBLIC / needs} is not there", file=sys.stderr)
        return
    started = time.monotonic()
    summary = write_stream(prefix, build_items())
    print(f"{name}: {summary}, {time.monotonic() - started:.0f} s, {fingerprint(prefix)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("streams", nargs="*", help="default: all")
    parser.add_argument("--force", action="store_true", help="build again even if the stream exists")
    args = parser.parse_args()
    available = builders()
    if unknown := set(args.streams) - set(available):
        parser.error(f"unknown streams {sorted(unknown)}. Choose from {list(available)}")
    for name in args.streams or available:
        build(name, available[name], args.force)
    for name in args.streams or available:
        if exists(STREAMS / name):
            people = {m["group"] for m in read_manifest(STREAMS / name)}
            print(f"  {name:14s} {fingerprint(STREAMS / name)}  {len(people)} people")


if __name__ == "__main__":
    main()
