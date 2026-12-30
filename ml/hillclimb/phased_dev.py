"""Compares candidates on validation people in a way that one set more or less hardly moves.

    uv run python hillclimb/phased_dev.py champion.pt A.pt B.pt
    uv run python hillclimb/phased_dev.py A.pt --shift -0.3 0 0.3      # the same model, more and less eager

`eval_e2e.py --val-only` stays the judge. But it hears 14 people once, so a single false alarm is worth half a point and
near-identical models end up a point apart. Here the same validation workouts are streamed several times, each time
with the 0.5 s grid of the windows starting elsewhere and the watch turned a few degrees on the arm. All of that would be
just as true a recording of the same workout. Rates over all repeats are what a candidate is picked by.

Opens RecoFit's, WISDM's and RealDISP's validation people, the Apple Watch person, the made-up suites and nothing else. Never a test stream.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import eval_e2e
import numpy as np
import scoring
from corpus import RATE, Item, exists, read_items, read_manifest, write_stream
from prepare_streams import STREAMS

from kinetix_ml.train import load_checkpoint

WORK = Path("/tmp/kinetix-phased")
# Samples cut from the front, and degrees the watch is turned about the forearm and tipped up.
REPEATS = ((0, 0.0, 0.0), (6, 10.0, 0.0), (12, -10.0, 4.0), (18, 0.0, -5.0), (3, 18.0, 5.0), (15, -18.0, -5.0))
HEARD = {"recofit_val": 6, "openreal_val": 2}  # everyday life is long and has yet to raise an alarm
WATCH_REPEATS = 3  # of the one person with a real Apple Watch, where that recording is there


def turned(x: np.ndarray, roll: float, pitch: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    turn = Rotation.from_euler("xy", [roll, pitch], degrees=True).as_matrix()
    return (np.asarray(x, float).reshape(-1, 3, 3) @ turn.T).reshape(-1, 9).astype(np.float32)


def repeated(prefix: Path, times: int) -> list[Item]:
    items = []
    for number, (skip, roll, pitch) in enumerate(REPEATS[:times]):
        late = skip / RATE
        for m, x in read_items(prefix):
            def moved(spans: list[dict]) -> list[dict]:
                return [s | {"start": s["start"] - late, "end": s["end"] - late} for s in spans]

            items.append(
                Item(f"{number}: {m['name']}", turned(x[skip:], roll, pitch), moved(m["sets"]), m["group"],
                     [[a - late, b - late] for a, b in m["ignore"]], moved(m["holds"]), moved(m["doing"]))
            )  # fmt: skip
    return items


def streams() -> dict[str, Path]:
    """The repeated validation streams, built once, and the others as they are."""
    paths = {}
    for name, times in HEARD.items():
        paths[name] = WORK / "streams" / f"{name}_x{times}"
        if not exists(paths[name]):
            write_stream(paths[name], repeated(STREAMS / name, times))
    for name, prefix in eval_e2e.REAL_WATCH.items():
        if exists(prefix):
            paths[name] = WORK / "streams" / f"{name}_x{WATCH_REPEATS}"
            if not exists(paths[name]):
                write_stream(paths[name], repeated(prefix, WATCH_REPEATS))
    return paths | {n: STREAMS / n for n in ("strict", "short", "short_real")}


class Bench:
    """Runs models through one frozen copy of the Swift detector."""

    def __init__(self, shared_core: Path, jobs: int = 3) -> None:
        self.paths, self.jobs = streams(), jobs
        mark = hashlib.sha256(str(shared_core).encode()).hexdigest()[:8]
        self.replay = eval_e2e.build_replay(shared_core, WORK / f"replay-{mark}")
        self.manifests = {n: read_manifest(p) for n, p in self.paths.items()}

    def reports(self, base: list, name: str, doubt: float, out: Path) -> list[dict]:
        log = out / f"{name}-{doubt}.jsonl"
        eval_e2e.run([*base, "--stream", self.paths[name], "--out", log, "--doubt", str(doubt), "--jobs", str(self.jobs)], f"Replaying {name}")
        return [json.loads(line) for line in log.read_text().splitlines()]

    def judge(self, model, checkpoint: dict, keep: Path | None = None) -> dict[str, float]:
        with tempfile.TemporaryDirectory(prefix="kinetix-phased-") as folder:
            scratch = Path(folder)
            package, labels = eval_e2e.package_model("auto", model, checkpoint, scratch)
            compiled = eval_e2e.compile_model(package, scratch / "compiled")
            base, out = [self.replay, "--model", compiled, "--labels", labels], keep or scratch
            out.mkdir(parents=True, exist_ok=True)
            r: dict[str, float] = {}
            s = scoring.score_stream(self.manifests["recofit_val"], self.reports(base, "recofit_val", 0, out))
            r |= {"rf e2e": 100 * scoring.end_to_end(s), "rf exact": 100 * s["named"]["exact_reps"], "rf recall": 100 * s["named"]["set_recall"],
                  "rf top1": 100 * s["named"]["set_top1"], "rf ±1": 100 * s["named"]["within_1_rep"],
                  "rf all recall": 100 * s["all"]["set_recall"], "rf false/h": s["false_per_hour"]}  # fmt: skip
            o = scoring.score_stream(self.manifests["openreal_val"], self.reports(base, "openreal_val", 0, out))
            r["life false/h"] = o["false_per_hour"]
            t = scoring.score_stream(self.manifests["strict"], self.reports(base, "strict", 0, out))
            r |= {"strict": 100 * t["named"]["set_recall"], "strict ±1": 100 * t["named"]["within_1_rep"],
                  "holds": 100 * t["hold_false_open_rate"]}  # fmt: skip
            for kind, doubt in (("sure", 0.0), ("hes", eval_e2e.DOUBT)):
                real = eval_e2e.score_short(self.manifests["short_real"], self.reports(base, "short_real", doubt, out))
                made = eval_e2e.score_short(self.manifests["short"], self.reports(base, "short", doubt, out))
                r |= {f"real3 {kind}": 100 * real["sets"]["with 3 reps"]["set_recall"],
                      f"real3 ±1 {kind}": 100 * real["sets"]["with 3 reps"]["within_1_rep"],
                      f"real {kind}": 100 * real["sets"]["all"]["set_recall"],
                      f"made {kind}": 100 * made["sets"]["all"]["set_recall"],
                      f"bar {kind}": 100 * made["sets"]["barbell and others"]["set_recall"]}  # fmt: skip
                if kind == "sure":
                    r |= {"1-2 reps": made["one_or_two_reps_logged"], "swings": made["swings_shown"]}
            for name in eval_e2e.REAL_WATCH:
                if name in self.paths:
                    w = eval_e2e.score_real_watch(self.manifests[name], self.reports(base, name, 0, out))
                    r |= {"watch recall": 100 * w["all"]["set_recall"], "watch ±1": 100 * w["all"]["within_1_rep"],
                          "watch exact": 100 * w["all"]["exact_reps"], "watch top1": 100 * w["all"]["set_top1"]}  # fmt: skip
        return r


def table(rows: dict[str, dict[str, float]]) -> str:
    """One line per measure, one column per model, because there are more measures than models."""
    keys = list(next(iter(rows.values())))
    lines = [["", *rows], ["---"] * (len(rows) + 1)]
    lines += [[k, *(f"{r[k]:.2f}" for r in rows.values())] for k in keys]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--shift", type=float, nargs="*", default=[0.0], help="what to add to the activity logit")
    parser.add_argument("--sharedcore", type=Path, default=eval_e2e.SHARED_CORE)
    parser.add_argument("--keep", type=Path, help="folder for the detector's reports")
    parser.add_argument("--jobs", type=int, default=3, help="cores to use, so that the Mac stays usable")
    args = parser.parse_args()
    from distill_champion import shift_heads

    bench, rows = Bench(args.sharedcore.resolve(), args.jobs), {}
    for path in args.checkpoints:
        for shift in args.shift:
            model, checkpoint = load_checkpoint(path)
            shift_heads(model, shift, {})
            name = path.stem + (f" {shift:+.1f}" if len(args.shift) > 1 else "")
            rows[name] = bench.judge(model, checkpoint, args.keep / name.replace(" ", "") if args.keep else None)
    print(table(rows))


if __name__ == "__main__":
    main()
