"""How well the watch guesses the reps left, against what three trainers saw. BigThree100, private use only.

    uv run python hillclimb/phaseg_effort.py checkpoints/encoder.pt                    # validation people
    uv run python hillclimb/phaseg_effort.py checkpoints/encoder.pt --split train      # to fit something on
    uv run python hillclimb/phaseg_effort.py checkpoints/encoder.pt --sharedcore /path/to/SharedCore

Streams the sets through the live detector, `SetEffortAnalyzer` and `RIREstimator` and compares with the trainers' `Intensity`,
which "mirrors RPE". Things to know before believing a number:

- **RIR is taken as 10 - Intensity**, which the codebook warns against. The trainers rated a video. Nobody asked the lifter,
  and nobody went on until the bar stopped.
- **Most of these sets were easy.** The median is 3 to 4 out of 10, and RPE says little that far from failure. `RIREstimator`
  never says more than 6, which stands for "6 or more", so the truth is cut off there as well (`capped`). `raw` is without that.
- **Saying the same for everybody does well** when most sets are alike. `constant` is the error of the best single number, and an
  estimate that is no better than that knows nothing.
- Four of the 216 validation sets were rated 9 or more. A recall over four sets is an anecdote.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import eval_e2e
import numpy as np
import phaseg_streams
import scoring
from corpus import exists, read_manifest, write_stream
from scipy.stats import pearsonr, spearmanr

from kinetix_ml import bigthree100
from kinetix_ml.train import load_checkpoint

MOST = 6.0
# Swift leaves out what it could not measure.
MAYBE = ("rir", "rirConfidence", "rirWithName", "rirWithNameConfidence", "suggestedRPE", "basis", "velocityLoss", "durationGrowth", "angularSpeedLoss",
         "pauseGrowth", "grinder", "sticking", "tremor", "gradual", "slowOnPurpose", "fixedHand")  # fmt: skip
USABLE = 0.4  # `SetSnapshot.usableRIRConfidence`
WORK = Path("/tmp/kinetix-phaseg")


def stream_of(split: str) -> Path:
    if split == "train":  # for fitting only, so it does not stay
        path = WORK / "streams/bigthree100_train_gym"
        if not exists(path):
            print(path.name, write_stream(path, phaseg_streams.in_a_gym(bigthree100.load_sets("train"))))
        return path
    return phaseg_streams.prefix_of(split, gym=True)


def measure(checkpoint: Path, split: str, shared_core: Path, jobs: int = 3) -> list[dict]:
    """One row for every set that was found: what the trainers said and what the watch would have said."""
    prefix, truth = stream_of(split), {s.name: s for s in bigthree100.load_sets(split)}
    model, data = load_checkpoint(checkpoint)
    with tempfile.TemporaryDirectory(prefix="kinetix-phaseg-") as folder:
        scratch = Path(folder)
        replay = eval_e2e.build_replay(shared_core.resolve(), scratch / "bin")
        package, labels = eval_e2e.package_model("auto", model, data, scratch)
        base = [replay, "--model", eval_e2e.compile_model(package, scratch / "compiled"), "--labels", labels]
        eval_e2e.run([*base, "--stream", prefix, "--out", scratch / "out.jsonl", "--jobs", str(jobs), "--effort", "yes"], "Replaying")
        reports = {r["name"]: r for r in map(json.loads, (scratch / "out.jsonl").read_text().splitlines())}
    rows = []
    for m in read_manifest(prefix):
        s, events = truth[m["name"]], reports[m["name"]]["events"]
        found = scoring.match(events, m["sets"])
        if 0 in found and np.isfinite(s.rpe):
            e = events[found[0]]
            rows.append({"name": s.name, "person": s.person, "lift": s.lift, "slug": s.slug, "reps": s.reps, "counted": e["reps"], "guess": e["exerciseId"],
                         "kg": s.total_kg, "rpe": s.rpe, **dict.fromkeys(MAYBE), **e["effort"]})  # fmt: skip
    return rows


def judge(rows: list[dict], key: str = "rir") -> dict[str, float]:
    known = [r for r in rows if r[key] is not None]
    said, meant = np.array([r[key] for r in known]), np.array([10 - r["rpe"] for r in known])
    capped = np.minimum(meant, MOST)
    failed = np.array([r["reachedFailure" if key == "rir" else "reachedFailureWithName"] for r in known])
    hard, easy = meant <= 1.0, meant >= 4.0
    varies = len(known) > 2 and np.ptp(said) > 0 and np.ptp(meant) > 0
    return {
        "sets": len(known),
        "MAE": float(np.abs(said - capped).mean()),
        "MAE raw": float(np.abs(said - meant).mean()),
        "constant": float(np.abs(capped - np.median(capped)).mean()),
        "bias": float((said - capped).mean()),
        "r": float(pearsonr(said, meant)[0]) if varies else float("nan"),
        "rho": float(spearmanr(said, meant)[0]) if varies else float("nan"),
        "RPE 9+": int(hard.sum()),
        "RPE 9+ found": int(((said <= 1.5) | failed)[hard].sum()),
        "RPE 6-": int(easy.sum()),
        "RPE 6- called failure": int(((said <= 1.5) | failed)[easy].sum()),
    }


def table(groups: dict[str, dict[str, float]]) -> str:
    keys = list(next(iter(groups.values())))
    lines = [["", *keys], ["---"] * (len(keys) + 1)]
    lines += [[name, *(f"{v[k]:.2f}" if isinstance(v[k], float) else str(v[k]) for k in keys)] for name, v in groups.items()]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def report(rows: list[dict]) -> dict[str, dict[str, float]]:
    groups = {}
    for key, how in (("rir", ""), ("rirWithName", ", exercise known")):
        groups[f"all{how}"] = judge(rows, key)
        groups |= {f"{lift}{how}": judge([r for r in rows if r["lift"] == lift], key) for lift in ("BP", "SQ", "DL")}
    trusted = [r for r in rows if (r["rirWithNameConfidence"] or 0) >= USABLE]
    if trusted:
        groups["confident ones, exercise known"] = judge(trusted, "rirWithName")
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val", help="test once, for what is locked")
    parser.add_argument("--sharedcore", type=Path, default=eval_e2e.SHARED_CORE)
    parser.add_argument("--out", type=Path, help="write the rows here")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.split == "test":
        phaseg_streams.build("test")
    rows = measure(args.checkpoint, args.split, args.sharedcore, args.jobs)
    if args.out:
        args.out.write_text(json.dumps(rows))
    print(table(report(rows)))


if __name__ == "__main__":
    main()
