"""Runs candidates through the live detector on BigThree100's validation people. Private use only.

    uv run python hillclimb/phaseg_dev.py checkpoints/encoder.pt A.pt
    uv run python hillclimb/phaseg_dev.py A.pt --all              # and the repeated validation streams of `phased_dev.py`
    uv run python hillclimb/phaseg_dev.py A.pt --confusion        # what each lift is taken for

Never opens a test stream.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import eval_e2e
import phased_dev
import phaseg_streams
import scoring
from corpus import read_manifest

from kinetix_ml.train import load_checkpoint

KINDS = {"BP": "barbell-bench-press", "SQ": "barbell-back-squat", "DL": "barbell-deadlift", "RDL": "barbell-romanian-deadlift", "mixed": None}
KEYS = (("recall", "set_recall"), ("top1", "set_top1"), ("±1", "within_1_rep"), ("exact", "exact_reps"), ("MAE", "rep_mae"))


def rows_of(manifest: list[dict], reports: list[dict]) -> dict[str, float]:
    """`BP recall` and so on for each lift and for all of them, in percent."""
    found = scoring.score_stream(manifest, reports)
    parts = {"all": found["all"]} | {k: found["per_exercise"].get(slug) if slug else next(iter(found["unnamed"].values()), None) for k, slug in KINDS.items()}
    return {
        f"{kind} {name}": v[key] * (1 if name == "MAE" else 100)
        for kind, v in parts.items() if v for name, key in KEYS if v[key] is not None
    } | {"fragments": found["fragments"], "false": found["false_alarms"]}  # fmt: skip


def confusion(manifest: list[dict], reports: list[dict]) -> str:
    by_name, table = {r["name"]: r for r in reports}, {}
    for m in manifest:
        events, matches = by_name[m["name"]]["events"], scoring.match(by_name[m["name"]]["events"], m["sets"])
        for i, s in enumerate(m["sets"]):
            guess = events[matches[i]]["exerciseId"] if i in matches else "(missed)"
            table.setdefault(s["slug"] or "mixed deadlift", Counter())[guess] += 1
    return "\n".join(f"  {k}: " + ", ".join(f"{g} {n}" for g, n in c.most_common()) for k, c in sorted(table.items()))


class Replayer:
    def __init__(self, shared_core: Path = eval_e2e.SHARED_CORE, jobs: int = 3) -> None:
        self.paths, self.jobs = phaseg_streams.build("val"), jobs
        self.replay = eval_e2e.build_replay(shared_core.resolve(), Path("/tmp/kinetix-phaseg/replay"))

    def judge(self, checkpoint: Path, keep: Path | None = None, talk: bool = False) -> dict[str, float]:
        model, data = load_checkpoint(checkpoint)
        with tempfile.TemporaryDirectory(prefix="kinetix-phaseg-") as folder:
            scratch, result = Path(folder), {}
            package, labels = eval_e2e.package_model("auto", model, data, scratch)
            base = [self.replay, "--model", eval_e2e.compile_model(package, scratch / "compiled"), "--labels", labels]
            out = keep or scratch
            out.mkdir(parents=True, exist_ok=True)
            for name, prefix in self.paths.items():
                log = out / f"{name}.jsonl"
                eval_e2e.run([*base, "--stream", prefix, "--out", log, "--jobs", str(self.jobs)], f"Replaying {name}")
                reports, manifest = [json.loads(line) for line in log.read_text().splitlines()], read_manifest(prefix)
                where = "gym" if name.endswith("_gym") else "bare"
                result |= {f"{where} {k}": v for k, v in rows_of(manifest, reports).items()}
                if talk:
                    print(f"{checkpoint.stem}, {name}\n{confusion(manifest, reports)}", flush=True)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--all", action="store_true", help="the repeated streams of `phased_dev.py` as well")
    parser.add_argument("--confusion", action="store_true")
    parser.add_argument("--keep", type=Path, help="folder for the detector's reports")
    parser.add_argument("--sharedcore", type=Path, default=eval_e2e.SHARED_CORE)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    replayer, rows = Replayer(args.sharedcore, args.jobs), {}
    bench = phased_dev.Bench(args.sharedcore.resolve(), args.jobs) if args.all else None
    for path in args.checkpoints:
        rows[path.stem] = replayer.judge(path, args.keep / path.stem if args.keep else None, args.confusion)
        if bench:
            rows[path.stem] |= bench.judge(*load_checkpoint(path))
    print(phased_dev.table(rows))


if __name__ == "__main__":
    main()
