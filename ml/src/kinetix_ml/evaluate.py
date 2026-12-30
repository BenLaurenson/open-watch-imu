"""Scores a checkpoint on people it never trained on.

uv run python -m kinetix_ml.evaluate --mmfit data/public/mmfit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import benchmark
from .datasets import WindowSet, build_windows, load_mmfit
from .labels import ML_ROOT, UNKNOWN_EXERCISE
from .metrics import predict, score_by_source
from .model import ExerciseEncoder
from .train import DEFAULT_CHECKPOINT, DataConfig, build_splits, default_device, load_checkpoint

SUMMARY = (
    ("groups", "people or sessions"),
    ("windows", "windows"),
    ("window_accuracy", "window accuracy"),
    ("macro_f1", "macro F1"),
    ("lift_window_top1", "lift windows, top 1"),
    ("lift_window_top3", "lift windows, top 3"),
    ("sets", "sets"),
    ("set_top1", "sets, top 1"),
    ("set_top3", "sets, top 3"),
    ("null_recall", "null recall"),
    ("active_accuracy", "active accuracy"),
    ("active_auroc", "active AUROC"),
)


def few_shot(model: ExerciseEncoder, windows: WindowSet) -> float | None:
    """How well the embedding supports the watch's personal cache.

    One set per person and exercise becomes a prototype. Every other set of that person must then be closest
    to the right one. Uses labelled exercises only, for people with at least two of them.
    """
    windows = windows.take((windows.active == 1) & (windows.y != UNKNOWN_EXERCISE))
    if not len(windows):
        return None
    embedding = predict(model, windows).embedding
    _, first, member = np.unique(windows.set_id, return_index=True, return_inverse=True)
    sets = np.zeros((len(first), embedding.shape[1]))
    np.add.at(sets, member, embedding)
    sets /= np.linalg.norm(sets, axis=1, keepdims=True)
    y, group = windows.y[first], windows.group[first]
    hits = []
    for person in np.unique(group):
        mine = np.flatnonzero(group == person)
        labels, prototypes = np.unique(y[mine], return_index=True)
        rest = np.setdiff1d(np.arange(len(mine)), prototypes)
        if len(labels) < 2 or not len(rest):
            continue
        similarity = sets[mine[rest]] @ sets[mine[prototypes]].T
        hits.extend(labels[similarity.argmax(axis=1)] == y[mine[rest]])
    return float(np.mean(hits)) if hits else None


def table(results: dict[str, dict]) -> str:
    lines = ["| |" + "|".join(f" {s} " for s in results) + "|", "|---|" + "---|" * len(results)]
    for key, title in SUMMARY:
        cells = [r.get(key) for r in results.values()]
        shown = ["-" if c is None else f"{c:.3f}" if isinstance(c, float) else f"{c:,}" for c in cells]
        lines.append(f"| {title} | " + " | ".join(shown) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--mmfit", type=Path, help="also score all of MM-Fit, for a model that never trained on it")
    parser.add_argument("--report", type=Path, default=ML_ROOT / "reports/evaluation.json")
    args = parser.parse_args()

    model, checkpoint = load_checkpoint(args.checkpoint)
    data = DataConfig(**checkpoint["data"])
    if args.mmfit and data.mmfit:
        parser.error("this checkpoint trained on MM-Fit, so its held-out part is already in the report")
    model.to(default_device())

    test = build_splits(data).test
    if args.mmfit:
        test = WindowSet.concat([test, build_windows(load_mmfit(args.mmfit))])
    results = score_by_source(model, test)
    for source, result in results.items():
        result["few_shot_set_accuracy"] = few_shot(model, test.take(test.source == source))

    print(table(results))
    for source, result in results.items():
        print(f"\n{source}: one-set-per-exercise prototype accuracy {result['few_shot_set_accuracy']}")
        for slug, row in result.get("per_exercise", {}).items():
            note = f"  most often taken for {row['most_confused_with']}" if row["most_confused_with"] else ""
            print(f"  {slug:36s} {row['set_top1']:.2f} of {row['sets']:4d} sets{note}")
    wrist = benchmark.run(model)
    print(f"\nHand on the floor or a bar, simulated apart from the training data:\n{benchmark.table(wrist)}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {"data": checkpoint["data"], "test": results, "wrist_benchmark": wrist}
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {args.report}")


if __name__ == "__main__":
    main()
