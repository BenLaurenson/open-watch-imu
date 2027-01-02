"""The model's class list. Every slug is a canonical built-in exercise ID."""

from __future__ import annotations

import json
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ML_ROOT.parent
WATCH_RESOURCES = REPO_ROOT / "models"
CATALOG_PATH = WATCH_RESOURCES / "class_labels.json"

NULL_LABEL = "null"
NULL_INDEX = 0

# Lifting, but not one of our classes. The class loss skips these windows and the active head still learns
# from them. The value is PyTorch's default `ignore_index`.
UNKNOWN_EXERCISE = -100

# Order is the model's output order. Append new classes at the end, then retrain.
CLASS_LABELS: tuple[str, ...] = (
    NULL_LABEL,
    # Chest and triceps presses
    "barbell-bench-press",
    "barbell-incline-bench-press",
    "dumbbell-bench-press",
    "dumbbell-fly",
    "push-up",
    "tricep-dip",
    # Shoulders
    "barbell-overhead-press",
    "dumbbell-shoulder-press",
    "dumbbell-lateral-raise",
    "dumbbell-front-raise",
    "dumbbell-rear-delt-fly",
    # Back
    "pull-up",
    "lat-pulldown",
    "barbell-bent-over-row",
    "dumbbell-single-arm-row",
    "seated-cable-row",
    "cable-face-pull",
    "barbell-shrug",
    # Arms
    "barbell-bicep-curl",
    "dumbbell-bicep-curl",
    "dumbbell-hammer-curl",
    "cable-rope-tricep-pushdown",
    "dumbbell-overhead-tricep-extension",
    "ez-bar-skull-crusher",
    "dumbbell-tricep-kickback",
    # Legs and hips
    "barbell-back-squat",
    "dumbbell-goblet-squat",
    "barbell-deadlift",
    "barbell-romanian-deadlift",
    "dumbbell-lunge",
    "kettlebell-swing",
)

NUM_CLASSES = len(CLASS_LABELS)
_INDEX = {slug: i for i, slug in enumerate(CLASS_LABELS)}


def index_of(slug: str | None) -> int:
    """Blank and "null" are the null class. Exercises we have no class for are UNKNOWN_EXERCISE."""
    if not slug:
        return NULL_INDEX
    return _INDEX.get(slug, UNKNOWN_EXERCISE)


def auto_detected_ids(path: Path = CATALOG_PATH) -> set[str]:
    data = json.loads(path.read_text())
    if isinstance(data, list) and data and isinstance(data[0], str):
        return {slug for slug in data if slug != NULL_LABEL}
    return {e["id"] for e in data if e["isAutoDetected"]}


def write_labels(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(CLASS_LABELS, indent=2) + "\n")
