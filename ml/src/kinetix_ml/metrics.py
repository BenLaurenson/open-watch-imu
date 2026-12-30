"""Scores that match how the watch uses the model: per window, per set, and lifting against not lifting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from .datasets import WindowSet
from .labels import CLASS_LABELS, NULL_INDEX, UNKNOWN_EXERCISE
from .model import ExerciseEncoder


@dataclass
class Predictions:
    logits: np.ndarray  # [N, num_classes]
    embedding: np.ndarray  # [N, 64]
    active_prob: np.ndarray  # [N]


@torch.no_grad()
def predict(model: ExerciseEncoder, windows: WindowSet, batch: int = 2048) -> Predictions:
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    x = windows.model_input
    parts = [model(torch.from_numpy(x[i : i + batch].copy()).to(device)) for i in range(0, len(x), batch)]
    model.train(was_training)
    return Predictions(
        logits=torch.cat([p.class_logits for p in parts]).cpu().numpy(),
        embedding=torch.cat([p.embedding for p in parts]).cpu().numpy(),
        active_prob=torch.cat([p.active_prob for p in parts]).cpu().numpy()[:, 0],
    )


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _in_top(scores: np.ndarray, y: np.ndarray, k: int) -> float:
    return float((np.argsort(-scores, axis=1)[:, :k] == y[:, None]).any(axis=1).mean())


def score(predictions: Predictions, windows: WindowSet) -> dict[str, Any]:
    """Accuracy over windows and sets of one source.

    Set scores average the window probabilities and leave out null, since by then the set has been found.
    """
    y, known = windows.y, windows.y != UNKNOWN_EXERCISE
    result: dict[str, Any] = {"windows": len(y), "groups": len(np.unique(windows.group))}
    if known.any():
        guess = predictions.logits[known].argmax(axis=1)
        truth = y[known]
        result["window_accuracy"] = float((guess == truth).mean())
        result["macro_f1"] = float(f1_score(truth, guess, labels=np.unique(truth), average="macro", zero_division=0))
        if (truth == NULL_INDEX).any():
            result["null_recall"] = float((guess[truth == NULL_INDEX] == NULL_INDEX).mean())

    lifting = known & (y != NULL_INDEX)
    if lifting.any():
        result["lift_window_top1"] = _in_top(predictions.logits[lifting], y[lifting], 1)
        result["lift_window_top3"] = _in_top(predictions.logits[lifting], y[lifting], 3)
        probabilities = softmax(predictions.logits[lifting])
        probabilities[:, NULL_INDEX] = 0
        _, first, member = np.unique(windows.set_id[lifting], return_index=True, return_inverse=True)
        pooled = np.zeros((len(first), probabilities.shape[1]))
        np.add.at(pooled, member, probabilities)
        set_truth = y[lifting][first]
        result["sets"] = len(first)
        result["set_top1"] = _in_top(pooled, set_truth, 1)
        result["set_top3"] = _in_top(pooled, set_truth, 3)
        guesses = pooled.argmax(axis=1)
        result["per_exercise"] = {}
        for index in np.unique(set_truth):
            mine = guesses[set_truth == index]
            wrong, counts = np.unique(mine[mine != index], return_counts=True)
            result["per_exercise"][CLASS_LABELS[index]] = {
                "sets": len(mine),
                "set_top1": float((mine == index).mean()),
                "most_confused_with": CLASS_LABELS[wrong[counts.argmax()]] if len(wrong) else None,
            }

    if 0 < windows.active.mean() < 1:
        result["active_accuracy"] = float(((predictions.active_prob >= 0.5) == (windows.active >= 0.5)).mean())
        result["active_auroc"] = float(roc_auc_score(windows.active, predictions.active_prob))
    return result


def score_by_source(model: ExerciseEncoder, windows: WindowSet) -> dict[str, dict[str, Any]]:
    results = {}
    for source in np.unique(windows.source):
        part = windows.take(windows.source == source)
        results[str(source)] = score(predict(model, part), part)
    return results
