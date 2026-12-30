"""Trains the encoder on simulated lifters plus whatever real data is passed in.

uv run python -m kinetix_ml.train --recofit data/public/recofit --watch data/watch
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .datasets import (
    RECOFIT_ROLL_DEG,
    AugmentConfig,
    Recording,
    WindowSet,
    augment,
    build_windows,
    load_mmfit,
    load_recofit,
    load_watch_directory,
    split_by_group,
    summarize,
)
from .labels import CLASS_LABELS, ML_ROOT, NULL_INDEX, UNKNOWN_EXERCISE, index_of
from .metrics import score_by_source
from .model import ExerciseEncoder, parameter_count
from .synthetic_bootstrap import simulate_recordings

DEFAULT_CHECKPOINT = ML_ROOT / "checkpoints/encoder.pt"

NULL_SHARE = 0.24  # of each batch
UNKNOWN_SHARE = 0.06
# Lifts done in several grips are several movements under one name, so they get a larger share. Some push-ups and
# dips look the same on the wrist. The larger share wins those, and people do far more push-ups.
CLASS_WEIGHT = {index_of("push-up"): 3.0, index_of("pull-up"): 2.0, index_of("tricep-dip"): 1.5}
# Within one class, how much each source counts when several have it. The user's own watch counts most.
SOURCE_WEIGHT = {
    "synthetic": 1.0,
    "vgym": 1.5,
    "recofit": 1.5,
    "wisdm": 1.2,
    "realdisp": 1.2,
    "mmfit": 1.0,
    "watch": 3.0,
}


@dataclass(frozen=True)
class DataConfig:
    lifters: int = 300
    seed: int = 0
    recofit: str | None = None
    mmfit: str | None = None
    watch: str | None = None
    vgym: str | None = None
    extra_real: str | None = None


@dataclass(frozen=True)
class Splits:
    train: WindowSet
    val: WindowSet  # picks the checkpoint
    test: WindowSet  # only ever reported


# MARK: Data


def build_splits(config: DataConfig) -> Splits:
    """Splits by person, so nobody is in two parts. The same config always gives the same split."""
    rng = np.random.default_rng(config.seed)
    parts: list[tuple[WindowSet, ...]] = []

    def add(recordings: list[Recording], fractions: tuple[float, float, float], lifting: int | None, null: int | None):
        # Long rests would otherwise swamp the sets.
        windows = WindowSet.concat(
            [
                build_windows([r for r in recordings if r.active.any()], max_per_recording=lifting, rng=rng),
                build_windows([r for r in recordings if not r.active.any()], max_per_recording=null, rng=rng),
            ]
        )
        parts.append(split_by_group(windows, fractions, config.seed))

    add(simulate_recordings(config.lifters, config.seed), (0.8, 0.1, 0.1), lifting=8, null=8)
    if config.recofit:
        add(load_recofit(Path(config.recofit)), (0.7, 0.15, 0.15), lifting=40, null=8)
    if config.mmfit:
        add(load_mmfit(Path(config.mmfit)), (0.7, 0.15, 0.15), lifting=None, null=8)
    if config.watch:
        recordings = load_watch_directory(Path(config.watch))
        if not recordings:
            raise SystemExit(f"No usable CSV recordings in {config.watch}")
        add(recordings, (0.7, 0.15, 0.15), lifting=None, null=60)
    if config.vgym:
        from .virtual_gym import load_virtual_gym_recordings

        vgym_dir = Path(config.vgym)
        vgym_parts = []
        for split_name in ("train", "val", "test"):
            recs = load_virtual_gym_recordings(vgym_dir, split=split_name)
            vgym_parts.append(
                WindowSet.concat(
                    [
                        build_windows([r for r in recs if r.active.any()], max_per_recording=6, rng=rng),
                        build_windows([r for r in recs if not r.active.any()], max_per_recording=6, rng=rng),
                    ]
                )
            )
        parts.append(tuple(vgym_parts))
    if config.extra_real:
        from .real_datasets import load_all_extra_real

        pub_dir = Path(config.extra_real)
        real_parts = []
        for split_name in ("train", "val", "test"):
            recs = load_all_extra_real(pub_dir, split=split_name)
            real_parts.append(
                WindowSet.concat(
                    [
                        build_windows([r for r in recs if r.active.any()], max_per_recording=12, rng=rng),
                        build_windows([r for r in recs if not r.active.any()], max_per_recording=6, rng=rng),
                    ]
                )
            )
        parts.append(tuple(real_parts))
    return Splits(*(WindowSet.concat(split) for split in zip(*parts, strict=True)))


def sampling_weights(windows: WindowSet) -> np.ndarray:
    """Gives every exercise its share of a batch, whichever sources it comes from. All are equal but CLASS_WEIGHT."""
    weights = np.zeros(len(windows))
    present = np.unique(windows.y)
    exercises = [c for c in present if c not in (NULL_INDEX, UNKNOWN_EXERCISE)]
    share = {NULL_INDEX: NULL_SHARE, UNKNOWN_EXERCISE: UNKNOWN_SHARE}
    parts = {c: CLASS_WEIGHT.get(int(c), 1.0) for c in exercises}
    share |= {c: (1 - NULL_SHARE - UNKNOWN_SHARE) * part / sum(parts.values()) for c, part in parts.items()}
    for label in present:
        mine = windows.y == label
        sources = np.unique(windows.source[mine])
        total = sum(SOURCE_WEIGHT[s] for s in sources)
        for source in sources:
            rows = mine & (windows.source == source)
            weights[rows] = share[label] * SOURCE_WEIGHT[source] / total / rows.sum()
    return weights / weights.sum()


# MARK: Loss


def supervised_contrastive_loss(embedding: Tensor, y: Tensor, temperature: float = 0.1) -> Tensor:
    """Pulls windows of the same exercise together and pushes everything else away (Khosla et al., 2020).

    Null windows only push, because "not lifting" is no single movement. Unknown exercises are left out.
    """
    keep = y != UNKNOWN_EXERCISE
    embedding, y = embedding[keep], y[keep]
    n = len(y)
    itself = torch.eye(n, dtype=torch.bool, device=y.device)
    similarity = (embedding @ embedding.T / temperature).masked_fill(itself, -1e9)
    log_probability = similarity - similarity.logsumexp(dim=1, keepdim=True)
    positive = (y[:, None] == y[None]) & ~itself & (y != NULL_INDEX)[:, None]
    count = positive.sum(dim=1)
    per_anchor = -(log_probability * positive).sum(dim=1) / count.clamp_min(1)
    return (per_anchor * (count > 0)).sum() / (count > 0).sum().clamp_min(1)


def multitask_loss(
    outputs: tuple[Tensor, Tensor, Tensor], y: Tensor, active: Tensor, contrastive: float = 0.3, activity: float = 1.0
) -> tuple[Tensor, dict[str, Tensor]]:
    """`outputs` comes from `ExerciseEncoder.logits`, so activity is still a logit here."""
    class_logits, embedding, activity_logit = outputs
    parts = {
        "class": F.cross_entropy(class_logits, y, ignore_index=UNKNOWN_EXERCISE, label_smoothing=0.05),
        "contrastive": supervised_contrastive_loss(embedding, y),
        "active": F.binary_cross_entropy_with_logits(activity_logit[:, 0], active),
    }
    return parts["class"] + contrastive * parts["contrastive"] + activity * parts["active"], parts


# MARK: Training


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def selection_score(results: dict[str, dict]) -> float:
    """Mean macro F1 over the validation sources, so simulated data cannot drown out real people."""
    return float(np.mean([r["macro_f1"] for r in results.values() if "macro_f1" in r]))


def train(
    splits: Splits,
    steps: int = 10_000,
    batch: int = 512,
    learning_rate: float = 3e-3,
    seed: int = 0,
    device: str | None = None,
    evaluations: int = 16,
    config: AugmentConfig = AugmentConfig(),
) -> tuple[ExerciseEncoder, dict]:
    """Returns the model from the best validation step, on the CPU, and that step's validation results."""
    device = device or default_device()
    torch.manual_seed(seed)
    data = splits.train
    x, y, active = (torch.from_numpy(a).to(device) for a in (data.x, data.y, data.active))
    roll = torch.from_numpy(np.where(data.source == "recofit", RECOFIT_ROLL_DEG, config.roll_deg)).float().to(device)
    weights = sampling_weights(data)
    rng = np.random.default_rng(seed)

    sample = data.model_input[np.sort(rng.choice(len(data), min(len(data), 20_000), p=weights))]
    model = ExerciseEncoder(mean=sample.mean(axis=(0, 2)).tolist(), std=sample.std(axis=(0, 2)).tolist()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, learning_rate, total_steps=steps, pct_start=0.15)
    print(f"{parameter_count(model):,} parameters on {device}. Training windows: {summarize(data)}")

    every = max(1, math.ceil(steps / evaluations))
    best, best_state, best_results, started = -1.0, None, {}, time.monotonic()
    for step in range(1, steps + 1):
        if step % 200 == 1:  # drawing with probabilities is slow, so draw in bulk
            draws = torch.from_numpy(rng.choice(len(data), (min(200, steps - step + 1), batch), p=weights)).to(device)
        rows = draws[(step - 1) % 200]
        outputs = model.logits(augment(x[rows], config, roll[rows]))
        loss, parts = multitask_loss(outputs, y[rows], active[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()

        if step % every == 0 or step == steps:
            results = score_by_source(model, splits.val)
            current = selection_score(results)
            losses = " ".join(f"{name} {value.item():.3f}" for name, value in parts.items())
            scores = " ".join(f"{s} F1 {r['macro_f1']:.3f}" for s, r in results.items() if "macro_f1" in r)
            print(f"step {step:5d}  {time.monotonic() - started:4.0f}s  {losses}  val: {scores}", flush=True)
            if current > best:
                best, best_results = current, results
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.cpu().load_state_dict(best_state)
    return model.eval(), best_results


# MARK: Checkpoints


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    data: DataConfig | dict,
    validation: dict,
    *,
    arch: str = "tcn_v1",
    arch_kwargs: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state": model.state_dict(),
        "labels": list(CLASS_LABELS),
        "data": asdict(data) if isinstance(data, DataConfig) else dict(data),
        "validation": validation,
        "arch": arch,
        "arch_kwargs": dict(arch_kwargs or {}),
    }
    torch.save(payload, path)


def load_checkpoint(path: Path) -> tuple[torch.nn.Module, dict]:
    from .architectures import build_architecture

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["labels"] != list(CLASS_LABELS):
        raise ValueError(f"{path} was trained on a different class list. Train again.")
    arch = checkpoint.get("arch", "tcn_v1")
    arch_kwargs = checkpoint.get("arch_kwargs", {})
    model = build_architecture(arch, **arch_kwargs)
    model.load_state_dict(checkpoint["state"])
    return model.eval(), checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recofit", help="exercise_data.50.0000_singleonly.mat, or its folder")
    parser.add_argument("--mmfit", help="mm-fit.zip, or its folder. Read the licence note in README.md first")
    parser.add_argument("--watch", help="folder of Kinetix Watch CSV exports")
    parser.add_argument("--lifters", type=int, default=DataConfig.lifters, help="simulated lifters")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--out", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    data = DataConfig(args.lifters, args.seed, args.recofit, args.mmfit, args.watch)
    model, validation = train(build_splits(data), args.steps, args.batch, seed=args.seed, device=args.device)
    save_checkpoint(args.out, model, data, validation)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
