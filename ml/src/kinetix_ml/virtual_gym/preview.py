"""Draws eight lifts next to what the watch recorded, so a person can judge whether they look real.

uv run python -m kinetix_ml.virtual_gym.preview     # writes reports/virtual_gym_preview.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ..datasets import SAMPLE_RATE
from ..labels import ML_ROOT
from .anthropometry import Lifter
from .episode import SETTLE, plan_lift
from .physics import PHYSICS_RATE, run
from .sensor import SensorErrors, core_motion

AXES = (("x, to the hand", "#257de0"), ("y, to the little finger", "#f47230"), ("z, out of the watch", "#00b894"))
INK, MUTED, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f3f3f3"


@dataclass(frozen=True)
class Shot:
    slug: str
    title: str
    variant: str
    look: tuple[float, float, float]
    distance: float
    azimuth: float = 218
    elevation: float = -10


SHOTS = (
    Shot("pull-up", "Pull-up", "overhand", (0.0, 0, 1.75), 3.3, 215, -4),
    Shot("push-up", "Push-up", "standard", (0.95, 0, 0.35), 2.7, 235, -14),
    Shot("tricep-dip", "Tricep dip", "chest-lean", (0.05, 0, 1.3), 3.2, 225, -8),
    Shot("barbell-bench-press", "Barbell bench press", "standard", (-0.1, 0, 0.75), 3.1, 222, -14),
    Shot("barbell-deadlift", "Barbell deadlift", "conventional", (0, 0, 0.8), 3.4, 222, -10),
    Shot("barbell-back-squat", "Barbell back squat", "high-bar", (0, 0, 0.95), 3.4, 222, -8),
    Shot("dumbbell-bicep-curl", "Dumbbell curl", "supinating", (0.05, 0, 1.1), 2.6, 228, -8),
    Shot("dumbbell-lateral-raise", "Lateral raise", "standard", (0, 0, 1.15), 2.9, 208, -8),
)


@dataclass
class Scene:
    shot: Shot
    images: list[np.ndarray]
    channels: np.ndarray
    start: float
    stop: float
    reps: int
    captured: tuple[float, float]


def _capture(shot: Shot, seed: int, size: int) -> Scene:
    for attempt in range(400):
        rng = np.random.default_rng([seed, attempt])
        lifter = Lifter.random(rng, wrist="left")
        if not (1.72 < lifter.body.height < 1.85 and 0.8 < lifter.pace < 1.2):
            continue
        fixed = shot.slug in ("pull-up", "push-up", "tricep-dip")
        episode = plan_lift(lifter, shot.slug, rng, shot.variant if fixed else None, reps=6)
        if episode.variant == shot.variant and 12 < episode.stop - episode.start < 22:
            break
    felt = run(episode.plan, lifter, rng, keep_states=True)
    channels = core_motion(felt.specific_force, felt.gyro, felt.attitude, "left", SensorErrors.random(rng), rng)
    channels = channels[int(SETTLE * SAMPLE_RATE) :]
    start, stop = episode.start - SETTLE, episode.stop - SETTLE

    # The two ends of the second rep: where gravity in the watch's frame is furthest from where it started.
    per_rep = (stop - start) / episode.reps
    first = start - 0.1
    inside = channels[int((start + per_rep) * SAMPLE_RATE) : int((start + 2 * per_rep) * SAMPLE_RATE), 6:]
    if shot.slug in ("barbell-deadlift", "barbell-back-squat"):  # the wrist hardly turns, so take the middle
        far = start + 1.5 * per_rep
    else:
        far = (
            start
            + per_rep
            + np.linalg.norm(inside - channels[int(first * SAMPLE_RATE), 6:], axis=1).argmax() / SAMPLE_RATE
        )

    model, data = felt.model, mujoco.MjData(felt.model)
    camera = mujoco.MjvCamera()
    camera.lookat[:], camera.distance = shot.look, shot.distance
    camera.azimuth, camera.elevation = shot.azimuth, shot.elevation
    images = []
    with mujoco.Renderer(model, size, size) as renderer:
        for at in (first, far):
            state = felt.states[int((at + SETTLE) * PHYSICS_RATE)]
            mujoco.mj_setState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera)
            images.append(renderer.render().copy())
    return Scene(shot, images, channels, start, stop, episode.reps, (first, far))


def draw(path: Path, seed: int = 11, size: int = 700) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK})
    scenes = [_capture(shot, seed, size) for shot in SHOTS]
    rows = (len(scenes) + 1) // 2
    figure = plt.figure(figsize=(24, 4.75 * rows + 1.5), dpi=150, facecolor="white")
    outer = figure.add_gridspec(
        rows, 2, left=0.018, right=0.988, top=1 - 1.55 / (4.75 * rows + 1.5), bottom=0.022, hspace=0.2, wspace=0.09
    )
    top = 1 - 0.38 / (4.75 * rows + 1.5)
    figure.text(
        0.018,
        top,
        "Virtual gym: eight simulated lifts and what the watch on the left wrist recorded",
        fontsize=22,
        weight="bold",
        va="center",
    )
    figure.text(
        0.018,
        top - 0.42 / (4.75 * rows + 1.5),
        "MuJoCo at 200 Hz, seen through a simulated Core Motion at 50 Hz in the canonical wrist frame. Shaded is the labelled set. Dots mark the two pictures.",
        fontsize=13,
        color=MUTED,
        va="center",
    )
    for k, (name, colour) in enumerate(AXES):
        x = 0.72 + 0.09 * k
        figure.add_artist(plt.Line2D([x, x + 0.012], [top] * 2, color=colour, lw=3, transform=figure.transFigure))
        figure.text(x + 0.015, top, name, fontsize=13, va="center")

    for number, scene in enumerate(scenes):
        cell = outer[number // 2, number % 2].subgridspec(1, 2, width_ratios=[1.62, 1], wspace=0.11)
        pictures = cell[0].subgridspec(1, 2, wspace=0.02)
        for k, image in enumerate(scene.images):
            axis = figure.add_subplot(pictures[k])
            axis.imshow(image)
            axis.axis("off")
            axis.text(
                0.03,
                0.03,
                ("Start", "Far end of the rep")[k],
                transform=axis.transAxes,
                fontsize=11,
                color="white",
                bbox={"facecolor": INK, "alpha": 0.6, "edgecolor": "none", "pad": 3},
            )
            if k == 0:
                axis.set_title(f"{scene.shot.title}  ", loc="left", fontsize=16, weight="bold", pad=8)
            else:
                axis.set_title(
                    f"{scene.shot.variant.replace('-', ' ')}, {scene.reps} reps",
                    loc="right",
                    fontsize=12,
                    color=MUTED,
                    pad=8,
                )
        strips = cell[1].subgridspec(3, 1, hspace=0.16)
        begin, end = max(scene.start - 3, 0), min(scene.stop + 3, len(scene.channels) / SAMPLE_RATE)
        t = np.arange(len(scene.channels)) / SAMPLE_RATE
        seen = (t >= begin) & (t <= end)
        in_set = (t >= scene.start) & (t <= scene.stop)
        for row, (name, unit) in enumerate((("User acceleration", "g"), ("Rotation rate", "rad/s"), ("Gravity", "g"))):
            axis = figure.add_subplot(strips[row])
            signal = scene.channels[:, 3 * row : 3 * row + 3]
            axis.axvspan(scene.start - begin, scene.stop - begin, color=SHADE, lw=0)
            axis.axhline(0, color=GRID, lw=1, zorder=1)
            for k, (_, colour) in enumerate(AXES):
                axis.plot(t[seen] - begin, signal[seen, k], color=colour, lw=1.5, zorder=3 - 0.1 * k)
            if row == 2:
                axis.set_ylim(-1.1, 1.1)
                axis.set_yticks([-1, 0, 1])
            else:  # set the scale by the set itself, so that a knock while racking does not flatten it
                limit = max(1.35 * np.percentile(np.abs(signal[in_set]), 99.7), (0.12, 0.5)[row])
                axis.set_ylim(-limit, limit)
                axis.locator_params(axis="y", nbins=4)
            low = axis.get_ylim()[0]
            axis.plot([c - begin for c in scene.captured], [low] * 2, "o", color=INK, ms=6, clip_on=False, zorder=5)
            axis.set_xlim(0, end - begin)
            axis.set_title(f"{name}, {unit}", loc="left", fontsize=10.5, color=MUTED, pad=3)
            axis.tick_params(length=0, labelsize=9.5, labelcolor=MUTED)
            for side in axis.spines.values():
                side.set_visible(False)
            if row < 2:
                axis.set_xticklabels([])
            else:
                axis.set_xlabel("seconds", fontsize=10, color=MUTED, labelpad=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white")
    plt.close(figure)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ML_ROOT / "reports/virtual_gym_preview.png")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    print(draw(args.out, args.seed))


if __name__ == "__main__":
    main()
