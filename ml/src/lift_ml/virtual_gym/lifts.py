"""The table of all 31 lifts."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..labels import CLASS_LABELS
from . import lifts_press as press
from . import lifts_pull as pull
from . import lifts_supported as supported
from .rig import Draw, Recipe
from .tempo import Reps

LIFTS: dict[str, Callable[..., Recipe]] = {
    "barbell-bench-press": press.barbell_press_lying,
    "barbell-incline-bench-press": press.barbell_press_lying,
    "dumbbell-bench-press": press.dumbbell_press_lying,
    "dumbbell-fly": press.dumbbell_fly,
    "push-up": supported.push_up,
    "tricep-dip": supported.tricep_dip,
    "barbell-overhead-press": press.barbell_overhead,
    "dumbbell-shoulder-press": press.dumbbell_shoulder_press,
    "dumbbell-lateral-raise": press.lateral_raise,
    "dumbbell-front-raise": press.front_raise,
    "dumbbell-rear-delt-fly": press.rear_delt_fly,
    "pull-up": supported.pull_up,
    "lat-pulldown": pull.lat_pulldown,
    "barbell-bent-over-row": pull.bent_over_row,
    "dumbbell-single-arm-row": pull.single_arm_row,
    "seated-cable-row": pull.seated_row,
    "cable-face-pull": pull.face_pull,
    "barbell-shrug": pull.shrug,
    "barbell-bicep-curl": press.barbell_curl,
    "dumbbell-bicep-curl": press.dumbbell_curl,
    "dumbbell-hammer-curl": press.dumbbell_curl,
    "cable-rope-tricep-pushdown": press.rope_pushdown,
    "dumbbell-overhead-tricep-extension": press.overhead_extension,
    "ez-bar-skull-crusher": press.skull_crusher,
    "dumbbell-tricep-kickback": press.tricep_kickback,
    "barbell-back-squat": pull.back_squat,
    "dumbbell-goblet-squat": pull.goblet_squat,
    "barbell-deadlift": pull.deadlift,
    "barbell-romanian-deadlift": pull.romanian_deadlift,
    "dumbbell-lunge": pull.lunge,
    "kettlebell-swing": pull.kettlebell_swing,
}
SUPPORTED = {
    "push-up": supported.PUSH_UPS,
    "pull-up": supported.PULL_UPS,
    "tricep-dip": supported.DIPS,
}

assert set(LIFTS) == set(CLASS_LABELS[1:]), "every class needs a lift"

# What a wrist and forearm can do, in degrees, with a little to spare for the shoulder's help.
ROLL_LIMITS, DEVIATION_LIMIT, EXTENSION_LIMITS = (-112, 112), 48, (-45, 97)


def is_possible(recipe: Recipe, hands: tuple[int, ...] = (0, 1)) -> bool:
    """Whether an arm can really get into every position of this recipe without the joints jumping."""
    n = 24
    s = np.linspace(0, 1, n)
    m = recipe.motion(Reps(np.stack([s, s], 1), np.zeros(n), np.ones(n), 1, 0, 1, []))
    for side in hands:
        roll, deviation, extension = (np.degrees(v[:, side]) for v in (m.roll, m.deviation, m.extension))
        fine = (
            ROLL_LIMITS[0] < roll.min()
            and roll.max() < ROLL_LIMITS[1]
            and np.abs(deviation).max() < DEVIATION_LIMIT
            and EXTENSION_LIMITS[0] < extension.min()
            and extension.max() < EXTENSION_LIMITS[1]
            and np.abs(np.diff(roll)).max() < 25
            and np.abs(np.diff(m.shoulder[:, side], axis=0)).max() < 0.35
        )
        if not fine:
            return False
    return True


def draw_recipe(slug: str, draw: Draw, variant: str | None = None, tries: int = 25) -> Recipe:
    """A lifter's way of doing `slug`, drawn again if their joints could not follow it."""
    build = LIFTS[slug]
    for _ in range(tries):
        recipe = build(draw, slug, variant) if slug in SUPPORTED else build(draw, slug)
        if is_possible(recipe):
            break
    return recipe
