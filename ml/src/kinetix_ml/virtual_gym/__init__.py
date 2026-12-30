"""A MuJoCo gym where virtual lifters wear a virtual Apple Watch.

People move by position-controlled muscles in a physical world: bars give, weights have inertia, cables pull,
floors knock, and the watch rides on a springy strap. What comes out are 50 Hz recordings in the watch's canonical
frame, with every sample labelled. See docs/CONTRACT_V4_HILLCLIMB.md.

Movements were set from anatomy and checked against RecoFit. MM-Fit is the blind test, and nothing here reads it. Its
mean gravity per lift was compared with this gym's once, on 2026-12-24, to rule out a flipped axis. A change made to
the lateral raise after that comparison was taken back, so that no range here was chosen with MM-Fit in view.

    uv run python -m kinetix_ml.virtual_gym            # fills data/virtual_gym
"""

from .dataset import (
    export_virtual_gym_replay_streams,
    generate_virtual_gym_dataset,
    load_virtual_gym_recordings,
)

__all__ = ["export_virtual_gym_replay_streams", "generate_virtual_gym_dataset", "load_virtual_gym_recordings"]
