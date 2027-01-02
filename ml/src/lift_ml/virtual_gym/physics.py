"""Runs one planned episode through MuJoCo and returns what the watch site felt."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
from mujoco import rollout
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from .anthropometry import Lifter
from .kinematics import REF_RATE, Motion, hand_pose, matrix_to_quat, shoulder_hinges, trunk
from .model import CLOSING, JOINTS, TIMESTEP, Grasp, Item, Scenery, build

PHYSICS_RATE = 1 / TIMESTEP
CONTROL = (
    mujoco.mjtState.mjSTATE_CTRL
    | mujoco.mjtState.mjSTATE_EQ_ACTIVE
    | mujoco.mjtState.mjSTATE_MOCAP_POS
    | mujoco.mjtState.mjSTATE_MOCAP_QUAT
)
TREMOR_BAND = butter(2, (4, 12), "bandpass", fs=REF_RATE, output="sos")

# How much each joint shakes and wanders, relative to the shoulder. The grip steadies the wrist.
SHAKE = {
    "spine": 0.25,
    "clavicle": 0.4,
    "shoulder": 1.0,
    "elbow": 1.0,
    "roll": 1.6,
    "wrist": 1.3,
    "hip": 0.2,
    "knee": 0.2,
    "ankle": 0.2,
}
WANDER = {
    "spine": 0.35,
    "clavicle": 0.5,
    "shoulder": 1.0,
    "elbow": 0.8,
    "roll": 1.5,
    "wrist": 1.0,
    "hip": 0.3,
    "knee": 0.3,
    "ankle": 0.3,
}


class Unstable(RuntimeError):
    """The simulation blew up. The caller draws another episode."""


@dataclass
class Plan:
    """Everything the physics needs for one episode."""

    motion: Motion
    items: list[Item] = field(default_factory=list)
    grasps: list[Grasp] = field(default_factory=list)
    scenery: Scenery = field(default_factory=Scenery)
    effort: float = 1.0  # multiplies the muscle gains
    work: np.ndarray | None = None  # [T] how hard the muscles work. Scales the tremor.
    wander: float = 1.0  # degrees of slow drift
    free: list[tuple[float, float]] = field(default_factory=list)  # seconds without any guide
    soft: list[tuple[float, float]] = field(default_factory=list)  # seconds with the weak guide
    parked: dict[str, list[tuple[float, float]]] = field(default_factory=dict)  # when each item stays put
    feet_touch: bool = False
    hands_touch: bool = False
    knees_touch: bool = False
    soft_give: float = 0.075  # time constant of the weak guide in seconds
    swing_damping: float = 0.0  # share of critical, how much a hanging lifter fights the swing
    pushes: np.ndarray | None = None  # [T, 3] metres added to the guide, for foot strikes and nudges


@dataclass
class Felt:
    """200 Hz readings at the watch, in the watch's own axes, before any sensor error."""

    specific_force: np.ndarray  # [N, 3] m/s2, +g upward at rest
    gyro: np.ndarray  # [N, 3] rad/s
    attitude: np.ndarray  # [N, 4] watch to world, w x y z
    grips: np.ndarray  # [N, 2, 3] metres
    states: np.ndarray | None
    model: mujoco.MjModel


def smooth_noise(rng: np.random.Generator, n: int, seconds: float, axes: int, rate: float = REF_RATE) -> np.ndarray:
    """`[n, axes]` random drift with unit standard deviation that changes over about `seconds`."""
    sigma = max(seconds * rate / 2, 1e-3)
    # Drawing it at a coarse rate keeps long, slow drifts cheap.
    step = max(int(sigma / 4), 1)
    coarse = n // step + 2
    s = sigma / step
    pad = int(4 * s) + 1
    noise = gaussian_filter1d(rng.normal(size=(coarse + 2 * pad, axes)), s, axis=0)[pad : pad + coarse]
    noise *= np.sqrt(2 * s * np.sqrt(np.pi))
    if step == 1:
        return noise[:n]
    at = np.arange(n) / step
    low = at.astype(int)
    f = (at - low)[:, None]
    return noise[low] * (1 - f) + noise[low + 1] * f


def tremor(rng: np.random.Generator, n: int, axes: int) -> np.ndarray:
    """`[n, axes]` shake of loaded muscle, 4 to 12 Hz, unit standard deviation."""
    noise = sosfiltfilt(TREMOR_BAND, rng.normal(size=(n + 200, axes)), axis=0)[100 : 100 + n]
    return noise / max(noise.std(), 1e-9)


def _targets(motion: Motion) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], float]:
    columns, zeros, margins = [motion.spine], [], []
    for side in range(2):
        zero, angles, margin = shoulder_hinges(motion.shoulder[:, side])
        zeros.append(zero)
        margins.append(margin)
        columns += [
            motion.clavicle[:, side],
            angles,
            motion.elbow[:, side, None],
            motion.roll[:, side, None],
            motion.deviation[:, side, None],
            motion.extension[:, side, None],
            motion.hip[:, side],
            motion.knee[:, side, None],
            motion.ankle[:, side, None],
        ]
    return np.concatenate(columns, axis=1), (zeros[0], zeros[1]), min(margins)


def _upsample(x: np.ndarray, n: int) -> np.ndarray:
    at = np.minimum(np.arange(n) * REF_RATE * TIMESTEP, len(x) - 1)
    low = np.minimum(at.astype(int), len(x) - 2)
    f = (at - low).reshape(-1, *[1] * (x.ndim - 1))
    return x[low] * (1 - f) + x[low + 1] * f


def run(plan: Plan, lifter: Lifter, rng: np.random.Generator, keep_states: bool = False) -> Felt:
    motion, n_ref = plan.motion, len(plan.motion)
    targets, zeros, _ = _targets(motion)
    model = build(
        lifter,
        zeros,
        plan.items,
        plan.grasps,
        plan.scenery,
        plan.effort,
        plan.feet_touch,
        plan.hands_touch,
        plan.knees_touch,
        plan.soft_give,
        plan.swing_damping,
    )
    data = mujoco.MjData(model)

    # Muscles never hold still: a slow wander, quick corrections, and a tremor that grows with effort.
    groups = [group for _, group in JOINTS]
    work = np.ones(n_ref) if plan.work is None else plan.work
    shake = np.array([SHAKE[g] for g in groups]) * lifter.tremor
    drift = np.array([WANDER[g] for g in groups]) * plan.wander * lifter.steadiness
    noise = tremor(rng, n_ref, len(groups)) * work[:, None] * shake
    noise += (
        0.8 * smooth_noise(rng, n_ref, 1.6, len(groups)) + 0.3 * smooth_noise(rng, n_ref, 0.35, len(groups))
    ) * drift
    targets_noisy = targets + np.deg2rad(noise)

    steps = int(n_ref * PHYSICS_RATE / REF_RATE)
    t = np.arange(steps) * TIMESTEP
    ctrl = _upsample(targets_noisy, steps)
    active = np.zeros((steps, model.neq))

    def switch(name: str, on: np.ndarray) -> None:
        active[:, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, name)] = on

    def during(spans: list[tuple[float, float]]) -> np.ndarray:
        return np.any([(t >= a) & (t < b) for a, b in spans], axis=0) if spans else np.zeros(steps, bool)

    free, soft = during(plan.free), during(plan.soft)
    switch("guide_firm", ~free & ~soft)
    switch("guide_soft", soft & ~free)
    for index, g in enumerate(plan.grasps):
        firm = g.start if g.side == 2 else g.start + 5 * CLOSING
        switch(f"grasp{index}", (t >= firm) & (t < g.stop))
        if g.side < 2:
            switch(f"close{index}", (t >= g.start) & (t < min(firm, g.stop)))
    for item in plan.items:
        if item.free:
            switch(f"{item.name}_parked", during(plan.parked.get(item.name, [(0.0, np.inf)])))

    pelvis = motion.root_pos if plan.pushes is None else motion.root_pos + plan.pushes
    guide_pos = _upsample(pelvis, steps)
    quat = matrix_to_quat(motion.root_rot)
    flips = np.cumprod(np.where((quat[1:] * quat[:-1]).sum(axis=1) < 0, -1, 1))
    quat[1:] *= flips[:, None]
    guide_quat = _upsample(quat, steps)
    guide_quat /= np.linalg.norm(guide_quat, axis=1, keepdims=True)
    control = np.concatenate([ctrl, active, guide_pos, guide_quat], axis=1)

    data.qpos[:3], data.qpos[3:7] = pelvis[0], quat[0]
    for column, (joint, _) in enumerate(JOINTS):
        data.qpos[model.joint(joint).qposadr[0]] = targets_noisy[0, column]
    size = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    start = np.empty(size)
    mujoco.mj_getState(model, data, start, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    states, sensors = rollout.rollout(model, data, start[None], control[None], control_spec=int(CONTROL), nstep=steps)
    states, sensors = states[0], sensors[0]
    if not np.isfinite(sensors).all() or abs(states[-1, 0] - steps * TIMESTEP) > 0.01:
        raise Unstable("the integrator gave up")
    return Felt(
        specific_force=sensors[:, 0:3],
        gyro=sensors[:, 3:6],
        attitude=sensors[:, 6:10],
        grips=sensors[:, 10:16].reshape(-1, 2, 3),
        states=states if keep_states else None,
        model=model,
    )


def tracking_error(plan: Plan, felt: Felt, lifter: Lifter) -> np.ndarray:
    """`[T, 2]` metres between where the hands were meant to be and where the physics put them."""
    m = plan.motion
    t = trunk(lifter.body, m.root_pos, m.root_rot, m.spine, m.clavicle)
    error = np.empty((len(m), 2))
    step = int(PHYSICS_RATE / REF_RATE)
    for side in range(2):
        arm = _arm_of(m, side)
        _, grip, _ = hand_pose(lifter.body, t, side, arm)
        error[:, side] = np.linalg.norm(felt.grips[::step, side][: len(m)] - grip, axis=1)
    return error


def _arm_of(m: Motion, side: int):
    from .kinematics import Arm

    return Arm(*(getattr(m, name)[:, side] for name in Arm.__dataclass_fields__))
