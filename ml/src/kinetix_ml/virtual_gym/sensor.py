"""What `CMDeviceMotion` would have reported: sensor errors, attitude fusion, and 200 Hz down to 50 Hz.

MuJoCo's accelerometer reads specific force, +1 g upward at rest. Core Motion reports the negative of that, so a
watch lying face up reads `[0, 0, -1]` and one in free fall reads zero. Core Motion then splits the reading into
gravity, from its attitude estimate, and userAcceleration, which is everything else. The two always add up to
what the accelerometer read, so an attitude that is one degree off puts 0.017 g into userAcceleration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import firwin, oaconvolve

from ..datasets import SAMPLE_RATE, STANDARD_GRAVITY
from .kinematics import apply, quat_to_matrix, transpose

PHYSICS_RATE = 200.0
DECIMATE = int(PHYSICS_RATE / SAMPLE_RATE)
ANTI_ALIAS = firwin(33, 21.0, fs=PHYSICS_RATE)
DOWN = np.array([0.0, 0.0, -1.0])

# WristOrientationNormalizer in SharedCore, for a watch with its crown on the right.
VECTOR_SIGNS = {"left": np.array([1.0, 1.0, 1.0]), "right": np.array([-1.0, 1.0, 1.0])}
ROTATION_SIGNS = {"left": np.array([1.0, 1.0, 1.0]), "right": np.array([1.0, -1.0, -1.0])}


@dataclass(frozen=True)
class SensorErrors:
    accel_noise: float  # g per 200 Hz sample
    accel_bias: np.ndarray  # g
    gyro_noise: float  # rad/s per 200 Hz sample
    gyro_bias: np.ndarray  # rad/s left after Core Motion's own correction
    gyro_walk: float  # rad/s that the bias wanders over a minute
    scale: np.ndarray  # gyro scale error per axis
    time_constant: float  # seconds the fusion takes to believe the accelerometer
    initial_tilt: np.ndarray  # radians, attitude error when the recording starts

    @classmethod
    def random(cls, rng: np.random.Generator) -> SensorErrors:
        return cls(
            accel_noise=rng.uniform(0.002, 0.008),
            accel_bias=rng.normal(0, 0.004, 3),
            gyro_noise=rng.uniform(0.002, 0.010),
            gyro_bias=rng.normal(0, 0.004, 3),
            gyro_walk=rng.uniform(0, 0.004),
            scale=1 + rng.normal(0, 0.006, 3),
            time_constant=float(np.exp(rng.uniform(np.log(1.2), np.log(6)))),
            initial_tilt=np.deg2rad(rng.normal(0, 0.5, 3)),
        )

    @classmethod
    def none(cls) -> SensorErrors:
        zero = np.zeros(3)
        return cls(0, zero, 0, zero, 0, np.ones(3), 3.0, zero)


def core_motion(
    specific_force: np.ndarray,
    gyro: np.ndarray,
    attitude: np.ndarray,
    wrist: str,
    errors: SensorErrors,
    rng: np.random.Generator,
) -> np.ndarray:
    """`[T, 9]` canonical channels at 50 Hz from 200 Hz readings in the watch's own axes.

    Args:
        specific_force: `[N, 3]` m/s2 as MuJoCo's accelerometer reports it.
        gyro: `[N, 3]` rad/s.
        attitude: `[N, 4]` watch-to-world quaternions, w x y z.
    """
    n = len(gyro)
    to_world = quat_to_matrix(attitude)
    reading = -specific_force / STANDARD_GRAVITY
    reading = reading + errors.accel_bias + errors.accel_noise * rng.normal(size=(n, 3))
    drift = np.cumsum(rng.normal(size=(n, 3)), axis=0) * errors.gyro_walk / np.sqrt(60 * PHYSICS_RATE)
    rate = gyro * errors.scale + errors.gyro_bias + drift + errors.gyro_noise * rng.normal(size=(n, 3))

    gravity = apply(transpose(to_world), _fused_down(reading, rate - gyro, to_world, errors))
    channels = np.concatenate([reading - gravity, rate, gravity], axis=1)
    channels = _low_pass(channels)[::DECIMATE]
    channels[:, 6:] /= np.linalg.norm(channels[:, 6:], axis=1, keepdims=True)
    channels[:, 0:3] *= VECTOR_SIGNS[wrist]
    channels[:, 3:6] *= ROTATION_SIGNS[wrist]
    channels[:, 6:9] *= VECTOR_SIGNS[wrist]
    return channels.astype(np.float32)


def _fused_down(reading: np.ndarray, rate_error: np.ndarray, to_world: np.ndarray, errors: SensorErrors) -> np.ndarray:
    """`[N, 3]` where the fusion believes down is, in the true world.

    A complementary filter turns its estimate with the gyro and pulls it toward the accelerometer, less so the
    further that reads from 1 g. Its error stays a few degrees at most, so it obeys a linear equation, solved
    here in one pass: `error' = gyro error x down + pull * (accelerometer - estimate)`.
    """
    dt = 1 / PHYSICS_RATE
    world_reading = apply(to_world, reading)
    trust = np.exp(-(((np.linalg.norm(reading, axis=1) - 1) / 0.2) ** 2))
    pull = trust * dt / errors.time_constant
    turned = np.cross(apply(to_world, rate_error), DOWN) * dt
    source = turned + pull[:, None] * (world_reading - DOWN)
    source[:, 2] = 0  # length is fixed, so only the horizontal part can be wrong
    # error[k] = (1 - pull[k]) * error[k-1] + source[k]
    log_decay = np.cumsum(np.log1p(-np.minimum(pull, 0.5)))
    error = np.zeros((len(pull), 3))
    begin = np.cross(errors.initial_tilt, DOWN)
    for start in range(0, len(pull), 20_000):  # in stretches, so the exponentials cannot overflow
        stop = min(start + 20_000, len(pull))
        base = log_decay[start - 1] if start else 0.0
        grow = np.exp(base - log_decay[start:stop])[:, None]
        error[start:stop] = (begin + np.cumsum(source[start:stop] * grow, axis=0)) / grow
        begin = error[stop - 1]
    down = DOWN + error
    return down / np.linalg.norm(down, axis=1, keepdims=True)


def _low_pass(x: np.ndarray) -> np.ndarray:
    half = len(ANTI_ALIAS) // 2
    padded = np.pad(x, ((half, half), (0, 0)), mode="edge")
    return oaconvolve(padded, ANTI_ALIAS[:, None], mode="valid", axes=0)
