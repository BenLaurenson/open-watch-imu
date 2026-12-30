"""Virtual lifters: body size, strength, steadiness, and how the watch sits on the wrist.

Segment lengths and masses follow Winter's "Biomechanics and Motor Control of Human Movement" as shares of
height and body mass, with a few percent of personal variation on top.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Strap:
    """The watch on the skin. Angles are how it is seated, the rest is how it gives."""

    proximal: float  # metres from the wrist joint to the middle of the case
    roll: float  # radians about the forearm
    pitch: float
    yaw: float
    slide_hz: float  # natural frequency of the case shifting on the skin. Loose straps are slow.
    turn_hz: float
    damping: float  # share of critical damping
    mass: float

    @classmethod
    def random(cls, rng: np.random.Generator) -> Strap:
        tight = rng.uniform()  # 0 is a loose sports loop, 1 is an Alpine loop pulled tight
        return cls(
            proximal=rng.uniform(0.020, 0.050),
            roll=np.deg2rad(np.clip(rng.normal(0, 9), -18, 18)),
            pitch=np.deg2rad(np.clip(rng.normal(0, 4.5), -10, 10)),
            yaw=np.deg2rad(np.clip(rng.normal(0, 3), -7, 7)),
            slide_hz=9 + 17 * tight * rng.uniform(0.8, 1.2),
            turn_hz=8 + 14 * tight * rng.uniform(0.8, 1.2),
            damping=rng.uniform(0.25, 0.8),
            mass=rng.uniform(0.058, 0.066),  # Apple Watch Ultra is 61 g without its strap
        )


@dataclass(frozen=True)
class Body:
    height: float
    mass: float
    upper_arm: float
    forearm: float  # elbow to wrist joint
    hand: float  # wrist joint to the middle of the fist
    clavicle: float  # breastbone to shoulder joint
    lumbar: float  # hips to the bend in the lower back
    thorax: float  # lower back to the collar bones
    thigh: float
    shank: float
    foot: float  # ankle above the sole
    hip_width: float  # half the distance between the hips
    chest: float  # shoulder joint line to the front of the chest

    @property
    def grip(self) -> np.ndarray:
        """Middle of a held handle, from the wrist joint in the hand's frame. It sits on the palm side."""
        return np.array([self.hand, 0.0, -0.018])

    @property
    def clavicle_origin(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.thorax])

    @property
    def standing(self) -> float:
        """Height of the hips when standing up straight."""
        return self.thigh + self.shank + self.foot

    @property
    def arm(self) -> float:
        return self.upper_arm + self.forearm


@dataclass(frozen=True)
class Lifter:
    body: Body
    wrist: str  # which arm wears the watch, "left" or "right"
    strap: Strap
    strength: float  # 1 is an average gym goer. Scales the load.
    pace: float  # multiplies every phase of a rep
    depth: float  # share of the full range of motion
    steadiness: float  # 1 is average, larger wobbles more
    tremor: float  # degrees of 4 to 12 Hz shake when fresh
    stiffness: float  # muscle gain
    style: np.ndarray = field(repr=False)  # personal quirks, standard normal, used by the lifts

    @property
    def side(self) -> int:
        return 0 if self.wrist == "left" else 1

    @classmethod
    def random(cls, rng: np.random.Generator, wrist: str | None = None) -> Lifter:
        tall = rng.normal()
        height = float(np.clip(1.74 + 0.095 * tall, 1.50, 2.00))
        mass = float(np.clip(height**2 * rng.normal(25.5, 3.2), 48, 130))

        def share(fraction: float, spread: float = 0.035) -> float:
            return float(height * fraction * np.clip(rng.normal(1, spread), 0.9, 1.1))

        heavy = np.sqrt(mass / (height**2 * 25.5))
        body = Body(
            height=height,
            mass=mass,
            upper_arm=share(0.172),
            forearm=share(0.146),
            hand=share(0.048),
            clavicle=share(0.112) * heavy**0.4,
            lumbar=share(0.075),
            thorax=share(0.213),
            thigh=share(0.245),
            shank=share(0.246),
            foot=share(0.039),
            hip_width=share(0.052),
            chest=float(0.138 * heavy * rng.uniform(0.86, 1.16)),
        )
        return cls(
            body=body,
            wrist=wrist or ("left" if rng.random() < 0.72 else "right"),
            strap=Strap.random(rng),
            strength=float(np.exp(rng.normal(0, 0.35))),
            pace=float(np.exp(rng.normal(0, 0.2))),
            depth=float(np.clip(rng.normal(0.95, 0.07), 0.75, 1.08)),
            steadiness=float(np.exp(rng.normal(0, 0.35))),
            tremor=float(np.clip(np.exp(rng.normal(np.log(0.02), 0.6)), 0.004, 0.07)),
            stiffness=float(np.exp(rng.normal(0, 0.2))),
            style=np.clip(rng.normal(size=16), -2.2, 2.2),
        )
