"""The MuJoCo gym: signs, symmetry, anatomy, labels, and what ends up on disk. Needs no downloads."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kinetix_ml.datasets import (
    CHANNELS,
    SAMPLE_RATE,
    STANDARD_GRAVITY,
    WINDOW,
    build_windows,
    load_recofit,
    split_gravity,
)
from kinetix_ml.labels import CLASS_LABELS, ML_ROOT, NULL_INDEX, index_of
from kinetix_ml.synthetic_bootstrap import imu_from_motion
from kinetix_ml.virtual_gym import dataset as dataset_module
from kinetix_ml.virtual_gym import (
    export_virtual_gym_replay_streams,
    generate_virtual_gym_dataset,
    load_virtual_gym_recordings,
)
from kinetix_ml.virtual_gym import kinematics as K
from kinetix_ml.virtual_gym.anthropometry import Lifter
from kinetix_ml.virtual_gym.daily import ACTIVITIES
from kinetix_ml.virtual_gym.episode import HOLDS, NULL_NAMES, STAYS_UPRIGHT, Recorded, plan_lift, plan_null, record
from kinetix_ml.virtual_gym.lifts import LIFTS, SUPPORTED, draw_recipe, is_possible
from kinetix_ml.virtual_gym.model import JOINTS
from kinetix_ml.virtual_gym.physics import Plan, Unstable, _targets, run, tracking_error
from kinetix_ml.virtual_gym.rig import Draw
from kinetix_ml.virtual_gym.sensor import SensorErrors, core_motion
from kinetix_ml.virtual_gym.stage import IDLE, Shape, Stage, pose
from kinetix_ml.virtual_gym.tempo import Tempo, perform

RECOFIT = ML_ROOT / "data/public/recofit/exercise_data.50.0000_singleonly.mat"
PERFECT = SensorErrors.none()


def lifter_and_rng(seed: int, wrist: str | None = None) -> tuple[Lifter, np.random.Generator]:
    rng = np.random.default_rng([seed, 2026])
    return Lifter.random(rng, wrist), rng


def simulate(
    name: str, seed: int = 0, wrist: str | None = None, variant: str | None = None, reps: int | None = None
) -> Recorded:
    """One recording. Like the generator, draws again when the physics blow up."""
    for attempt in range(4):
        lifter, rng = lifter_and_rng(seed + 1000 * attempt, wrist)
        episode = plan_lift(lifter, name, rng, variant, reps) if name in LIFTS else plan_null(lifter, name, rng)
        try:
            return record(episode, lifter, rng)
        except Unstable:
            continue
    raise AssertionError(f"{name} never stayed stable")


def in_set(r: Recorded) -> np.ndarray:
    return r.channels[round(r.start * SAMPLE_RATE) : round(r.stop * SAMPLE_RATE)]


def tilt(channels: np.ndarray) -> float:
    """Degrees between the two ends of the forearm's swing, from the gravity channels."""
    gravity = channels[:, 6:] - channels[:, 6:].mean(axis=0)
    along = gravity @ np.linalg.svd(gravity, full_matrices=False)[2][0]
    return float(np.degrees(np.percentile(along, 97) - np.percentile(along, 3)))


# MARK: Core Motion's signs


WATCH_ONLY = """<mujoco><option timestep="0.005" gravity="0 0 -9.80665"/><worldbody>
  <geom type="plane" size="1 1 0.1"/>
  <body name="b" pos="0 0 {height}">{joint}<geom type="box" size="0.022 0.0245 0.007" mass="0.06"/><site name="watch"/></body>
</worldbody><sensor><accelerometer site="watch"/><gyro site="watch"/><framequat objtype="site" objname="watch"/></sensor></mujoco>"""


def drop_watch(height: float, joint: str, seconds: float, spin=(0, 0, 0)) -> np.ndarray:
    model = mujoco.MjModel.from_xml_string(WATCH_ONLY.format(height=height, joint=joint))
    data = mujoco.MjData(model)
    if model.nv:
        data.qvel[3:6] = spin
    rows = []
    for _ in range(int(seconds / 0.005)):
        mujoco.mj_step(model, data)
        rows.append(data.sensordata.copy())
    s = np.array(rows)
    return core_motion(s[:, :3], s[:, 3:6], s[:, 6:10], "left", PERFECT, np.random.default_rng(0))


def test_a_watch_lying_face_up_reads_gravity_down_and_nothing_else() -> None:
    x = drop_watch(0.007, "<freejoint/>", 3.0)[50:-5]  # on a table, once it has settled
    np.testing.assert_allclose(x[:, 6:], np.tile([0, 0, -1], (len(x), 1)), atol=1e-3)
    np.testing.assert_allclose(x[:, :6], 0, atol=1e-3)


def test_a_falling_watch_reads_zero() -> None:
    x = drop_watch(20.0, "<freejoint/>", 1.0)[5:-5]
    np.testing.assert_allclose(x[:, :3] + x[:, 6:], 0, atol=1e-3)  # the raw accelerometer
    np.testing.assert_allclose(x[:, 6:], np.tile([0, 0, -1], (len(x), 1)), atol=1e-3)
    np.testing.assert_allclose(x[:, 2], 1, atol=1e-3)  # userAcceleration is minus the true acceleration in g


def test_gyro_turns_the_right_way() -> None:
    x = drop_watch(50.0, "<freejoint/>", 1.0, spin=(1.5, 0, 0))[5:-5]
    np.testing.assert_allclose(x[:, 3], 1.5, atol=0.01)
    for a, b in zip(x[:-1], x[1:], strict=True):
        np.testing.assert_allclose(Rotation.from_rotvec(-a[3:6] / SAMPLE_RATE).apply(a[6:]), b[6:], atol=1e-3)


def test_signs_match_the_analytic_simulator() -> None:
    """The same arm movement through this sensor model and through `imu_from_motion` in synthetic_bootstrap."""
    t = np.arange(0, 6, 0.005)
    angle, height = 0.9 * np.sin(2 * np.pi * 0.5 * t), 0.15 * np.sin(2 * np.pi * 0.7 * t)
    turn = Rotation.from_euler("yxz", np.stack([angle, 0.4 * angle, 0.2 + 0 * t], axis=1))
    position = np.stack([0.1 * angle, 0 * t, height], axis=1)
    acceleration = np.gradient(np.gradient(position, 0.005, axis=0), 0.005, axis=0)
    felt = turn.inv().apply(acceleration + [0, 0, STANDARD_GRAVITY])
    rate = (turn[:-1].inv() * turn[1:]).as_rotvec() / 0.005
    mine = core_motion(
        felt,
        np.vstack([rate, rate[-1:]]),
        np.roll(turn.as_quat(), 1, axis=1),
        "left",
        PERFECT,
        np.random.default_rng(0),
    )
    theirs = imu_from_motion(turn[::4], position[::4], np.random.default_rng(0), quiet=True)
    # The fusion filter leans a little toward the accelerometer, so gravity may be off by a degree or two.
    np.testing.assert_allclose((mine[:, :3] + mine[:, 6:])[10:-10], (theirs[:, :3] + theirs[:, 6:])[10:-10], atol=0.02)
    centred = (theirs[1:, 3:6] + theirs[:-1, 3:6]) / 2  # theirs are the turns between samples
    np.testing.assert_allclose(mine[10:-10, 3:6], centred[9:-10], atol=0.03)
    np.testing.assert_allclose(mine[10:-10, 6:], theirs[10:-10, 6:], atol=0.06)


def test_a_hanging_arm_points_gravity_at_the_hand() -> None:
    for wrist in ("left", "right"):
        lifter, rng = lifter_and_rng(3, wrist)
        straight = Shape((0, 0.0, -1), (1, 0, 0), 2, 0)
        felt = run(Plan(pose(lifter, straight, straight).held(400), wander=0.0), lifter, rng)
        x = core_motion(felt.specific_force, felt.gyro, felt.attitude, wrist, PERFECT, rng)[100:]
        assert x[:, 6].mean() > 0.9
        np.testing.assert_allclose(x[:, :3].mean(axis=0), 0, atol=0.02)
        np.testing.assert_allclose(np.linalg.norm(x[:, 6:], axis=1), 1, atol=1e-5)


# MARK: Left and right


def mirrored(motion: K.Motion) -> K.Motion:
    """The same movement seen in a mirror: left and right trade places."""
    swapped = {
        name: getattr(motion, name)[:, ::-1]
        for name in ("clavicle", "shoulder", "elbow", "roll", "deviation", "extension", "hip", "knee", "ankle")
    }
    return K.Motion(
        root_pos=motion.root_pos * K.MIRROR,
        root_rot=K.mirror_matrix(motion.root_rot),
        spine=motion.spine * [1, -1, -1],
        **swapped,
    )


@pytest.mark.parametrize(
    "slug", ["dumbbell-lateral-raise", "dumbbell-single-arm-row", "push-up", "barbell-bench-press", "dumbbell-lunge"]
)
def test_either_wrist_records_the_same_lift(slug: str) -> None:
    """A left-handed watch, and its mirror image: a right-handed watch on a lifter who moves the other way round."""
    lifter, rng = lifter_and_rng(5, "left")
    recipe = draw_recipe(slug, Draw(lifter, rng, slug), "standard" if slug in SUPPORTED else None)
    motion = recipe.motion(perform(recipe.tempo, lifter, rng, 4))
    channels = []
    for wrist, seen in (("left", motion), ("right", mirrored(motion))):
        steady = replace(lifter, wrist=wrist, tremor=0.0)
        felt = run(Plan(seen, effort=2.0, wander=0.0), steady, np.random.default_rng(1))
        assert felt.model.body("watch").parentid[0] == felt.model.body("radius_L" if wrist == "left" else "radius_R").id
        channels.append(core_motion(felt.specific_force, felt.gyro, felt.attitude, wrist, PERFECT, rng)[50:])
    left, right = channels
    assert np.abs(left[:, 3:6]).max() > 0.3  # something happens
    np.testing.assert_allclose(left, right, atol=0.02)


# MARK: The body


def test_planned_angles_put_mujocos_hands_and_feet_where_they_should_be() -> None:
    for seed, slug in enumerate(("barbell-overhead-press", "push-up", "kettlebell-swing", "barbell-back-squat")):
        lifter, rng = lifter_and_rng(seed)
        recipe = draw_recipe(slug, Draw(lifter, rng, slug))
        motion = recipe.motion(perform(recipe.tempo, lifter, rng, 3))
        targets, _, margin = _targets(motion)
        assert np.degrees(margin) > 25  # the shoulder's hinges stay clear of locking up
        model = run(Plan(motion.at(0).held(20)), lifter, rng).model
        # `run` chose hinges for a still pose. Build the ones for the whole movement.
        felt = run(Plan(motion, wander=0.0), lifter, rng)
        model, data = felt.model, mujoco.MjData(felt.model)
        t = K.trunk(lifter.body, motion.root_pos, motion.root_rot, motion.spine, motion.clavicle)
        for i in (0, len(motion) // 3, len(motion) // 2):
            data.qpos[:3], data.qpos[3:7] = motion.root_pos[i], K.matrix_to_quat(motion.root_rot[i][None])[0]
            for column, (joint, _) in enumerate(JOINTS):
                data.qpos[model.joint(joint).qposadr[0]] = targets[i, column]
            mujoco.mj_kinematics(model, data)
            for side, name in enumerate("LR"):
                arm = K.Arm(*(getattr(motion, f)[:, side] for f in K.Arm.__dataclass_fields__))
                _, grip, hand = K.hand_pose(lifter.body, t, side, arm)
                site = data.site(f"grip_{name}")
                np.testing.assert_allclose(site.xpos, grip[i], atol=1e-4)
                np.testing.assert_allclose(site.xmat.reshape(3, 3), hand[i], atol=1e-4)


def test_the_watch_rides_on_a_springy_strap() -> None:
    lifter, rng = lifter_and_rng(9)
    felt = run(Plan(pose(lifter, IDLE, IDLE).held(300)), lifter, rng, keep_states=True)
    model = felt.model
    watch = model.body("watch")
    assert 0.05 < watch.mass[0] < 0.07
    strap = [model.joint(f"strap_{kind}{i}") for kind in ("slide", "turn") for i in range(3)]
    assert all(j.stiffness[0] > 0 and j.damping[0] > 0 for j in strap)
    moved = felt.states[:, 1 + np.array([j.qposadr[0] for j in strap])]
    assert 1e-5 < np.abs(moved[-1, :3]).max() < 0.01  # it sags under its own weight, by less than a centimetre
    assert 0.02 <= lifter.strap.proximal <= 0.05


@pytest.mark.parametrize("slug", LIFTS)
def test_every_lift_stays_within_what_joints_can_do(slug: str) -> None:
    for seed in range(4):
        lifter, rng = lifter_and_rng(seed)
        assert is_possible(draw_recipe(slug, Draw(lifter, rng, slug)))


def test_the_physics_follow_the_plan() -> None:
    lifter, rng = lifter_and_rng(12)
    episode = plan_lift(lifter, "dumbbell-shoulder-press", rng, reps=4)
    error = tracking_error(episode.plan, run(episode.plan, lifter, rng), lifter)
    assert np.median(error) < 0.06 and np.percentile(error, 99) < 0.25  # metres


# MARK: Sets


@pytest.mark.parametrize("seed", range(6))
def test_tempo_does_the_reps_it_says(seed: int) -> None:
    lifter, rng = lifter_and_rng(seed)
    for tempo in (Tempo(), Tempo(begins_at_end=True), Tempo(alternate=1.0)):
        r = perform(tempo, lifter, rng)
        s = r.progress[:, lifter.side]
        assert np.sum((s[1:] > 0.5) & (s[:-1] <= 0.5)) == r.count
        assert 0 < r.start < r.stop <= len(r) / K.REF_RATE
        before = s[: int(r.start * K.REF_RATE) - 5]
        assert np.ptp(before) < 0.02  # nothing moves until the set starts


def test_fatigue_slows_the_last_reps() -> None:
    ratios = []
    for seed in range(40):
        lifter, rng = lifter_and_rng(seed)
        r = perform(Tempo(), lifter, rng, 12)
        s = r.progress[:, 0]
        up = np.flatnonzero((s[1:] > 0.5) & (s[:-1] <= 0.5))
        ratios.append(np.diff(up)[-3:].mean() / np.diff(up)[:3].mean())
    assert np.mean(ratios) > 1.05


@pytest.mark.parametrize("slug", LIFTS)
def test_every_lift_records_a_whole_episode(slug: str) -> None:
    r = simulate(slug, seed=1)
    x = r.channels
    seconds = len(x) / SAMPLE_RATE
    assert x.shape[1] == len(CHANNELS) and x.dtype == np.float32 and np.isfinite(x).all()
    assert r.is_lift and r.name == slug and 3 <= r.reps <= 20
    assert 1 < r.start < r.stop < seconds - 5  # walks in, and rests afterwards
    assert 0.5 < (r.stop - r.start) / r.reps < 14
    np.testing.assert_allclose(np.linalg.norm(x[:, 6:], axis=1), 1, atol=1e-5)
    assert np.abs(x[:, :3]).max() < 16 and np.abs(x[:, 3:6]).max() < 45
    assert np.abs(in_set(r)[:, 3:6]).mean() > 0.02


@pytest.mark.parametrize("name", NULL_NAMES)
def test_every_null_activity_records(name: str) -> None:
    r = simulate(name, seed=2)
    assert not r.is_lift and r.reps == 0
    assert np.isfinite(r.channels).all() and len(r.channels) > 2 * WINDOW


def test_there_are_enough_kinds_of_null() -> None:
    assert len(NULL_NAMES) == len(HOLDS) + len(ACTIVITIES) >= 30


@pytest.mark.parametrize(("slug", "variant"), [(slug, v) for slug, variants in SUPPORTED.items() for v in variants])
def test_the_hand_carries_the_body(slug: str, variant: str) -> None:
    r = simulate(slug, seed=4, variant=variant, reps=5)
    x = in_set(r)
    assert r.variant.startswith(variant)
    # Gravity points at the hand on a floor and away from it on a bar, for the whole set.
    assert (x[:, 6] * STAYS_UPRIGHT[slug] > 0.2).all()
    assert 3 < tilt(x) < 70
    assert np.sqrt((x[:, :3] ** 2).sum(axis=1).mean()) < (1.2 if variant in ("explosive", "kipping") else 0.35)  # g


def test_strict_variants_tilt_little() -> None:
    for slug, limit in (("pull-up", 14), ("push-up", 17)):
        tilts = [tilt(in_set(simulate(slug, seed=seed, variant="strict-slow", reps=4))) for seed in range(8)]
        assert 4 < np.median(tilts) < limit


def test_holds_look_like_a_set_that_never_starts() -> None:
    for name, sign in (("plank", 1), ("dead-hang", -1), ("dip-support-hold", 1)):
        still = []
        for seed in range(5):
            x = simulate(name, seed=seed).channels
            busy = np.convolve(np.linalg.norm(x[:, 3:6], axis=1), np.ones(200) / 200, "valid")
            calm = x[busy.argmin() :][:200]
            still.append(np.abs(calm[:, 3:6]).mean())
            if name != "plank":  # an elbow plank lays the forearm flat
                assert np.sign(calm[:, 6].mean()) == sign
        assert np.median(still) < 0.15  # rad/s


def test_swaying_hangs_sway() -> None:
    sways = []
    for seed in range(6):
        lifter, rng = lifter_and_rng(seed)
        episode = plan_null(lifter, "swaying-dead-hang", rng, seconds=12)
        (start, stop), channels = episode.plan.free[0], record(episode, lifter, rng).channels
        sways.append(tilt(channels[int((start + 3) * SAMPLE_RATE) : int((stop - 2) * SAMPLE_RATE)]))
    assert 1.5 < np.median(sways) < 12  # end to end, so a sway of a degree or so to six either way


# MARK: The data set


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("vgym")
    summary = generate_virtual_gym_dataset(path, lifters=6, seed=3)
    assert summary["lifters"] == 6 and summary["windows"] > 1000
    return path


def test_splits_are_disjoint_and_eighty_ten_ten() -> None:
    parts = dataset_module.split_lifters(600, 42)
    assert {k: len(v) for k, v in parts.items()} == {"train": 480, "val": 60, "test": 60}
    assert sorted(sum(parts.values(), [])) == list(range(600))


def test_lifters_never_cross_splits(cache: Path) -> None:
    groups = {split: {r.group for r in load_virtual_gym_recordings(cache, split)} for split in ("train", "val", "test")}
    assert all(groups.values())
    assert not (groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"])
    assert all(
        g.startswith("vgym-lifter-") and len(g) == len("vgym-lifter-0000") for part in groups.values() for g in part
    )
    assert len(load_virtual_gym_recordings(cache)) == sum(len(load_virtual_gym_recordings(cache, s)) for s in groups)
    with pytest.raises(ValueError, match="split"):
        load_virtual_gym_recordings(cache, "holdout")


@pytest.mark.parametrize("split", ["val", "test"])
def test_held_out_lifters_do_everything(cache: Path, split: str) -> None:
    recordings = load_virtual_gym_recordings(cache, split)
    seen = {int(label) for r in recordings for label in np.unique(r.label)}
    assert seen == set(range(len(CLASS_LABELS)))
    index = json.loads((cache / "index.json").read_text())["recordings"]
    assert {e["name"] for e in index if e["split"] == split and not e["is_lift"]} == set(NULL_NAMES)


def test_recordings_are_labelled_only_inside_the_set(cache: Path) -> None:
    for r in load_virtual_gym_recordings(cache):
        assert r.source == "vgym" and r.channels.shape == (len(r.label), 9)
        assert ((r.label != NULL_INDEX) == r.active).all()
        if r.active.any():
            assert len(np.unique(r.label[r.active])) == 1
            assert np.sum(np.diff(r.active.astype(int)) != 0) == 2  # one set, with something on both sides
    windows = build_windows(load_virtual_gym_recordings(cache, "test"), max_per_recording=6)
    assert np.isfinite(windows.x).all() and set(np.unique(windows.active)) == {0.0, 1.0}


def test_a_lifter_is_the_same_whichever_worker_runs_them(cache: Path) -> None:
    """Runs one lifter again in this process and finds the same bytes that the pool wrote."""
    number = dataset_module.split_lifters(6, 3)["train"][1]
    _, entries, signals, _ = dataset_module._simulate_lifter((3, number, "train", 1))
    index = json.loads((cache / "index.json").read_text())["recordings"]
    stored = [e for e in index if e["group"] == dataset_module.lifter_group(number)]
    everything = np.fromfile(cache / "signals_train.f32", "<f4").reshape(-1, 9)
    assert [e["name"] for e in stored] == [e["name"] for e in entries]
    for e, x in zip(stored, signals, strict=True):
        np.testing.assert_array_equal(everything[e["offset"] : e["offset"] + e["count"]], x)


def test_replay_streams_match_the_swift_runner(cache: Path, tmp_path: Path) -> None:
    path = export_virtual_gym_replay_streams(cache, tmp_path / "episodes_test", "test")
    assert path == tmp_path / "episodes_test.json"
    streams = json.loads(path.read_text())
    signal = np.fromfile(tmp_path / "episodes_test.f32", "<f4")
    recordings = load_virtual_gym_recordings(cache, "test")
    assert len(streams) == len(recordings)
    expected = 0
    for stream, r in zip(streams, recordings, strict=True):
        assert stream["offset"] == expected  # in floats, one stream right after the other
        x = signal[stream["offset"] : stream["offset"] + stream["count"] * 9].reshape(-1, 9)
        np.testing.assert_array_equal(x, r.channels)
        expected += stream["count"] * 9
        for s in stream["sets"]:
            assert set(s) == {"start", "end", "reps", "name"}
            assert isinstance(s["reps"], int) and s["reps"] >= 3 and s["name"] in CLASS_LABELS
            assert 0 < s["start"] < s["end"] < stream["count"] / SAMPLE_RATE
            middle = int((s["start"] + s["end"]) / 2 * SAMPLE_RATE)
            assert r.active[middle] and r.label[middle] == index_of(s["name"])
        assert (stream["kind"] == "null") == (not stream["sets"])
        for hold in stream["holds"]:
            assert hold["name"] in HOLDS and 0 < hold["start"] < hold["end"] < stream["count"] / SAMPLE_RATE
            during = r.channels[int(hold["start"] * SAMPLE_RATE) : int(hold["end"] * SAMPLE_RATE)]
            assert np.median(np.abs(during[:, 3:6])) < 0.2  # rad/s
        assert bool(stream["holds"]) == (stream["activity"] in HOLDS)
    assert expected == len(signal)
    assert len({s["name"] for s in streams}) == len(streams)
    assert {s["sets"][0]["name"] for s in streams if s["sets"]} == set(CLASS_LABELS[1:])


# MARK: Against people


@pytest.mark.skipif(not RECOFIT.exists(), reason="RecoFit is not downloaded")
def test_the_forearm_hangs_and_moves_as_it_does_in_recofit() -> None:
    """Signs and sizes only. RecoFit's band sits high on the forearm, so the axes across it are approximate."""
    real: dict[int, list[np.ndarray]] = {}
    for r in load_recofit(RECOFIT):
        real.setdefault(int(r.label[0]), []).append(r.channels)
    for slug in (
        "push-up",
        "tricep-dip",
        "barbell-bench-press",
        "dumbbell-shoulder-press",
        "dumbbell-lateral-raise",
        "dumbbell-bicep-curl",
        "dumbbell-lunge",
    ):
        people = real[index_of(slug)]
        virtual = [in_set(simulate(slug, seed=seed)) for seed in range(8)]
        along = [np.median([x[:, 6].mean() for x in xs]) for xs in (people, virtual)]
        assert abs(along[0] - along[1]) < 0.35, slug  # g along the forearm, so no sign flip either
        if abs(along[0]) > 0.3:
            assert np.sign(along[0]) == np.sign(along[1]), slug
        speed = [np.median([np.sqrt((x[:, 3:6] ** 2).sum(axis=1).mean()) for x in xs]) for xs in (people, virtual)]
        assert 1 / 3 < speed[1] / speed[0] < 3, slug


def test_core_motion_split_agrees_with_the_shared_gravity_filter() -> None:
    """`split_gravity` rebuilds gravity for the public data. Given this gym's raw readings it should land close."""
    x = in_set(simulate("dumbbell-lateral-raise", seed=6))
    (found,) = split_gravity([x[:, :3] + x[:, 6:]], [x[:, 3:6]])
    error = np.degrees(np.arccos(np.clip((found[:, 6:] * x[:, 6:]).sum(axis=1), -1, 1)))
    assert np.median(error) < 8


def test_stage_moves_no_faster_than_an_arm_can() -> None:
    lifter, rng = lifter_and_rng(1)
    stage = Stage(lifter, rng)
    stage.add(pose(lifter, IDLE, IDLE).held(50))
    overhead = Shape((0.1, 0.1, 1), (1, 0, 0), 20, 0)
    stage.go(pose(lifter, overhead, overhead), 0.1)
    assert stage.now > 1.0
