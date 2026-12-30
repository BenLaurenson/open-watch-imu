"""Run with `uv run pytest`. Needs no downloads. Core ML predictions need macOS."""

from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import savemat
from scipy.spatial.transform import Rotation

from kinetix_ml import benchmark, export_coreml
from kinetix_ml.datasets import (
    CHANNELS,
    CONTEXT,
    CSV_COLUMNS,
    MARGIN,
    MAX_TEMPO,
    RECOFIT_BAND_TO_WATCH,
    RECOFIT_EXERCISES,
    RECOFIT_TO_CANONICAL,
    SAMPLE_RATE,
    STANDARD_GRAVITY,
    WINDOW,
    AugmentConfig,
    Recording,
    WindowSet,
    augment,
    build_windows,
    load_mmfit,
    load_recofit,
    load_watch_csv,
    move_along_forearm,
    rotate_channels,
    rotation_matrices,
    split_by_group,
    split_gravity,
    tempo_warp,
)
from kinetix_ml.labels import (
    CLASS_LABELS,
    NULL_INDEX,
    NUM_CLASSES,
    UNKNOWN_EXERCISE,
    WATCH_RESOURCES,
    auto_detected_ids,
    index_of,
)
from kinetix_ml.metrics import predict, score
from kinetix_ml.model import EMBEDDING_DIM, ExerciseEncoder
from kinetix_ml.synthetic_bootstrap import (
    HOLDS,
    NULL_ACTIVITIES,
    SUPPORTED_LIFTS,
    Lifter,
    imu_from_motion,
    simulate_null,
    simulate_recordings,
    simulate_set,
    simulate_supported_set,
)
from kinetix_ml.train import (
    CLASS_WEIGHT,
    DEFAULT_CHECKPOINT,
    Splits,
    load_checkpoint,
    multitask_loss,
    sampling_weights,
    supervised_contrastive_loss,
    train,
)

SHIPPED_MODEL = WATCH_RESOURCES / export_coreml.MODEL_NAME
SHIPPED_LABELS = WATCH_RESOURCES / export_coreml.LABELS_NAME
needs_core_ml = pytest.mark.skipif(sys.platform != "darwin", reason="Core ML predictions need macOS")


@pytest.fixture(scope="module")
def simulated() -> WindowSet:
    return build_windows(simulate_recordings(6, seed=5), max_per_recording=4)


def ramp(n: int) -> np.ndarray:
    return np.tile(np.arange(n, dtype=np.float32)[:, None], (1, 9))


# MARK: Labels


def test_every_class_is_an_auto_detected_catalog_exercise() -> None:
    assert CLASS_LABELS[NULL_INDEX] == "null"
    assert NUM_CLASSES == len(set(CLASS_LABELS)) == 32
    assert set(CLASS_LABELS[1:]) <= auto_detected_ids()
    assert set(RECOFIT_EXERCISES.values()) <= set(CLASS_LABELS)


def test_index_of_separates_null_from_unknown() -> None:
    assert index_of("") == index_of(None) == index_of("null") == NULL_INDEX
    assert index_of("push-up") == CLASS_LABELS.index("push-up")
    assert index_of("jumping-jack") == UNKNOWN_EXERCISE


# MARK: Windows


def test_windows_slide_by_half_a_second() -> None:
    windows = build_windows([Recording.uniform(ramp(228), 5, True, "a", "watch")])
    assert windows.x.shape == (5, 9, CONTEXT)
    assert windows.model_input.shape == (5, 9, WINDOW)
    assert windows.model_input[:, 0, 0].tolist() == [0, 25, 50, 75, 100]
    assert windows.model_input[0, 3].tolist() == list(range(WINDOW))


def test_window_label_follows_the_majority() -> None:
    label = np.where(np.arange(256) < 128, NULL_INDEX, 7)
    recording = Recording(ramp(256), label, label == 7, "a", "watch")
    windows = build_windows([recording], hop=32)
    assert windows.y.tolist() == [0, 0, 7, 7, 7]
    assert windows.active.tolist() == [0, 0, 1, 1, 1]


def test_recordings_shorter_than_a_window_are_skipped() -> None:
    assert len(build_windows([Recording.uniform(ramp(WINDOW - 1), 1, True, "a", "watch")])) == 0


def test_splits_never_share_a_person(simulated: WindowSet) -> None:
    parts = split_by_group(simulated, (0.5, 0.25, 0.25))
    groups = [set(p.group) for p in parts]
    assert sum(map(len, parts)) == len(simulated)
    assert all(groups) and not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


# MARK: Kinetix Watch CSV


def write_csv(path: Path, rows: list[tuple[float, str, str]], columns: tuple[str, ...] = CSV_COLUMNS) -> Path:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for t, exercise, set_id in rows:
            channels = [np.sin(t), 0, 0, t, 0, 0, 1, 0, 0]
            writer.writerow([t, *channels, exercise, set_id, ""][: len(columns)])
    return path


def test_watch_csv_becomes_uniform_recordings(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    t = np.arange(0, 20, 0.02) + rng.uniform(-0.004, 0.004, 1000)
    rows = [(x, "" if x < 5 else "push-up" if x < 12 else "jumping-jack", "" if x < 5 else "s") for x in t]
    recordings = load_watch_csv(write_csv(tmp_path / "session.csv", rows))
    assert [int(r.label[0]) for r in recordings] == [NULL_INDEX, index_of("push-up"), UNKNOWN_EXERCISE]
    assert [bool(r.active[0]) for r in recordings] == [False, True, True]
    assert {r.group for r in recordings} == {"session"}
    # The third channel is time itself, so uniform resampling means even steps.
    np.testing.assert_allclose(np.diff(recordings[1].channels[:, 3]), 1 / SAMPLE_RATE, atol=1e-4)


def test_watch_csv_splits_at_sensor_gaps(tmp_path: Path) -> None:
    t = np.concatenate([np.arange(0, 4, 0.02), np.arange(6, 10, 0.02)])
    recordings = load_watch_csv(write_csv(tmp_path / "gap.csv", [(x, "push-up", "s") for x in t]))
    assert [len(r.channels) for r in recordings] == [200, 200]


def test_watch_csv_reports_missing_columns(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "bad.csv", [(0, "", "")], CSV_COLUMNS[:-1])
    with pytest.raises(ValueError, match="rep_index"):
        load_watch_csv(path)


# MARK: Public datasets


def test_gravity_filter_recovers_what_the_simulator_put_in() -> None:
    rng = np.random.default_rng(3)
    truth, _ = simulate_set("dumbbell-bicep-curl", Lifter.random(rng), rng, quiet=True)
    total = truth[:, :3] + truth[:, 6:]
    (found,) = split_gravity([total], [truth[:, 3:6]])
    np.testing.assert_allclose(found[:, :3] + found[:, 6:], total, atol=1e-5)
    error = np.degrees(np.arccos(np.clip((found[:, 6:] * truth[:, 6:]).sum(axis=1), -1, 1)))
    assert np.median(error) < 5


def test_recofit_adapter_maps_axes_units_and_labels(tmp_path: Path) -> None:
    t = np.arange(400) / 50
    acc = np.column_stack([t, np.full(400, -1.0), np.zeros(400), np.zeros(400)])  # arm hanging down
    gyro = np.column_stack([t, np.zeros(400), np.zeros(400), np.full(400, 90.0)])
    cells = np.empty((1, 3), object)
    for i, name in enumerate(["Pushups", "Non-Exercise", "Dumbbell Row (knee on bench) (left arm)"]):
        cells[0, i] = {"activityName": name, "subjectID": 7, "data": {"accelDataMatrix": acc, "gyroDataMatrix": gyro}}
    savemat(tmp_path / "exercise_data.50.0000_singleonly.mat", {"subject_data": cells})

    recordings = load_recofit(tmp_path)
    assert [int(r.label[0]) for r in recordings] == [index_of("push-up"), NULL_INDEX]  # the other arm is skipped
    assert recordings[0].group == "recofit-7"
    np.testing.assert_allclose(recordings[0].channels[0, 6:], [1, 0, 0], atol=0.1)  # gravity toward the hand
    np.testing.assert_allclose(recordings[0].channels[:, 3:6], np.tile([0, np.pi / 2, 0], (400, 1)), atol=1e-5)
    assert np.linalg.det(RECOFIT_TO_CANONICAL) == pytest.approx(1)


def test_a_band_moved_to_the_still_point_stops_accelerating() -> None:
    """A forearm rocking over a planted wrist: the band swings, the wrist does not."""
    t = np.arange(500) / SAMPLE_RATE
    tilt = 0.25 * np.sin(2 * np.pi * 0.7 * t)
    forearm = Rotation.from_rotvec(np.outer(tilt, [0, 1, 0])) * Rotation.from_euler("y", 90, degrees=True)
    band = imu_from_motion(forearm, -0.25 * forearm.apply([1, 0, 0]), np.random.default_rng(0), quiet=True)
    total, gyro, gravity = band[:, :3] + band[:, 6:], band[:, 3:6], band[:, 6:]
    assert np.abs(total - gravity).max() > 0.1
    np.testing.assert_allclose(move_along_forearm(total, gyro, 0.25)[10:-10], gravity[10:-10], atol=0.01)
    assert 0 < RECOFIT_BAND_TO_WATCH < 0.25


def test_mmfit_adapter_gives_both_wrists_the_same_signal(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    canonical, _ = simulate_set("dumbbell-lateral-raise", Lifter.random(rng), rng, reps=8, quiet=True)
    n = len(canonical)
    frames, milliseconds = np.arange(n) * 30 / SAMPLE_RATE, np.arange(n) * 20.0
    with zipfile.ZipFile(tmp_path / "mm-fit.zip", "w") as z:
        z.writestr("mm-fit/w00/w00_labels.csv", f"0,{int(frames[-1])},8,lateral_shoulder_raises\n")
        for side, vector, spin in (("l", [1, 1, 1], [1, 1, 1]), ("r", [-1, 1, 1], [1, -1, -1])):
            android = -(canonical[:, :3] + canonical[:, 6:]) * vector * STANDARD_GRAVITY
            for kind, values in (("acc", android), ("gyr", canonical[:, 3:6] * spin)):
                buffer = io.BytesIO()
                np.save(buffer, np.column_stack([frames, milliseconds, values]))
                z.writestr(f"mm-fit/w00/w00_sw_{side}_{kind}.npy", buffer.getvalue())
    left, right = load_mmfit(tmp_path)
    np.testing.assert_allclose(left.channels, right.channels, atol=1e-5)
    assert int(left.label[0]) == index_of("dumbbell-lateral-raise")
    np.testing.assert_allclose(left.channels[:, 3:6], canonical[: len(left.channels), 3:6], atol=1e-4)


# MARK: Simulator


def test_simulated_signs_match_core_motion() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(200) / SAMPLE_RATE
    flat = Rotation.identity(200)  # watch face up
    still = imu_from_motion(flat, np.zeros((200, 3)), rng, quiet=True)
    np.testing.assert_allclose(still[:, 6:], np.tile([0, 0, -1], (200, 1)), atol=1e-6)

    falling = np.zeros((200, 3))
    falling[:, 2] = -0.5 * STANDARD_GRAVITY * t**2
    freefall = imu_from_motion(flat, falling, rng, quiet=True)[2:-2]
    np.testing.assert_allclose(freefall[:, :3] + freefall[:, 6:], 0, atol=1e-3)  # an accelerometer reads zero


def test_simulated_gyro_explains_how_gravity_moves() -> None:
    rng = np.random.default_rng(2)
    x, _ = simulate_set("dumbbell-hammer-curl", Lifter.random(rng), rng, quiet=True)
    gyro, gravity = x[:, 3:6], x[:, 6:]
    np.testing.assert_allclose(np.linalg.norm(gravity, axis=1), 1, atol=1e-5)
    turned = Rotation.from_rotvec(-gyro[:-1] / SAMPLE_RATE).apply(gravity[:-1])
    np.testing.assert_allclose(turned, gravity[1:], atol=1e-4)


@pytest.mark.parametrize("slug", CLASS_LABELS[1:])
def test_every_lift_simulates_plausibly(slug: str) -> None:
    rng = np.random.default_rng(11)
    x, active = simulate_set(slug, Lifter.random(rng), rng)
    assert np.isfinite(x).all() and x.shape == (len(active), len(CHANNELS))
    assert active.mean() > 0.5
    assert np.abs(x[:, :3]).max() < 8 and np.abs(x[:, 3:6]).max() < 25  # g and rad/s


@pytest.mark.parametrize("name", [*NULL_ACTIVITIES, *HOLDS])
def test_every_null_activity_simulates_plausibly(name: str) -> None:
    rng = np.random.default_rng(12)
    x = simulate_null(name, Lifter.random(rng), rng, seconds=10)
    assert x.shape == (500, 9) and np.isfinite(x).all()
    assert np.abs(x[:, :3]).max() < 8 and np.abs(x[:, 3:6]).max() < 25


def tilt_range(x: np.ndarray) -> float:
    """Degrees the forearm tilts back and forth, from the gravity channels."""
    gravity = x[:, 6:] - x[:, 6:].mean(axis=0)
    along = gravity @ np.linalg.svd(gravity, full_matrices=False)[2][0]
    return float(np.degrees(np.percentile(along, 97) - np.percentile(along, 3)))


GRIPS = [(slug, grip) for slug, lift in SUPPORTED_LIFTS.items() for grip in lift.grips]


@pytest.mark.parametrize(("slug", "grip"), GRIPS)
def test_a_planted_hand_tilts_but_hardly_accelerates(slug: str, grip: str) -> None:
    tilts, accelerations, along = [], [], []
    for seed in range(12):
        rng = np.random.default_rng([seed, 4])
        x, active = simulate_supported_set(slug, Lifter.random(rng), rng, quiet=True, grip=grip)
        tilts.append(tilt_range(x[active]))
        accelerations.append(np.sqrt((x[active, :3] ** 2).sum(axis=1).mean()))
        along.append(x[active, 6].mean())
    assert 5 < np.median(tilts) < 40
    assert np.median(accelerations) < 0.06  # g
    # The hand is below the elbow on a floor and above it on a bar.
    assert (np.array(along) < 0).all() if slug == "pull-up" else (np.array(along) > 0).all()


def test_grips_turn_the_wrist_the_right_way() -> None:
    """At the top of a pull-up the elbow is in front. So gravity leans to the back of an overhand wrist's face
    and out of the front of an underhand one, and a neutral wrist sits in between."""

    def lean(grip: str) -> np.ndarray:
        found = []
        for seed in range(30):
            rng = np.random.default_rng([seed, 8])
            x, active = simulate_supported_set("pull-up", Lifter.random(rng), rng, 6, True, grip, depth=(1, 1.001))
            gravity = x[active, 6:]
            bent = np.argsort(np.linalg.norm(gravity - gravity[:10].mean(axis=0), axis=1))[-len(gravity) // 5 :]
            found.append(gravity[bent].mean(axis=0) - gravity[:10].mean(axis=0))
        return np.mean(found, axis=0)

    overhand, underhand, neutral = lean("overhand-narrow"), lean("chin-up"), lean("neutral")
    assert overhand[2] > 0.05 > -0.05 > underhand[2]
    assert abs(neutral[1]) > abs(neutral[2])


@pytest.mark.parametrize("name", HOLDS)
def test_holds_stay_put(name: str) -> None:
    rng = np.random.default_rng(21)
    middles = [simulate_null(name, Lifter.random(rng), rng, seconds=20)[400:600] for _ in range(20)]
    assert np.median([tilt_range(x) for x in middles]) < 7
    assert np.median([np.abs(x[:, 3:6]).mean() for x in middles]) < 0.12  # rad/s


# MARK: Augmentation


def test_rotation_turns_all_three_sensors_together() -> None:
    x = torch.randn(4, 9, 30)
    rotation = rotation_matrices(torch.randn(4, 3))
    np.testing.assert_allclose(rotation @ rotation.transpose(1, 2), np.tile(np.eye(3), (4, 1, 1)), atol=1e-5)
    turned = rotate_channels(x, rotation)
    for sensor in range(3):
        rows = slice(3 * sensor, 3 * sensor + 3)
        np.testing.assert_allclose(turned[:, rows], rotation @ x[:, rows], atol=1e-5)


def test_tempo_warp_scales_motion_but_not_gravity() -> None:
    x = torch.ones(2, 9, CONTEXT)
    x[:, 0] = torch.arange(CONTEXT)
    warped = tempo_warp(x, torch.tensor([1.0, 1.25]))
    np.testing.assert_allclose(warped[0], x[0, :, MARGIN : MARGIN + WINDOW], atol=1e-4)
    np.testing.assert_allclose(warped[1, 1], 1.25**2, atol=1e-5)
    np.testing.assert_allclose(warped[1, 4], 1.25, atol=1e-5)
    np.testing.assert_allclose(warped[1, 8], 1, atol=1e-5)
    np.testing.assert_allclose(np.diff(warped[1, 0]), 1.25**3, atol=1e-3)  # slope of time, then the scale
    assert AugmentConfig().tempo[1] < MAX_TEMPO


def test_augment_returns_finite_model_input(simulated: WindowSet) -> None:
    out = augment(torch.from_numpy(simulated.x[:64]))
    assert out.shape == (64, 9, WINDOW) and out.isfinite().all()


# MARK: Model and training


def test_forward_pass_matches_the_contract() -> None:
    out = ExerciseEncoder().eval()(torch.randn(5, 9, WINDOW))
    assert out.class_logits.shape == (5, NUM_CLASSES)
    assert out.embedding.shape == (5, EMBEDDING_DIM)
    assert out.active_prob.shape == (5, 1)
    np.testing.assert_allclose(out.embedding.detach().norm(dim=1), 1, atol=1e-5)
    assert ((out.active_prob >= 0) & (out.active_prob <= 1)).all()


def test_losses_ignore_unknown_exercises() -> None:
    y = torch.tensor([1, 1, 2, 2, NULL_INDEX, UNKNOWN_EXERCISE])
    active = torch.tensor([1.0, 1, 1, 1, 0, 1])
    embedding = torch.nn.functional.normalize(torch.randn(6, EMBEDDING_DIM), dim=1)
    logits, activity = torch.randn(6, NUM_CLASSES), torch.randn(6, 1)
    _, before = multitask_loss((logits, embedding, activity), y, active)
    logits[5], embedding[5] = 99, embedding[0]
    _, after = multitask_loss((logits, embedding, activity), y, active)
    assert before["class"] == after["class"] and before["contrastive"] == after["contrastive"]


def test_contrastive_loss_prefers_tight_classes() -> None:
    y = torch.tensor([1, 1, 2, 2])
    basis = torch.eye(EMBEDDING_DIM)
    assert supervised_contrastive_loss(basis[[0, 0, 1, 1]], y) < supervised_contrastive_loss(basis[[0, 1, 0, 1]], y)
    assert supervised_contrastive_loss(basis[:2], torch.tensor([NULL_INDEX, NULL_INDEX])) == 0


def test_sampling_gives_every_exercise_its_share(simulated: WindowSet) -> None:
    weights = sampling_weights(simulated)
    shares = [weights[simulated.y == c].sum() / CLASS_WEIGHT.get(c, 1) for c in range(1, NUM_CLASSES)]
    assert weights.sum() == pytest.approx(1)
    np.testing.assert_allclose(shares, shares[0])
    assert set(CLASS_WEIGHT) == {index_of(s) for s in ("push-up", "pull-up", "tricep-dip")}


def test_short_training_run_learns(simulated: WindowSet) -> None:
    splits = Splits(*split_by_group(simulated, (0.5, 0.25, 0.25)))
    model, results = train(splits, steps=60, batch=128, device="cpu", evaluations=2)
    assert results["synthetic"]["lift_window_top3"] > 0.3  # chance is under 0.1
    assert score(predict(model, splits.test), splits.test)["sets"] > 0


# MARK: Core ML


@pytest.fixture(scope="module")
def shipped():
    import coremltools as ct

    assert SHIPPED_MODEL.exists(), "run `uv run python -m kinetix_ml.export_coreml` first"
    return ct.models.MLModel(str(SHIPPED_MODEL))


def test_shipped_labels_match_the_catalog() -> None:
    labels = json.loads(SHIPPED_LABELS.read_text())
    assert labels == list(CLASS_LABELS)
    assert labels[0] == "null"
    assert set(labels[1:]) <= auto_detected_ids()


def test_shipped_model_matches_the_contract(shipped) -> None:
    export_coreml.verify_interface(shipped)
    assert export_coreml.package_size(SHIPPED_MODEL) <= 3.5e6


@needs_core_ml
def test_converted_model_agrees_with_pytorch(simulated: WindowSet) -> None:
    torch.manual_seed(0)
    model = ExerciseEncoder().eval()
    differences = export_coreml.parity(model, export_coreml.convert(model), simulated.model_input[::40])
    assert max(differences.values()) < export_coreml.TOLERANCE


@needs_core_ml
@pytest.mark.skipif(not DEFAULT_CHECKPOINT.exists(), reason="the checkpoint is not in the repository")
def test_shipped_model_agrees_with_its_checkpoint(shipped, simulated: WindowSet) -> None:
    model, _ = load_checkpoint(DEFAULT_CHECKPOINT)
    differences = export_coreml.parity(model, shipped, simulated.model_input[::10])
    assert max(differences.values()) < export_coreml.TOLERANCE


@needs_core_ml
def test_shipped_model_recognises_simulated_lifts(shipped, simulated: WindowSet) -> None:
    windows = simulated.take(np.arange(0, len(simulated), 5))
    outputs = [shipped.predict({"imu_window": w[None]}) for w in windows.model_input]
    norms = [np.linalg.norm(o["embedding"]) for o in outputs]
    np.testing.assert_allclose(norms, 1, atol=5e-3)
    lifting = windows.active == 1
    active = np.array([o["active_prob"][0, 0] for o in outputs])
    assert ((active >= 0.5) == lifting).mean() > 0.9
    top3 = np.array([np.argsort(-o["class_logits"][0])[:3] for o in outputs])
    assert (top3[lifting] == windows.y[lifting][:, None]).any(axis=1).mean() > 0.9


# MARK: Hand on the floor or a bar


def test_benchmark_signals_are_consistent() -> None:
    """The benchmark is written apart from the simulator, so it has to get the physics right on its own."""
    for name, case in benchmark.CASES.items():
        x = benchmark.simulate_case(case, np.random.default_rng(1), seconds=12)
        gyro, gravity = x[:, 3:6], x[:, 6:]
        np.testing.assert_allclose(np.linalg.norm(gravity, axis=1), 1, atol=0.01)
        assert (np.sign(gravity[:, 0]) == case.hand).all(), name
        # Turning gravity by the gyro for a whole rep's worth of samples lands where gravity went.
        predicted = gravity[0]
        for rate in gyro[:75]:
            predicted = Rotation.from_rotvec(-rate / SAMPLE_RATE).apply(predicted)
        np.testing.assert_allclose(predicted, gravity[75], atol=0.06)
        assert np.sqrt((x[:, :3] ** 2).sum(axis=1).mean()) < 0.08, name  # g


def run_shipped(shipped, windows: WindowSet) -> tuple[np.ndarray, np.ndarray]:
    outputs = [shipped.predict({"imu_window": w[None]}) for w in windows.model_input]
    return np.stack([o["class_logits"][0] for o in outputs]), np.array([o["active_prob"][0, 0] for o in outputs])


REPS = [name for name, case in benchmark.CASES.items() if case.exercise != "null"]
STILL = [name for name, case in benchmark.CASES.items() if case.exercise == "null" and "swaying" not in name]
# In these the wrist moves as it does in another lift, so only finding the set is tested, not naming it.
AMBIGUOUS = ("push-up / handles", "tricep-dip / parallel bars")


@needs_core_ml
@pytest.mark.parametrize("name", REPS)
def test_shipped_model_finds_small_reps_over_a_planted_hand(shipped, name: str) -> None:
    windows = benchmark.case_windows(name, sets=12, seed=7)
    result = benchmark.score_case(windows, *run_shipped(shipped, windows))
    assert result["active_prob_mean"] > 0.85
    assert result["opened"] == 1
    if name not in AMBIGUOUS:
        assert result["set_top1"] >= 0.75


@needs_core_ml
@pytest.mark.parametrize("name", STILL)
def test_shipped_model_calls_a_static_hold_null(shipped, name: str) -> None:
    windows = benchmark.case_windows(name, sets=12, seed=7)
    logits, active = run_shipped(shipped, windows)
    assert active.mean() < 0.1
    assert (active < 0.5).all()
    assert (logits.argmax(axis=1) == NULL_INDEX).mean() > 0.98


@needs_core_ml
def test_shipped_model_mostly_ignores_a_swaying_hang(shipped) -> None:
    """Swaying up to 6 degrees tilts the forearm as far as the smallest pull-ups, so a few windows may slip."""
    windows = benchmark.case_windows("null / dead hang, swaying", sets=20, seed=7)
    _, active = run_shipped(shipped, windows)
    assert (active < 0.5).mean() > 0.9


@needs_core_ml
@pytest.mark.parametrize("name", ["typing", "checking-watch", "walking", "shaking-out"])
def test_shipped_model_calls_busy_hands_null(shipped, name: str) -> None:
    rng = np.random.default_rng(77)
    recordings = [
        Recording.uniform(simulate_null(name, Lifter.random(rng), rng, 12), NULL_INDEX, False, "a", "synthetic")
        for _ in range(8)
    ]
    _, active = run_shipped(shipped, build_windows(recordings))
    assert (active < 0.5).mean() > 0.9
