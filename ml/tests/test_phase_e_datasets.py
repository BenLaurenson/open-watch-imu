"""Real lifting data: Apple Watch Gym, and the datasets that must stay out. Everything runs without downloads, apart
from the tests marked `needs_recordings`. Nothing here opens MM-Fit."""

import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from kinetix_ml import real_datasets as real
from kinetix_ml.datasets import STANDARD_GRAVITY, WINDOW, build_windows
from kinetix_ml.labels import CLASS_LABELS, ML_ROOT, NULL_INDEX, UNKNOWN_EXERCISE, WATCH_RESOURCES

sys.path.insert(0, str(ML_ROOT / "hillclimb"))

import corpus  # noqa: E402
import verify_axes  # noqa: E402

PUBLIC = ML_ROOT / "data/public"
FOLDER = PUBLIC / "applewatch_gym"
needs_recordings = pytest.mark.skipif(
    not (FOLDER / real.APPLEWATCH_CACHE).exists(), reason=f"{real.APPLEWATCH_DOWNLOAD} not converted to {FOLDER}"
)

LEVER = 0.25  # metres from the elbow to the watch


def curls(reps, seconds=4.0, depth=2.2, lead=12.0, tail=8.0, rate=100.0, seed=0):
    """`[T, 9]` in the canonical frame, and quaternions: an elbow that bends, with a watch on the end of the forearm."""
    t = np.arange(int((lead + reps * seconds + tail) * rate)) / rate
    phase = np.clip((t - lead) / seconds, 0, reps)
    angle = 1.4 - depth * (1 - np.cos(2 * np.pi * phase)) / 2
    drift = np.random.default_rng(seed).normal(size=(int(t[-1]) + 3))
    angle = gaussian_filter1d(angle + 0.02 * np.interp(t, np.arange(len(drift)), drift), rate / 5, mode="nearest")
    speed = np.gradient(angle, 1 / rate)
    zero = np.zeros_like(t)
    gravity = np.stack([np.sin(angle), zero, -np.cos(angle)], axis=1)
    accel = np.stack([speed**2 * LEVER, zero, np.gradient(speed, 1 / rate) * LEVER], axis=1) / STANDARD_GRAVITY
    quaternion = np.stack([np.cos(angle / 2), zero, np.sin(angle / 2), zero], axis=1)
    return np.concatenate([accel, np.stack([zero, speed, zero], axis=1), gravity], axis=1), quaternion


def sensor_logger(channels, quaternion, android=False, blank=30):
    """What the Sensor Logger app exports, with the rows before the sensor starts."""
    scale = -STANDARD_GRAVITY if android else 1.0
    columns = [*real._APPLEWATCH_COLUMNS, "weight", "set", "reps", "activity", "activityEncoded"]
    lines = [",".join(columns)]
    lines += [f"{i / 100:.2f}" + "," * 13 + ",7.5,1.0,10.0,IDBC,3" for i in range(blank)]
    values = np.concatenate([channels[:, 3:6], channels[:, 6:9] * scale, channels[:, :3] * scale, quaternion], axis=1)
    for i, row in enumerate(values):
        lines.append(f"{(blank + i) / 100:.2f}," + ",".join(f"{v:.7f}" for v in row) + ",7.5,1.0,10.0,IDBC,3")
    return ("\n".join(lines) + "\n").encode()


def archive(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, raw in files.items():
            z.writestr(f"Whales1and2_Raw_Labelled/{name}", raw)


@pytest.fixture(scope="module")
def public(tmp_path_factory):
    root = tmp_path_factory.mktemp("public")
    folder = root / "applewatch_gym"
    folder.mkdir()
    idle = curls(8, depth=0.35)
    archive(
        folder / "raw.zip",
        {
            "011224_IDBC_W7_5_S1_R8-2024-12-01_08-07-17.csv": sensor_logger(*curls(8)),
            "011224_IDBC_W7_5_S2_8-2024-12-01_08-11-04.csv": sensor_logger(*curls(8), android=True),
            "011224_IDBC_W7_5_S3_R10-2024-12-01_08-15-04.csv": sensor_logger(*curls(8)),  # the label is two reps off
            "011224_IDBC_W7_5_S4_R20-2024-12-01_08-19-04.csv": sensor_logger(*curls(8)),  # and here it means nothing
            "011224_IDBC_W7_5_S5_R8-2024-12-01_08-23-04.csv": sensor_logger(*idle),  # the other arm did the work
            "011224_SACLR_W4_5_S1_R8-2024-12-01_08-27-04.csv": sensor_logger(*curls(8)),
        },
    )
    return root


# MARK: Classes and splits


def test_classes_are_the_ones_the_watch_app_ships():
    shipped = json.loads((WATCH_RESOURCES / "class_labels.json").read_text())
    assert tuple(shipped) == CLASS_LABELS
    slugs = {slug for _, slug in real.APPLEWATCH_EXERCISES.values() if slug}
    assert slugs <= set(shipped[1:]) and len(slugs) == 8
    assert {shipped.index(s) for s in slugs} == {2, 8, 9, 12, 13, 16, 20, 23}


def test_the_only_person_is_in_one_split(public):
    by_split = {s: real.load_applewatch_gym(public, s) for s in real.SPLITS}
    assert not by_split["train"] and not by_split["test"] and by_split["val"]
    assert {r.group for r in by_split["val"]} == set(real.SOLO_SPLITS) == {"applewatch-gym-1"}
    assert real.split_of("applewatch-gym-1") == "val"
    # The people of the older datasets stay where they were, and nobody is in two datasets.
    assert not set(real.SOLO_SPLITS) & {f"{d}-{p}" for d, people in real.PEOPLE.items() for p in people}
    assert real.load_all_lifting(public) == []  # training never gets the held-out person by default
    assert len(real.load_all_lifting(public, None)) == len(by_split["val"])
    with pytest.raises(ValueError, match="split must be"):
        real.load_applewatch_gym(public, "all")
    assert real.load_applewatch_gym(public / "nothing", None) == []


def test_lifting_never_counts_as_everyday_life(public):
    # The openreal streams call every event in these sessions a false alarm.
    assert real.extra_real_sessions(public) == [] and real.load_all_extra_real(public, None) == []


# MARK: Conversion


def test_both_exports_end_up_in_the_canonical_frame():
    truth, quaternion = curls(8)
    apple, unit, facing = real.applewatch_channels(sensor_logger(truth, quaternion))
    android, android_unit, android_facing = real.applewatch_channels(sensor_logger(truth, quaternion, android=True))
    assert unit == pytest.approx(1, abs=1e-3) and facing == pytest.approx(-1, abs=1e-3)
    assert android_unit == pytest.approx(STANDARD_GRAVITY, abs=1e-2) and android_facing == pytest.approx(1, abs=1e-3)
    np.testing.assert_allclose(apple, android, atol=1e-5)

    assert apple.dtype == np.float32 and apple.shape == ((len(truth) - 300 + 1) // 2, 9) and np.isfinite(apple).all()
    np.testing.assert_allclose(np.linalg.norm(apple[:, 6:9], axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(apple, truth[150:-150:2], atol=0.01)
    assert apple[:200, 6].mean() > 0.95  # the arm hangs, and X points to the hand


def test_sampling_down_does_not_fold_vibration_into_the_signal():
    truth, quaternion = curls(8)
    shaken = truth.copy()
    shaken[:, 0] += 0.5 * np.sin(2 * np.pi * 40 * np.arange(len(truth)) / 100)  # would come back as 10 Hz
    clean, noisy = (real.applewatch_channels(sensor_logger(x, quaternion))[0] for x in (truth, shaken))
    assert np.abs(noisy[50:-50, 0] - clean[50:-50, 0]).max() < 0.01


def test_an_unknown_export_is_refused():
    channels, quaternion = curls(5)
    with pytest.raises(real.DatasetSignalError, match="no known export"):
        real.applewatch_channels(sensor_logger(channels * 2, quaternion))
    sideways = np.roll(quaternion, 1, axis=1)
    with pytest.raises(real.DatasetSignalError, match="no known export"):
        real.applewatch_channels(sensor_logger(channels, sideways))


# MARK: Finding the set


@pytest.mark.parametrize("reps", [5, 8, 15])
def test_reps_are_found_without_the_label(reps):
    gravity = curls(reps, rate=50.0)[0][:, 6:9]
    found = real.find_reps(gravity)
    assert found.count == reps
    assert found.start / 50 == pytest.approx(12, abs=2.5) and found.end / 50 == pytest.approx(12 + reps * 4, abs=2.5)


def test_stillness_and_noise_are_no_set():
    still = np.tile([0.9, 0.3, -0.3], (3000, 1))
    assert real.find_reps(still) is None
    assert real.find_reps(still + np.random.default_rng(0).normal(0, 0.003, (3000, 3))) is None
    assert real.find_reps(still[:20]) is None


def test_the_first_set_counts_when_somebody_forgot_to_stop_the_watch():
    first, second = curls(8, rate=50.0)[0], curls(10, seconds=3.0, depth=1.2, rate=50.0, seed=1)[0]
    found = real.find_reps(np.concatenate([first, second])[:, 6:9])
    assert found.count == 8 and found.end < len(first)


def test_names():
    assert real._applewatch_name("011224_APULL_W63_5_S2_R12-2024-12-01_07-41-19.csv") == ("APULL", 12)
    assert real._applewatch_name("291124_DLR_W4_S2_12-2024-11-29_15-40-18.csv") == ("DLR", 12)
    with pytest.raises(ValueError, match="not named like"):
        real._applewatch_name("readme.csv")


def test_labels_are_believed_only_when_the_signal_agrees(public):
    found = real.applewatch_gym_sessions(public / "applewatch_gym")
    sessions = {re.search(r"_S(\d)_", s.name)[1] + s.name.split("_")[1]: s for s in found}
    curl = CLASS_LABELS.index("dumbbell-bicep-curl")

    def sets(key):
        return [span[2:] for span in sessions[key].spans if span[3] is not None]

    assert [sets(k) for k in ("1IDBC", "2IDBC", "3IDBC")] == [[("Incline Dumbbell Bicep Curl", curl)]] * 3
    assert [sessions[k].reps for k in ("1IDBC", "2IDBC", "3IDBC")] == [8, 8, 0]
    assert sets("4IDBC") == [] and sets("5IDBC") == []
    assert sets("1SACLR") == [("Single Arm Cable Lateral Raise", UNKNOWN_EXERCISE)]
    for s in sessions.values():
        assert s.spans[0][0] == 0 and s.spans[-1][1] == len(s.channels)
        assert all(a[1] == b[0] for a, b in zip(s.spans, s.spans[1:], strict=False))


def test_loader_gives_only_the_sets(public):
    recordings = real.load_applewatch_gym(public, "val")
    assert len(recordings) == 4 and {r.source for r in recordings} == {"applewatch-gym"}
    for r in recordings:
        assert r.channels.shape[1] == 9 and len(r.channels) >= WINDOW and np.isfinite(r.channels).all()
        assert len(r.channels) < 50 * 42 and r.active.all() and r.label[0] != NULL_INDEX  # 32 s of the 50 s
    windows = build_windows(recordings)
    assert windows.model_input.shape[1:] == (9, WINDOW) and windows.active.all()


# MARK: Refused


def test_bigthree100_is_refused_for_its_terms(tmp_path):
    (tmp_path / "bigthree100").mkdir()
    with pytest.raises(real.DatasetTermsError, match="commercial"):
        real.load_bigthree100(tmp_path, "train")


def test_recgym_is_refused_because_gravity_is_gone(tmp_path):
    (tmp_path / "recgym").mkdir()
    with pytest.raises(real.DatasetSignalError, match="gravity"):
        real.load_recgym(tmp_path, "val")


def test_nothing_refused_lies_in_the_data_folder():
    refused = {name.replace("-", "_") for name, entry in real.LIFTING_AUDIT.items() if not entry["used"]}
    assert refused == {"bigthree100", "recgym", "biceps_fatigue", "soro_crossfit", "ulift"}
    assert not any((PUBLIC / name).exists() for name in refused)
    for entry in real.LIFTING_AUDIT.values():
        assert entry["url"].startswith("https://") and (entry["licence"] if entry["used"] else entry["why"])


# MARK: The checks themselves


def test_gravity_is_found_where_it_is_and_nowhere_else():
    x = curls(8, rate=50.0)[0][600:2200]
    explained, length = verify_axes.gravity_share(x[:, :3] + x[:, 6:9], x[:, 3:6])
    assert explained > 0.9 and length == pytest.approx(1, abs=0.03)
    # What RecGym looks like.
    explained, length = verify_axes.gravity_share(x[:, :3], x[:, 3:6])
    assert explained < 0.6 and length < 0.15
    # Swinging is no leak, but a tenth of gravity left in the acceleration is.
    assert verify_axes.gravity_left(x) < 0.03
    x[:, :3] += 0.1 * x[:, 6:9]
    assert verify_axes.gravity_left(x) == pytest.approx(0.1, abs=0.02)


def test_lever_tells_the_sign_of_acceleration():
    x = curls(8, rate=50.0)[0]
    assert verify_axes.lever(x) == pytest.approx(LEVER, abs=0.03)
    x[:, :3] *= -1
    assert verify_axes.lever(x) == pytest.approx(-LEVER, abs=0.03)


def test_wrong_wearing_and_wrong_gyro_fail_the_checks():
    x = curls(8, rate=50.0)[0].astype(np.float32)
    x[:, 6:9] = [0.6, 0.6, -0.529]
    ruler = {"dumbbell-bicep-curl": [x]}
    worn = verify_axes.compare_with(ruler, {"dumbbell-bicep-curl": [x * np.tile([-1, 1, 1], 3)]})["mean_cosine_if_worn"]
    assert max(worn, key=worn.get) == "right wrist, crown to the elbow"

    turned = curls(8, rate=50.0)[0]
    assert verify_axes.gravity_turns({"a": [turned]})["a"]["slope"] == pytest.approx(1, abs=0.03)
    turned[:, 3:6] = np.degrees(-turned[:, 3:6])
    assert verify_axes.gravity_turns({"a": [turned]})["a"]["slope"] == pytest.approx(-1 / 57.3, abs=0.001)


# MARK: The real recordings


@pytest.fixture(scope="module")
def sessions():
    return real.applewatch_gym_sessions(FOLDER)


@needs_recordings
def test_real_recordings_are_canonical(sessions):
    assert str(real.applewatch_gym_table(FOLDER)["sha256"]) == real.APPLEWATCH_SHA256
    assert len(sessions) == 164 and {s.group for s in sessions} == {"applewatch-gym-1"}
    for s in sessions:
        assert s.channels.dtype == np.float32 and s.channels.shape[1] == 9 and np.isfinite(s.channels).all()
        np.testing.assert_allclose(np.linalg.norm(s.channels[:, 6:9], axis=1), 1, atol=1e-5)
        assert np.abs(s.channels[:, :3]).max() < 16 and np.abs(s.channels[:, 3:6]).max() < 35  # g and rad/s

    summary = verify_axes.lifting_summary(sessions)
    assert summary["sets"] == 149 and summary["sets_with_confirmed_reps"] == 117 and summary["confirmed_reps"] == 1320
    assert summary["sets_by_class"]["pull-up"] == 22 and summary["sets_by_class"]["seated-cable-row"] == 17


@needs_recordings
def test_real_gravity_points_where_the_lift_says(sessions):
    mean = {k: np.concatenate(v)[:, 6:9].mean(axis=0) for k, v in verify_axes.lifts(sessions).items()}
    # Hands overhead, so gravity runs from the hand to the elbow.
    for overhead in ("pull-up", "lat-pulldown", "dumbbell-shoulder-press", "barbell-incline-bench-press"):
        assert mean[overhead][0] < -0.9, overhead
    assert mean["seated-cable-row"][1] > 0.85  # thumbs up, little finger down
    assert mean["dumbbell-lateral-raise"][0] > 0.4 and mean["dumbbell-lateral-raise"][2] < -0.5  # watch face up
    assert mean["dumbbell-bicep-curl"][2] > 0.3  # palm up, watch face down
    assert mean["dumbbell-overhead-tricep-extension"][1] < -0.6


@needs_recordings
def test_the_three_android_exports_were_turned_around(sessions):
    table = real.applewatch_gym_table(FOLDER)
    android = table["names"][table["table"][:, 1] > 0].tolist()
    assert len(android) == 3 and np.allclose(table["table"][table["table"][:, 1] > 0, 0], STANDARD_GRAVITY, atol=0.01)
    for s in sessions:
        if any(Path(n).stem in s.name for n in android):
            assert verify_axes.lever(s.channels) > 0.1, s.name


@needs_recordings
def test_validation_stream_round_trip(sessions, tmp_path):
    items = verify_axes.validation_items(sessions)
    assert len(items) == 164 and verify_axes.validation_items(sessions, "train") == []
    corpus.write_stream(tmp_path / "val", items[:3])
    for (m, x), item in zip(corpus.read_items(tmp_path / "val"), items, strict=False):
        np.testing.assert_array_equal(x, item.channels)
        assert m["group"] == "applewatch-gym-1" and [s["slug"] for s in m["sets"]] == [s["slug"] for s in item.sets]
        # Every second is either in the set or ignored, so nothing around it can count as a false alarm.
        covered = sum(b - a for a, b in m["ignore"]) + sum(s["end"] - s["start"] for s in m["sets"])
        assert covered == pytest.approx(len(x) / 50)


@needs_recordings
def test_phase_e_report_passes_and_never_opens_mmfit(monkeypatch):
    def guard(prefix):
        assert "mmfit" not in str(prefix), "MM-Fit is the blind test"
        return corpus.read_items(prefix)

    def never(*_):
        raise AssertionError("MM-Fit is the blind test")

    monkeypatch.setattr(verify_axes, "read_items", guard)
    monkeypatch.setattr(verify_axes, "mmfit_parts", never)
    result = verify_axes.phase_e_report()
    assert result["mmfit"] == "not opened" and all(result["applewatch-gym"]["checks"].values())
    assert result["applewatch-gym"]["split_gravity_error_deg"]["p95"] < 3
    # What is on disk is what the code says today.
    assert json.loads(verify_axes.PHASE_E_REPORT.read_text())["audit"] == json.loads(json.dumps(real.LIFTING_AUDIT))
