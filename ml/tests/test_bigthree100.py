"""BigThree100, which is for private use only: who is in which split, which wrist it is, where the reps are, and that nobody
gets it without asking. Test people are only counted, never looked at."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from kinetix_ml import bigthree100 as b
from kinetix_ml import real_datasets as real
from kinetix_ml.labels import ML_ROOT, NULL_INDEX, UNKNOWN_EXERCISE, index_of

sys.path.insert(0, str(ML_ROOT / "hillclimb"))

needs_recordings = pytest.mark.skipif(not b.CACHE.exists(), reason="BigThree100 is private and not on this machine")
GRAVITY = 9.80665


# MARK: Terms


def test_nobody_gets_it_without_asking(tmp_path):
    for split in ("train", "val", "test", None):
        with pytest.raises(real.DatasetTermsError, match="commercial"):
            real.load_bigthree100(tmp_path, split)
        with pytest.raises(real.DatasetTermsError, match="commercial"):
            real.load_bigthree100(tmp_path, split, allow_noncommercial=False)
    assert not real.LIFTING_AUDIT["bigthree100"]["used"] and "private" in str(b.FOLDER)


@needs_recordings
def test_no_other_loader_brings_it_along(monkeypatch):
    def never(*_, **__):
        raise AssertionError("a loader for everybody opened BigThree100")

    monkeypatch.setattr(b, "load_sets", never)
    assert {r.source for r in real.load_all_lifting(ML_ROOT / "data/public", "val")} <= {"applewatch-gym"}


@needs_recordings
def test_it_comes_when_asked_for():
    found = real.load_bigthree100(ML_ROOT / "data/public", "val", allow_noncommercial=True)
    assert {r.source for r in found} == {"bigthree100"} and len({r.group for r in found}) == 18
    assert {b.split_of(int(r.group.split("-")[1])) for r in found} == {"val"}


# MARK: People


def test_everybody_is_in_one_split():
    parts = {split: {p for p in b.PEOPLE if b.split_of(p) == split} for split in b.SPLIT_SIZES}
    assert {k: len(v) for k, v in parts.items()} == {"train": 65, "val": 18, "test": 18}
    assert set.union(*parts.values()) == set(range(1, 102)) and sum(map(len, parts.values())) == 101
    # Written down, so that nobody can move a person by touching the code that draws them.
    assert parts["val"] == {13, 15, 27, 33, 39, 41, 46, 47, 50, 52, 59, 62, 74, 86, 94, 97, 98, 100}
    assert parts["test"] == {8, 30, 32, 34, 42, 49, 55, 57, 60, 64, 70, 77, 78, 79, 80, 90, 91, 96}


@needs_recordings
def test_no_person_is_in_two_splits_on_disk():
    people = {split: {s.person for s in b.load_sets(split)} for split in b.SPLIT_SIZES}
    assert not (people["train"] & people["val"] or people["train"] & people["test"] or people["val"] & people["test"])
    assert {k: len(v) for k, v in people.items()} == {"train": 62, "val": 18, "test": 18}  # three were never recorded


@needs_recordings
def test_training_never_sees_the_others():
    import phasee_corpus
    import train_phaseg

    assert train_phaseg.SOURCE == train_phaseg.b2.SOURCES[-1]
    with pytest.raises(ValueError, match="streams"):
        train_phaseg.load("val", "cpu")
    path = phasee_corpus.path_of(train_phaseg.SOURCE, "train")
    if path.exists():
        with np.load(path) as f:
            assert {b.split_of(int(g.split("-")[1])) for g in f["group"].tolist()} == {"train"}


# MARK: Wrist


def raw(channels: np.ndarray, rate: float = b.NATIVE_RATE) -> np.ndarray:
    """What a right wrist with the crown to the elbow writes down for `[T, 9]` on the canonical one."""
    seconds = 17 + np.arange(len(channels)) / rate
    x = channels / b.CANONICAL
    return np.concatenate([seconds[:, None], x[:, 3:6], x[:, 6:9], x[:, 0:3], np.tile([1.0, 0, 0, 0], (len(x), 1))], axis=1)


def lift(reps=8, seconds=3.0, way=0.5, lead=2.0, tail=2.0, rate=b.NATIVE_RATE, up_first=False, rest=0.6):
    """`[T, 9]` a hand that goes `way` metres down and up again, resting at the top, with the forearm rocking along."""
    n = int((lead + reps * (seconds + rest) + tail) * rate)
    t = np.arange(n) / rate - lead
    within = np.clip(t % (seconds + rest), 0, seconds) / seconds
    s = np.where((t >= 0) & (t < reps * (seconds + rest)), 0.5 - 0.5 * np.cos(2 * np.pi * within), 0)
    s = gaussian_filter1d(s, 0.05 * rate)
    z = way * s * (1 if up_first else -1)
    angle = 0.3 * s
    gravity = np.stack([np.cos(angle), 0 * t, -np.sin(angle)], axis=1)
    upwards = np.gradient(np.gradient(z, 1 / rate), 1 / rate) / GRAVITY
    gyro = np.stack([0 * t, -np.gradient(angle, 1 / rate), 0 * t], axis=1)
    # Free fall takes gravity away, so acceleration upwards adds to it.
    return np.concatenate([upwards[:, None] * gravity, gyro, gravity], axis=1)


def test_right_wrist_is_mirrored_onto_the_left():
    # An arm that hangs from a right wrist reads -1 g towards the crown, which sits at the elbow.
    table = np.zeros((400, 14))
    table[:, 0], table[:, 4], table[:, 5], table[:, 6] = np.arange(400) / 100, -0.96, 0.28, 0
    table[:, 1:4], table[:, 7:10] = (0.1, 0.2, 0.3), (0.01, 0.02, 0.03)
    x = b.to_channels(table)
    assert x.shape == (200, 9) and x.dtype == np.float32
    np.testing.assert_allclose(x[100], [-0.01, 0.02, 0.03, 0.1, -0.2, -0.3, 0.96, 0.28, 0], atol=1e-3)
    # The same signs as everywhere else for a watch on that arm.
    accel, gyro = real.to_canonical(-table[:, 7:10] * GRAVITY, table[:, 1:4], real.RIGHT, y_to_thumb=False)
    np.testing.assert_allclose(accel[0] / [1, 1, 1], x[100, :3], atol=1e-3)
    np.testing.assert_allclose(gyro[0], x[100, 3:6], atol=1e-3)


def test_mirrored_gyro_still_turns_gravity_the_right_way():
    import verify_axes

    x = b.to_channels(raw(lift(seconds=4.0)))
    np.testing.assert_allclose(np.linalg.norm(x[:, 6:9], axis=1), 1, atol=1e-6)
    still = np.concatenate([np.zeros((len(x), 3)), x[:, 3:9]], axis=1)
    assert verify_axes.physics(still)[1] == pytest.approx(1, abs=0.05)


def test_a_hole_leaves_the_longer_side():
    table = raw(lift())
    table[500:, 0] += 0.4
    assert len(b.to_channels(table)) == pytest.approx((len(table) - 500) / 2, abs=2)


def test_rows_glued_to_the_header_are_left_out(tmp_path):
    row = ",".join(["1733390505843123456", *["0.5"] * 14])
    (tmp_path / "a.csv").write_text(b.COLUMNS + row + "\n" + "\n".join(row.replace("0.5", f"{i}.5", 1) for i in range(1, 6)) + "\n17,3")
    assert b.read_raw(tmp_path / "a.csv")[:, 0].tolist() == [1.5, 2.5, 3.5, 4.5, 5.5]
    (tmp_path / "b.csv").write_text("time,x,y\n1,2,3\n")
    with pytest.raises(ValueError, match="other columns"):
        b.read_raw(tmp_path / "b.csv")


# MARK: Reps


@pytest.mark.parametrize("up_first", [False, True])
@pytest.mark.parametrize("reps", [3, 8, 20])
def test_envelope_goes_from_the_first_rep_to_the_last(reps, up_first):
    x = b.to_channels(raw(lift(reps, up_first=up_first)))
    found = b.set_envelope(x, reps, from_the_top=not up_first)
    assert found.count == reps and len(found.marks) == reps
    assert found.start / 50 == pytest.approx(2.0, abs=0.5) and found.end / 50 == pytest.approx(2.0 + reps * 3.6 - 0.6, abs=0.6)


def test_taking_the_bar_is_not_a_rep():
    # Out of the rack: up by 15 cm, wait, then six squats of half a metre, and back.
    x = lift(6, lead=5, tail=5)
    t = np.arange(len(x)) / b.NATIVE_RATE
    z = 0.15 * (1 / (1 + np.exp(-(t - 1.5) * 6)) - 1 / (1 + np.exp(-(t - t[-1] + 1.5) * 6)))
    x[:, 0:3] += (np.gradient(np.gradient(z, 0.01), 0.01) / GRAVITY)[:, None] * x[:, 6:9]
    found = b.set_envelope(b.to_channels(raw(x)), 6)
    assert found.count == 6 and found.start / 50 == pytest.approx(5, abs=0.6)


def test_no_reps_no_envelope():
    assert b.set_envelope(b.to_channels(raw(lift(0, lead=10))), 5) is None


# MARK: What is on disk


@needs_recordings
def test_what_was_left_out_is_written_down():
    import json

    with np.load(b.CACHE) as f:
        left_out = json.loads(str(f["left_out"]))
    assert left_out == {"labelled, but never recorded": 40, "without any label": 2, "shorter than four seconds": 1}
    assert len(b.load_sets(None)) == 1169


@needs_recordings
def test_labels_and_signal_agree():
    sets = b.load_sets("train")
    assert np.mean([s.count == s.reps for s in sets]) > 0.96
    for s in sets:
        assert 0 <= s.start < s.end <= len(s.channels) and 99 < s.rate < 101
        assert np.isfinite(s.channels).all() and s.channels.dtype == np.float32
        assert s.slug == {"BP": "barbell-bench-press", "SQ": "barbell-back-squat"}.get(s.lift, b.DEADLIFTS.get(s.classification))
        assert s.total_kg == s.weight_kg + 7 and 1 <= s.rpe <= 10
        # A bar hangs from the arms in a deadlift and lies above them on a bench.
        along = s.channels[s.start : s.end, 6].mean()
        assert along > 0 if s.lift == "DL" else along < 0, s.name


@needs_recordings
def test_seconds_around_the_set_are_never_called_lifting():
    sets = b.load_sets("train")[:60]
    for s, r in zip(sets, b.recordings(sets), strict=True):
        assert not r.active[: s.start].any() and not r.active[s.end :].any() and r.active[s.start : s.end].all()
        assert (r.label[~r.active] == NULL_INDEX).all()
        assert (r.label[r.active] == (index_of(s.slug) if s.slug else UNKNOWN_EXERCISE)).all()


@needs_recordings
def test_streams_ignore_everything_but_the_set():
    import phaseg_streams

    sets = b.load_sets("val")[:6]
    for items in (phaseg_streams.bare(sets), phaseg_streams.in_a_gym(sets)):
        for s, item in zip(sets, items, strict=True):
            covered = sum(y - x for x, y in item.ignore) + item.sets[0]["end"] - item.sets[0]["start"]
            assert covered == pytest.approx(len(item.channels) / 50) and np.isfinite(item.channels).all()
            assert item.sets[0]["slug"] == s.slug and item.sets[0]["reps"] == s.sure_reps
            at = round(item.sets[0]["start"] * 50)
            np.testing.assert_array_equal(item.channels[at : at + s.end - s.start], s.channels[s.start : s.end])


# MARK: Training


def test_draws_go_where_they_should(monkeypatch):
    import train_phaseg as g

    n = 4000
    rng = np.random.default_rng(0)
    source = np.where(np.arange(n) < 1000, g.b2.SOURCES.index(g.SOURCE), 0)
    label = np.where(source == 0, rng.choice([NULL_INDEX, g.BENCH, g.INCLINE, g.CURL], n), rng.choice([g.BENCH, g.SQUAT, g.DEADLIFT, g.ROMANIAN], n))

    class Fake:
        def __init__(self):
            self.source, self.y, self.recording, self.group = source, label, np.arange(n) // 40, np.array(["x"] * 100)

        def __len__(self):
            return n

    corpus = Fake()
    monkeypatch.setattr(g, "_drawing_weights", lambda c, args, emphasis: np.where(source == 0, 1.0, 0.0) / (source == 0).sum())
    weights = g.drawing_weights(corpus, argparse.Namespace(barbells=1.0))
    assert weights.sum() == pytest.approx(1)
    mine = source != 0
    share = {c: weights[mine & (label == c)].sum() for c in (g.BENCH, g.SQUAT, g.DEADLIFT, g.ROMANIAN)}
    assert share == {c: pytest.approx(g.SHARES[c] / 100, rel=0.02) for c in share}
    # An inclined press is drawn more often than a simulated flat one, because all real ones here are flat.
    assert weights[~mine & (label == g.INCLINE)].mean() == pytest.approx(g.INCLINED * weights[~mine & (label == g.BENCH)].mean())
    assert "NON-COMMERCIAL" in g.TERMS and Path(b.FOLDER).name in g.TERMS


# MARK: Effort


def effort_row(rir, rpe, failure=False, **more):
    return {"lift": "SQ", "rpe": rpe, "rir": rir, "rirWithName": rir, "rirWithNameConfidence": 0.6, "reachedFailure": failure, "reachedFailureWithName": failure, **more}


def test_effort_is_judged_as_far_as_the_watch_can_say():
    import phaseg_effort

    rows = [effort_row(6.0, 2.0), effort_row(6.0, 4.0), effort_row(3.0, 7.0), effort_row(2.5, 9.0), effort_row(1.0, 9.5), effort_row(5.0, 3.0, failure=True)]
    found = phaseg_effort.judge(rows)
    # An easy set is "6 or more", so 8 reps left against 6 is no mistake.
    assert found["MAE"] == pytest.approx((0 + 0 + 0 + 1.5 + 0.5 + 1.0) / 6) and found["MAE raw"] == pytest.approx((2 + 0 + 0 + 1.5 + 0.5 + 2) / 6)
    assert (found["RPE 9+"], found["RPE 9+ found"], found["RPE 6-"], found["RPE 6- called failure"]) == (2, 1, 3, 1)
    assert found["rho"] > 0.7 and found["constant"] > found["MAE"]
    # Somebody whose set could not be measured is left out and not guessed.
    assert phaseg_effort.judge([*rows, effort_row(None, 9.0)])["sets"] == 6
    assert "exercise known" in phaseg_effort.table({"SQ, exercise known": found})
