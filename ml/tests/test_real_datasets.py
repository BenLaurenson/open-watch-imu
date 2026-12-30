"""Real datasets, replay streams and the hillclimb score. Everything runs without downloads, apart from the tests
marked `needs_streams`, which look at the real recordings once hillclimb/prepare_streams.py has built them."""

import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from kinetix_ml import real_datasets as real
from kinetix_ml.datasets import RECOFIT_EXERCISES, STANDARD_GRAVITY, WindowSet, split_by_group
from kinetix_ml.labels import CLASS_LABELS, ML_ROOT, NULL_INDEX, UNKNOWN_EXERCISE

sys.path.insert(0, str(ML_ROOT / "hillclimb"))

import corpus  # noqa: E402
import eval_e2e  # noqa: E402
import prepare_streams  # noqa: E402
import scoring  # noqa: E402
import strict_suite  # noqa: E402
import verify_axes  # noqa: E402

STREAMS = prepare_streams.STREAMS


def needs_streams(*names):
    there = all(corpus.exists(STREAMS / n) for n in names)
    return pytest.mark.skipif(not there, reason=f"{', '.join(names)} not built. Run hillclimb/prepare_streams.py")


# MARK: Splits


def test_every_person_has_one_split_in_the_right_shares():
    groups = [f"{d}-{p}" for d, people in real.PEOPLE.items() for p in people]
    assert len(groups) == 68
    for dataset, people in real.PEOPLE.items():
        found = [real.split_of(f"{dataset}-{p}") for p in people]
        for split, share in zip(real.SPLITS, real.SPLIT_SHARES, strict=True):
            assert found.count(split) / len(people) == pytest.approx(share, abs=0.06), (dataset, split)


def test_the_held_out_people_never_change():
    # Changing these people would make every earlier leaderboard entry a test on training data.
    assert {p for p in real.PEOPLE["realdisp"] if real.split_of(f"realdisp-{p}") == "test"} == {2, 9, 16}
    assert {p for p in real.PEOPLE["realdisp"] if real.split_of(f"realdisp-{p}") == "val"} == {7, 10, 15}
    assert {p for p in real.PEOPLE["wisdm"] if real.split_of(f"wisdm-{p}") == "test"} == {
        1605, 1607, 1614, 1615, 1629, 1631, 1633, 1639, 1641, 1650,
    }  # fmt: skip


def test_recofit_streams_hold_out_the_same_people_as_training():
    people = [f"recofit-{i}" for i in range(94)]
    rng = np.random.default_rng(1)
    member = np.concatenate([np.arange(94), rng.integers(0, 94, 400)])
    windows = WindowSet(
        x=np.zeros((len(member), 9, 1)),
        y=np.zeros(len(member)),
        active=np.zeros(len(member)),
        group=np.array(people)[member],
        source=np.full(len(member), "recofit"),
        set_id=np.arange(len(member)),
    )
    truth = [set(part.group) for part in split_by_group(windows, prepare_streams.RECOFIT_FRACTIONS, seed=0)]
    parts = prepare_streams.split_people(people, prepare_streams.RECOFIT_FRACTIONS)
    assert parts == truth
    assert not parts[0] & parts[2] and not parts[1] & parts[2] and len(set.union(*parts)) == 94


# Far too slow to turn gravity, so that a sensor lying still may report it.
CREEP = [0.001, 0.002, 0.003]

# MARK: WISDM


def wisdm_text(person, letters, up, sign_x, rows=1400, gyro=False):
    """What a Wear OS watch writes. `up` is where the desk activities feel "up" along Y."""
    lines = []
    for k, letter in enumerate(letters):
        t = 10**15 * (k + 1) + np.arange(rows) * 50_000_000
        if gyro:
            v = np.tile(CREEP, (rows, 1))
        elif letter in "AE":
            v = np.tile([sign_x * 0.95, -0.2, 0.1], (rows, 1)) * STANDARD_GRAVITY
        else:
            v = np.tile([0.05, up, 0.8], (rows, 1)) * STANDARD_GRAVITY
        lines += [f"{person},{letter},{a},{x:.6f},{y:.6f},{z:.6f};" for a, (x, y, z) in zip(t, v, strict=True)]
    return "\n".join(lines) + "\n"


@pytest.fixture
def wisdm_folder(tmp_path):
    folder = tmp_path / "wisdm"
    folder.mkdir()
    inner = io.BytesIO()
    people = {1600: (1, -0.5), 1601: (-1, -0.5), 1602: (-1, 0.5), 1603: (0.1, -0.5)}
    with zipfile.ZipFile(inner, "w") as z:
        for person, (x, up) in people.items():
            for sensor in ("accel", "gyro"):
                text = wisdm_text(person, "AEFQ", up, x, gyro=sensor == "gyro")
                z.writestr(f"wisdm-dataset/raw/watch/{sensor}/data_{person}_{sensor}_watch.txt", text)
    with zipfile.ZipFile(folder / "wisdm.zip", "w") as z:
        z.writestr("wisdm-dataset.zip", inner.getvalue())
    return folder


def test_wisdm_turns_every_way_of_wearing_the_watch_into_one_frame(wisdm_folder):
    sessions = real.wisdm_sessions(wisdm_folder)
    # Nobody can tell how the fourth person wore it.
    assert {s.group for s in sessions} == {"wisdm-1600", "wisdm-1601", "wisdm-1602"}
    assert len(sessions) == 12
    spin = {}
    for s in sessions:
        assert abs(len(s.channels) - 70 * 50) <= 5 and s.channels.dtype == np.float32  # was 20 Hz
        gravity = s.channels[:, 6:].mean(axis=0)
        np.testing.assert_allclose(np.linalg.norm(s.channels[:, 6:], axis=1), 1, atol=1e-3)
        if s.spans[0][2] in ("walking", "standing"):
            assert gravity[0] > 0.9, s.name  # the arm hangs, and X points to the hand
        else:
            assert gravity[1] > 0.4 and gravity[2] < -0.7, s.name  # little finger lower, face up
        spin[s.group] = (s.channels[1000, 3:6] * 1000).round(2).tolist()
    # A left wrist is the frame itself. A right wrist is its mirror image, where only the turn about X keeps its sign.
    assert spin["wisdm-1601"] == pytest.approx([1, 2, 3], abs=0.02)
    assert spin["wisdm-1600"] == pytest.approx([1, -2, -3], abs=0.02)
    assert spin["wisdm-1602"] == pytest.approx([-1, 2, -3], abs=0.02)


def test_wisdm_wearing():
    def mean(walk, stand, desk):
        return {"A": np.array(walk), "E": np.array(stand), "F": np.array([0, desk, 0.8])}

    assert real.wisdm_wearing(mean([1, -0.3, 0], [0.9, -0.3, 0], -0.5)) == real.Wearing("right", False)
    assert real.wisdm_wearing(mean([-1, -0.3, 0], [-0.9, -0.3, 0], -0.5)) == real.Wearing("left", False)
    assert real.wisdm_wearing(mean([-1, 0.3, 0], [-0.9, 0.3, 0], 0.5)) == real.Wearing("right", True)
    assert real.wisdm_wearing(mean([1, 0.3, 0], [0.9, 0.3, 0], 0.5)) == real.Wearing("left", True)
    assert real.wisdm_wearing(mean([1, -0.3, 0], [-0.9, -0.3, 0], -0.5)) is None  # changed wrists
    assert real.wisdm_wearing(mean([0.1, -1, 0], [0, -1, 0], -0.5)) is None  # other axes
    assert real.wisdm_wearing({"A": np.array([1, 0, 0])}) is None


def test_wisdm_is_cut_where_the_sensor_stopped():
    t = np.concatenate([np.arange(400), np.arange(400) + 460]) * 5e7
    table = np.column_stack([t, np.zeros((800, 3))])
    pieces = list(real._wisdm_pieces(table, table[::-1]))  # order in the file does not matter
    assert len(pieces) == 2
    assert all(len(a) == len(w) and abs(len(a) - 1000) <= 5 for a, w in pieces)
    assert list(real._wisdm_pieces(table, table[:0])) == []


# MARK: RealDISP


@pytest.fixture
def realdisp_folder(tmp_path):
    folder = tmp_path / "realdisp"
    folder.mkdir()

    def log(right=(-0.9, 0.3, 0.2), left=(-0.9, -0.3, 0.2)):
        activity = np.repeat([1, 0, 19, 26, 9], 600)
        seconds = np.concatenate([np.arange(1800), np.arange(1200)]) * 0.02  # the clock starts again
        table = np.zeros((3000, 120))
        table[:, 0], table[:, 1], table[:, 119] = np.floor(seconds), (seconds % 1) * 1e6, activity
        table[:, 2:5], table[:, 54:57] = np.array(right) * 9.8, np.array(left) * 9.8
        table[:, 5:8] = table[:, 57:60] = CREEP
        text = io.StringIO()
        np.savetxt(text, table, delimiter="\t", fmt="%.5g")
        return text.getvalue()

    with zipfile.ZipFile(folder / "realdisp.zip", "w") as z:
        z.writestr("subject1_ideal.log", log())
        z.writestr("subject1_mutual4.log", log())  # sensors turned on purpose
        z.writestr("subject2_self.log", log(left=(0.9, -0.3, -0.2)))  # the left one is on back to front
    return folder


def test_realdisp_mirrors_the_right_arm_and_skips_crooked_sensors(realdisp_folder):
    sessions = real.realdisp_sessions(realdisp_folder)
    assert {s.name for s in sessions} == {
        f"realdisp-{who} {n}" for who in ("1_ideal left", "1_ideal right", "2_self right") for n in (0, 1)
    }
    for s in sessions:
        assert real.alignment(s.channels[:, 6:].mean(axis=0), real.WALKING_GRAVITY) > 0.97
        expected = CREEP if "left" in s.name else [-0.001, 0.002, -0.003]
        np.testing.assert_allclose(s.channels[500, 3:6], expected, atol=1e-6)
    first = next(s for s in sessions if s.name == "realdisp-1_ideal left 0")
    assert first.spans == [
        (0, 600, "walking", NULL_INDEX),
        (600, 1200, "unlabelled", None),
        (1200, 1800, "arms lateral elevation", UNKNOWN_EXERCISE),
    ]


def test_realdisp_recordings(realdisp_folder):
    recordings = real.load_realdisp(realdisp_folder)
    assert {r.source for r in recordings} == {"realdisp"} and {r.group for r in recordings} == {"realdisp-1", "realdisp-2"}
    # Unlabelled time and the undecided drills are gone. Bodyweight exercise is active without a class.
    assert sorted({int(r.label[0]) for r in recordings}) == [UNKNOWN_EXERCISE, NULL_INDEX]
    assert all(r.active.all() == (r.label[0] == UNKNOWN_EXERCISE) for r in recordings)
    assert len(recordings) == 3 * 3


def test_realdisp_labels_cover_all_activities():
    assert set(real.REALDISP_ACTIVITIES) == set(range(1, 34))
    assert not real.REALDISP_WARM_UP & (real.REALDISP_UNKNOWN | real.REALDISP_SKIPPED)
    assert real.realdisp_label(0) is None and real.realdisp_label(1) == NULL_INDEX
    assert {real.realdisp_label(k) for k in range(1, 34)} == {None, NULL_INDEX, UNKNOWN_EXERCISE}


# MARK: Loaders


def test_strengthsense_is_refused_for_its_terms(tmp_path):
    with pytest.raises(real.DatasetTermsError, match="non-commercial"):
        real.load_strengthsense(tmp_path)


def test_extra_real_data_leaves_out_held_out_people_and_mmfit(tmp_path, wisdm_folder, realdisp_folder):
    (tmp_path / "mmfit").mkdir()
    (tmp_path / "mmfit/mm-fit.zip").write_bytes(b"opening this would raise")
    (tmp_path / "strengthsense").mkdir()
    everybody = real.load_all_extra_real(tmp_path, None)
    assert {r.source for r in everybody} == {"wisdm", "realdisp"}
    by_split = {s: {r.group for r in real.load_all_extra_real(tmp_path, s)} for s in real.SPLITS}
    assert set.union(*by_split.values()) == {r.group for r in everybody}
    assert {r.group for r in real.load_all_extra_real(tmp_path)} == by_split["train"]
    assert "realdisp-2" in by_split["test"] and not by_split["train"] & by_split["test"]
    with pytest.raises(ValueError, match="split must be"):
        real.load_all_extra_real(tmp_path, "all")
    assert real.load_all_extra_real(tmp_path / "nothing") == []


def test_long_spans_are_thinned_out():
    x = np.zeros((50 * 600, 9), np.float32)
    session = real.Session("a", "wisdm-1600", "wisdm", x, [(0, len(x), "walking", NULL_INDEX), (0, 100, "x", 0)])
    pieces = real.cut([session])
    assert [len(p.channels) for p in pieces] == [3000] * 3


# MARK: The real recordings


def doing(stream):
    parts = {}
    for m, x in corpus.read_items(STREAMS / stream):
        for d in m["doing"]:
            parts.setdefault((m["group"].split("-")[0], d["name"]), []).append(
                np.array(x[int(d["start"] * 50) : int(d["end"] * 50)])
            )
    return parts


@needs_streams("openreal_val", "mmfit")
def test_real_gravity_agrees_with_the_mmfit_watches():
    parts = doing("openreal_val")
    ruler = verify_axes.mmfit_parts()
    mean = {k: np.concatenate(v)[:, 6:9].mean(axis=0) for k, v in parts.items()}
    rest, jacks = (np.concatenate(ruler[k])[:, 6:9].mean(axis=0) for k in ("rest", "jumping_jacks"))
    # Arms down on both, although people between sets also hold phones and lean on things.
    assert real.alignment(mean["wisdm", "standing"], rest) > 0.8
    assert real.alignment(mean["realdisp", "walking"], rest) > 0.8
    assert real.alignment(mean["realdisp", "jumping jacks"], jacks) > 0.7
    # The two new datasets agree with each other when doing the same.
    assert real.alignment(mean["realdisp", "walking"], mean["wisdm", "walking"]) > 0.9
    # Palms down on a keyboard and on a handlebar.
    assert mean["wisdm", "typing"][2] < -0.6 and mean["realdisp", "rowing machine"][2] < -0.6


@needs_streams("openreal_val", "mmfit")
def test_real_rotation_obeys_physics():
    parts = doing("openreal_val")
    push_ups = np.median([verify_axes.physics(p) for p in verify_axes.mmfit_parts()["pushups"]], axis=0)
    meals = np.median([verify_axes.physics(p) for p in parts["wisdm", "eating soup"]], axis=0)
    bikes = np.median([verify_axes.physics(p) for p in parts["realdisp", "cycling"]], axis=0)
    for correlation, slope in (push_ups, meals, bikes):
        assert correlation > 0.75 and 0.8 < slope < 1.35


@needs_streams("recofit_val", "recofit_test", "recofit_null", "openreal_val", "openreal_test")
def test_streams_share_nobody():
    people = {
        n: {m["group"] for m in corpus.read_manifest(STREAMS / n)}
        for n in ("recofit_val", "recofit_test", "recofit_null", "openreal_val", "openreal_test")
    }
    assert not people["recofit_val"] & people["recofit_test"] and not people["openreal_val"] & people["openreal_test"]
    assert people["recofit_null"] <= people["recofit_test"] and len(people["recofit_test"]) == 14
    assert all(real.split_of(g) == "val" for g in people["openreal_val"])
    assert all(real.split_of(g) == "test" for g in people["openreal_test"])


@needs_streams("mmfit")
def test_the_blind_test_is_complete():
    manifest = corpus.read_manifest(STREAMS / "mmfit")
    assert len(manifest) == 42 and len({m["group"] for m in manifest}) == 21
    named = [s["slug"] for m in manifest for s in m["sets"] if s["slug"]]
    assert len(named) == 732 and len(set(named)) == 6
    assert sum(m["count"] for m in manifest) / 50 / 3600 == pytest.approx(27.4, abs=0.2)


# MARK: Streams


def test_streams_survive_the_round_trip(tmp_path):
    items = [
        corpus.Item("a", np.ones((200, 9)), [corpus.labelled(1, 2, 5, "Pushups", "push-up")], "p1", [[2.0, 3.0]]),
        corpus.Item("b", np.full((100, 9), 2.0), [corpus.labelled(0, 1, 3, "Crunch", None)]),
    ]
    prefix = tmp_path / "s"
    assert corpus.write_stream(prefix, items) == {"recordings": 2, "hours": round(300 / 180000, 3), "sets": 2}
    manifest = corpus.read_manifest(prefix)
    assert [m["offset"] for m in manifest] == [0, 1800] and manifest[1]["group"] == "b"
    assert manifest[0]["sets"][0]["slug"] == "push-up" and manifest[1]["sets"][0]["slug"] is None
    assert [x.mean() for _, x in corpus.read_items(prefix)] == [1, 2]
    before = corpus.fingerprint(prefix)
    corpus.write_stream(prefix, items[:1])
    assert corpus.fingerprint(prefix) != before
    with pytest.raises(ValueError, match="twice"):
        corpus.write_stream(prefix, [items[0], items[0]])
    with pytest.raises(ValueError, match="finite"):
        corpus.write_stream(prefix, [corpus.Item("c", np.full((10, 9), np.nan))])


@pytest.mark.parametrize("unit", [1, 9])
def test_streams_of_other_tools_are_understood(tmp_path, unit):
    """The Virtual Gym may count offsets in samples, and leave out everything optional."""
    np.arange(300 * 9, dtype="<f4").tofile(tmp_path / "v.f32")
    sets = [{"start": 0, "end": 1, "reps": 4, "name": "pull-up"}, {"start": 1, "end": 2, "reps": 4, "name": "sled"}]
    listing = [
        {"name": "x", "offset": 0, "count": 100, "sets": sets},
        {"name": "y", "offset": 900 // unit, "count": 200, "sets": []},
    ]
    (tmp_path / "v.json").write_text(json.dumps(listing))
    manifest = corpus.read_manifest(tmp_path / "v")
    assert [m["offset"] for m in manifest] == [0, 900]
    assert [s["slug"] for s in manifest[0]["sets"]] == ["pull-up", None]
    listing[1]["count"] = 150
    (tmp_path / "v.json").write_text(json.dumps(listing))
    with pytest.raises(ValueError, match="holds"):
        corpus.read_manifest(tmp_path / "v")


def test_strict_suite_is_what_it_claims():
    items = strict_suite.strict_items()
    sets = [(i, s) for i in items for s in i.sets]
    assert len(sets) == 144 and sum(len(i.holds) for i in items) == 25
    assert {s["slug"] for _, s in sets} == {"push-up", "pull-up", "tricep-dip"} <= set(CLASS_LABELS)
    assert sum("chin-up" in i.name and ("5deg" in i.name or "7deg" in i.name) for i, _ in sets) >= 4
    for item, s in sets[::11]:
        x = item.channels[int(s["start"] * 50) : int(s["end"] * 50)]
        gravity = x[:, 6:9]
        far = np.degrees(np.arccos(np.clip(gravity @ gravity[0], -1, 1))).max()
        tilt = float(next(w for w in item.name.split() if w.endswith("deg"))[:-3])
        assert abs(far - tilt) < 2.5, item.name
        assert np.sign(gravity[:, 0].mean()) == (-1 if s["slug"] == "pull-up" else 1)
        correlation, slope = verify_axes.physics(x)
        assert correlation > 0.95 and slope == pytest.approx(1, abs=0.1), item.name
    again = strict_suite.strict_items()
    assert all(np.array_equal(a.channels, b.channels) for a, b in zip(items, again, strict=True))


def test_wrong_gyro_signs_fail_the_physics_check():
    item = strict_suite.strict_sets()[60]
    x = item.channels[int(item.sets[0]["start"] * 50) : int(item.sets[0]["end"] * 50)].copy()
    assert verify_axes.physics(x)[1] > 0.9
    x[:, 3:6] *= -1
    assert verify_axes.physics(x)[1] < -0.8


def test_alternating_curls_are_counted_per_wrist():
    assert [prepare_streams.mmfit_reps("bicep_curls", n) for n in (10, 14)] == [5, 7]
    assert prepare_streams.mmfit_reps("lunges", 10) == 10  # the hands hang, and both feel every step


@needs_streams("mmfit")
def test_one_mmfit_wrist_sees_half_of_the_curls():
    """Counted straight from the angle of the forearm."""
    differences = []
    for m, x in corpus.read_items(STREAMS / "mmfit"):
        for s in m["sets"]:
            if s["name"] == "bicep_curls":
                angle = gaussian_filter1d(np.array(x[int(s["start"] * 50) : int(s["end"] * 50), 6], float), 10)
                differences.append(len(find_peaks(-angle, prominence=0.5)[0]) - s["reps"])
    assert np.mean(np.abs(differences) <= 1) > 0.9


def test_recofit_roles():
    assert prepare_streams.recofit_label("Pushups") == ("set", "push-up")
    assert prepare_streams.recofit_label("Crunch") == ("set", None)
    assert prepare_streams.recofit_label("Plank") == ("null", None)
    assert prepare_streams.recofit_label("Lawnmower (left arm)") == ("ignore", None)
    assert set(RECOFIT_EXERCISES.values()) <= set(CLASS_LABELS)


def test_null_stretches_avoid_sets_and_ignored_time():
    x = np.arange(100 * 50)[:, None] * np.ones(9)
    item = corpus.Item("a", x, [corpus.labelled(20, 40, 5, "Pushups", "push-up")], "p", [[38.0, 50.0], [95.0, 100.0]])
    item.doing = [corpus.activity(55, 90, "Rest")]
    parts = prepare_streams.null_stretches([item])
    assert [(p.channels[0, 0] / 50, len(p.channels) / 50) for p in parts] == [(0, 20), (50, 45)]
    assert parts[1].doing == [{"start": 5.0, "end": 40.0, "name": "Rest"}]


# MARK: Scoring


def event(start, end, reps=10, exercise="push-up", candidates=None):
    return {"start": start, "end": end, "reps": reps, "exerciseId": exercise, "candidates": candidates or [exercise]}


def recording(name="r", sets=(), ignore=(), holds=(), doing=()):
    return {"name": name, "sets": list(sets), "ignore": list(ignore), "holds": list(holds), "doing": list(doing)}


def report(events=(), openings=(), name="r", seconds=3600.0):
    return {"name": name, "seconds": seconds, "events": list(events), "openings": list(openings)}


PUSH_UPS = corpus.labelled(100, 130, 10, "Pushups", "push-up")
CURLS = corpus.labelled(200, 230, 12, "Bicep Curl", "dumbbell-bicep-curl")


def test_one_event_cannot_stand_for_two_sets():
    assert scoring.match([event(90, 240)], [PUSH_UPS, CURLS]) in ({0: 0}, {1: 0})
    assert scoring.match([event(100, 111), event(112, 130)], [PUSH_UPS]) == {0: 1}
    assert scoring.match([event(100, 110)], [PUSH_UPS]) == {}  # a third of the set is not the set


def test_missed_sets_count_against_everything():
    result = scoring.score_stream([recording(sets=[PUSH_UPS, CURLS])], [report([event(101, 129, reps=11)])])
    named = result["named"]
    assert (named["set_recall"], named["within_1_rep"], named["set_top1"], named["exact_reps"]) == (0.5, 0.5, 0.5, 0)
    assert named["rep_mae"] == 1 and named["top1_when_found"] == 1
    assert result["per_exercise"]["dumbbell-bicep-curl"]["set_recall"] == 0
    assert scoring.end_to_end(result) == 0.5 and result["false_alarms"] == 0


def test_unknown_exercises_count_only_apart():
    crunch = corpus.labelled(300, 330, 20, "Crunch", None)
    result = scoring.score_stream([recording(sets=[PUSH_UPS, crunch])], [report([event(100, 130)])])
    assert result["named"]["sets"] == 1 and result["named"]["set_recall"] == 1
    assert result["all"]["sets"] == 2 and result["all"]["set_recall"] == 0.5
    assert result["unnamed"]["Crunch"]["set_recall"] == 0


def test_false_alarms_fragments_and_ignored_time():
    r = recording(sets=[PUSH_UPS], ignore=[[1000.0, 1800.0]], doing=[corpus.activity(2000, 2600, "eating soup")])
    events = [
        event(100, 118),  # the set
        event(119, 130, reps=2),  # the rest of it
        event(1100, 1120),  # in ignored time
        event(2100, 2120, exercise="dumbbell-fly"),  # while eating
        event(128, 150),  # touches the set but lies outside it
    ]
    result = scoring.score_stream([r], [report(events)])
    assert result["false_alarms"] == 2 and result["fragments"] == 2
    assert result["free_hours"] == pytest.approx((3600 - 30 - 800) / 3600)
    assert result["false_per_hour"] == pytest.approx(2 / result["free_hours"])
    assert result["activities"]["eating soup"] == {"hours": 1 / 6, "bouts": 1, "reported": 1, "in_rate": True}


def test_holds_count_as_soon_as_a_set_is_shown():
    holds = [corpus.activity(10, 40, "plank"), corpus.activity(100, 140, "dead hang")]
    opening = {"start": 20, "end": 25, "liveReps": 1}
    result = scoring.score_stream([recording(holds=holds)], [report(openings=[opening])])
    assert result["hold_false_open_rate"] == 0.5 and result["hold_false_set_rate"] == 0
    assert result["holds_opened"] == {"plank": "1 of 1", "dead hang": "0 of 1"}


def test_every_recording_must_be_replayed():
    with pytest.raises(ValueError, match="not replayed"):
        scoring.score_stream([recording("a"), recording("b")], [report(name="a")])


def test_composite_is_the_formula_of_the_contract():
    parts = {
        "mmfit_set_recall": 0.9, "mmfit_within_1_rep": 0.8, "mmfit_set_top1": 0.7, "mmfit_pushup_top1": 0.6,
        "recofit_e2e": 0.8, "strengthsense_e2e": 0.6,
        "vgym_all31_set_top1": 0.9, "strict_fixed_hand_recall": 0.6, "strict_fixed_hand_within_1_rep": 0.3,
        "fp_suppression": math.exp(-0.5 * 1.2) * 0.9,
        "mmfit_few_shot": 1.0, "recofit_few_shot": 0.8, "vgym_few_shot": 0.6,
    }  # fmt: skip
    result = scoring.composite(parts)
    expected = 0.30 * 0.75 + 0.20 * 0.7 + 0.25 * 0.6 + 0.15 * math.exp(-0.6) * 0.9 + 0.10 * 0.8
    assert result["score"] == pytest.approx(100 * expected) and result["coverage"] == 1 and result["missing"] == []
    assert sum(scoring.WEIGHTS.values()) == pytest.approx(1)
    assert scoring.composite(dict.fromkeys(parts, 1.0))["score"] == pytest.approx(100)
    assert scoring.composite(dict.fromkeys(parts, 0.0))["score"] == 0


def test_composite_spreads_the_weight_of_missing_streams():
    parts = {"recofit_e2e": 0.8, "fp_suppression": 0.4, "vgym_all31_set_top1": None, "strict_fixed_hand_recall": 0.5}
    result = scoring.composite(parts)
    assert result["score"] == pytest.approx(100 * (0.20 * 0.8 + 0.25 * 0.5 + 0.15 * 0.4) / 0.60)
    assert result["missing"] == ["vgym_all31_set_top1"]
    assert result["coverage"] == pytest.approx((0.20 + 0.125 + 0.15) / 0.60, abs=1e-4)
    assert scoring.composite({"recofit_e2e": None})["score"] is None


def stream_scores(recall=1.0, rate=1.0, hold=0.0):
    rates = {"set_recall": recall, "within_1_rep": recall, "set_top1": recall}
    return {
        "named": rates, "per_exercise": {"push-up": rates}, "macro_set_top1": recall,
        "false_per_hour": rate, "hold_false_open_rate": hold, "fingerprint": "a",
    }  # fmt: skip


def test_parts_of_a_full_run():
    streams = {
        "mmfit": stream_scores(0.9, 0.5),
        "recofit_test": stream_scores(0.8, 1.0),
        "openreal_test": stream_scores(0, 3.0),
        "strict": stream_scores(0.7, 9.0, hold=0.2),
    }
    parts = scoring.collect_parts(streams, {"mmfit": (0.9, 600), "recofit_test": (0.4, 5)}, scoring.FULL)
    # Made-up motion has a say in holds, not in the hourly rate.
    assert parts["fp_suppression"] == pytest.approx(math.exp(-0.5 * 1.5) * 0.8)
    assert parts["mmfit_pushup_top1"] == 0.9 and parts["recofit_e2e"] == pytest.approx(0.8)
    # Five sets are too few to say anything. The Virtual Gym has not run, which is worth knowing.
    assert parts["mmfit_few_shot"] == 0.9 and "recofit_few_shot" not in parts and parts["vgym_few_shot"] is None
    assert parts["vgym_all31_set_top1"] is None and "strengthsense_e2e" not in parts
    streams["strengthsense_test"] = stream_scores(0.5)
    assert scoring.collect_parts(streams, {}, scoring.FULL)["strengthsense_e2e"] == pytest.approx(0.5)


def test_validation_never_touches_a_test_stream():
    names = {*scoring.ROLES[scoring.VAL].values(), *eval_e2e.EXTRA_STREAMS[scoring.VAL]}
    assert not any("mmfit" in n or n.endswith(("_test", "_null")) for n in names)
    parts = scoring.collect_parts({"mmfit": stream_scores(), "strict": stream_scores()}, {"mmfit": (1.0, 600)}, scoring.VAL)
    assert not any(p.startswith("mmfit") for p in parts)
    assert not set(eval_e2e.stream_paths(scoring.VAL)) & {"mmfit", "recofit_test", "recofit_null", "openreal_test", "vgym_test"}


def test_the_virtual_gym_is_found_once_it_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_e2e, "VIRTUAL_GYM", tmp_path)
    assert "vgym_test" not in eval_e2e.stream_paths(scoring.FULL)
    for split in ("val", "test"):
        corpus.write_stream(tmp_path / f"episodes_{split}", [corpus.Item("a", np.zeros((10, 9)))])
    assert eval_e2e.stream_paths(scoring.FULL)["vgym_test"] == tmp_path / "episodes_test"
    assert eval_e2e.stream_paths(scoring.VAL)["vgym_val"] == tmp_path / "episodes_val"


# MARK: Gates


def test_gates():
    good = dict(
        package_mb=0.6, latency_ms=0.2, difference=0.003, interface_ok=True, clean_training=True, swift_tests=True, python_tests=True
    )
    assert scoring.gates_passed(scoring.check_gates(**good))
    for change in (
        {"package_mb": 3.51}, {"latency_ms": 0.51}, {"difference": 0.01}, {"interface_ok": False},
        {"clean_training": False}, {"swift_tests": False}, {"python_tests": False},
        {"swift_tests": None},  # not run is not passed
    ):  # fmt: skip
        assert not scoring.gates_passed(scoring.check_gates(**good | change)), change


def test_training_on_test_people_is_noticed():
    clean = {"lifters": 300, "seed": 0, "recofit": "data/public/recofit", "mmfit": None}
    assert eval_e2e.training_leaks(clean) == []
    assert "MM-Fit" in eval_e2e.training_leaks(clean | {"mmfit": "data/public/mmfit"})[0]
    assert "seed 1" in eval_e2e.training_leaks(clean | {"seed": 1})[0]
    assert eval_e2e.training_leaks(clean | {"seed": 1, "recofit": None}) == []


def test_the_app_is_only_ever_read(tmp_path):
    package = tmp_path / "app/ExerciseEncoder.mlpackage"
    package.mkdir(parents=True)
    (package / "Manifest.json").write_text("{}")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    copy, labels = eval_e2e.package_model(str(package), None, {}, scratch)
    assert copy == scratch / package.name and (copy / "Manifest.json").read_text() == "{}"
    assert labels == eval_e2e.WATCH_RESOURCES / "class_labels.json"
    with pytest.raises(SystemExit, match="does not exist"):
        eval_e2e.package_model(str(tmp_path / "nothing"), None, {}, scratch)


def test_a_failing_suite_names_its_tests(tmp_path):
    (tmp_path / "test_x.py").write_text("def test_broken():\n    assert 1 == 2\n")
    ok, note = eval_e2e._tests([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)])
    assert not ok and "1 failed" in note and "test_broken" in note


# MARK: Leaderboard


def fake_run(tag, score, coverage=1.0, tests=True, mode="full", recall=0.9):
    gates = scoring.check_gates(0.6, 0.2, 0.001, True, True, tests, True)
    parts = scoring.collect_parts({}, {}, mode) | {"recofit_e2e": recall}
    return {
        "run_id": f"id-{tag}", "tag": tag, "mode": mode, "created_at": "2026-12-24T00:00:00+00:00", "notes": "a | b",
        "composite_score": score, "coverage": coverage, "gates_passed": scoring.gates_passed(gates), "gates": gates, "parts": parts,
        "streams": {}, "package": {"megabytes": 0.6}, "latency": {"inferMedian": 0.2},
    }  # fmt: skip


def test_leaving_out_a_stream_or_failing_a_gate_never_wins():
    runs = [
        fake_run("partial", 99, coverage=0.8), fake_run("broken", 98, tests=False), fake_run("second", 80),
        fake_run("best", 85), fake_run("untested", 97, tests=None),
        fake_run("tuning", 100, tests=None, mode="val"), fake_run("broken tuning", 101, tests=False, mode="val"),
    ]  # fmt: skip
    assert [r["tag"] for r in scoring.rank(runs, "full")] == ["best", "second", "partial", "broken", "untested"]
    assert scoring.champion(runs, "full")["tag"] == "best" and scoring.champion(runs, "val")["tag"] == "tuning"
    assert scoring.champion([runs[1]], "full") is None


def test_runs_are_compared_on_what_both_have():
    a, b = fake_run("a", 0, recall=0.9), fake_run("b", 0, recall=0.7)
    a["parts"]["vgym_all31_set_top1"] = 0.1  # b never ran it
    a["streams"], b["streams"] = {"recofit_test": {"fingerprint": "x"}}, {"recofit_test": {"fingerprint": "y"}}
    result = scoring.compare(a, b)
    assert result["score"] == pytest.approx(90) and result["other_score"] == pytest.approx(70)
    assert result["changed_streams"] == ["recofit_test"]


def test_the_leaderboard_only_grows(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_e2e, "LEADERBOARD", tmp_path / "leaderboard.json")
    monkeypatch.setattr(eval_e2e, "LEADERBOARD_PAGE", tmp_path / "LEADERBOARD.md")
    monkeypatch.setattr(eval_e2e, "RUNS", tmp_path / "runs")
    eval_e2e.record_run(fake_run("one", 70))
    eval_e2e.record_run(fake_run("two", 80))
    assert [r["tag"] for r in json.loads((tmp_path / "leaderboard.json").read_text())] == ["one", "two"]
    text = (tmp_path / "LEADERBOARD.md").read_text()
    assert text.index("two") < text.index("one") and "a / b" in text  # a bar in a note would break the table
    assert not list(tmp_path.glob("*.partial"))


def test_windows_come_from_sets_and_free_time(tmp_path):
    x = np.random.default_rng(0).normal(size=(3000, 9))
    sets = [corpus.labelled(10, 20, 5, "Pushups", "push-up"), corpus.labelled(30, 40, 5, "Crunch", None)]
    corpus.write_stream(tmp_path / "s", [corpus.Item("a", x, sets, "p", [[40.0, 60.0]])])
    windows = eval_e2e.stream_windows(tmp_path / "s")
    push_up = CLASS_LABELS.index("push-up")
    assert set(windows.y.tolist()) == {push_up, UNKNOWN_EXERCISE, NULL_INDEX}
    assert (windows.active == (windows.y != NULL_INDEX)).all() and set(windows.group) == {"p"}
    assert (windows.y == push_up).sum() == (500 - 128) // 25 + 1
    assert (windows.y == NULL_INDEX).sum() == 2 * ((500 - 128) // 100 + 1)  # nothing from the ignored end


def test_shipped_leaderboard_is_consistent():
    path = Path(eval_e2e.LEADERBOARD)
    if not path.exists():
        pytest.skip("no runs yet")
    for r in json.loads(path.read_text()):
        assert r["composite_score"] == pytest.approx(scoring.composite(r["parts"])["score"])
        assert r["gates_passed"] == scoring.gates_passed(r["gates"])
        assert not (r["mode"] == "val" and "mmfit" in r["streams"])
