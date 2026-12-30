"""Reading what the watch exports, and learning from it without forgetting everything else."""

from __future__ import annotations

import csv
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch

from kinetix_ml import synthetic_bootstrap as sim
from kinetix_ml.architectures import build_architecture
from kinetix_ml.datasets import CONTEXT, CSV_COLUMNS, WINDOW
from kinetix_ml.labels import NULL_INDEX, UNKNOWN_EXERCISE, index_of

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hillclimb"))
import finetune_watch as ft  # noqa: E402

BENCH, PULL_UP = "barbell-bench-press", "pull-up"
QUICK = ft.Settings(steps=3, batch=16)


def rows_of(program: list[tuple[str | None, int]], seed: int = 0, start: float = 5000.0) -> list[list[str]]:
    """Lines as the watch writes them. The program lists exercises with their reps. None is rest and "deleted" a set that
    detection made up: the same motion as a set, but labelled null because the user threw it away."""
    rng = np.random.default_rng(seed)
    lifter, t, rows = sim.Lifter.random(rng), start, []
    for number, (exercise, reps) in enumerate(program):
        if exercise is None:
            x, active = sim.simulate_null("walking", lifter, rng, 12), None
        else:
            known = exercise in sim.LIFTS or exercise in sim.SUPPORTED_LIFTS
            x, active = sim.simulate_set(exercise if known else BENCH, lifter, rng, reps)
        for i, sample in enumerate(x):
            lifting = active is not None and active[i] and exercise != "deleted"
            label = [exercise, f"set{number}", str(1 + i * reps // len(x))] if lifting else ["null", f"rest{number}", "0"]
            rows.append([f"{t:.4f}", *(f"{v:.4f}" for v in sample), *label])
            t += 0.02
    return rows


def write(path: Path, rows: list[list[str]], header: tuple[str, ...] = CSV_COLUMNS) -> Path:
    with path.open("w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    return path


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("watch")
    workout = rows_of([(None, 0), (PULL_UP, 5), (None, 0), ("deleted", 6), (PULL_UP, 4), (BENCH, 8), ("my-own-lift", 6), (None, 0)])
    write(folder / "kinetix-workout-20261225-101500.csv", workout)
    write(folder / "kinetix-imu-20261226-090000.csv", rows_of([("push-up", 8)], seed=1))
    return folder


@pytest.fixture(scope="module")
def exports(folder) -> ft.Exports:
    return ft.read_exports(folder)


# MARK: Reading


def test_a_workout_and_a_recorded_set_are_both_read(exports):
    assert exports.files == ["kinetix-imu-20261226-090000.csv", "kinetix-workout-20261225-101500.csv"] and not exports.skipped
    assert exports.sets == {PULL_UP: 2, BENCH: 1, "push-up": 1, "my-own-lift": 1}
    assert exports.unnamed == {"my-own-lift"}
    text = exports.summary()
    assert "2 × pull-up" in text and "× null" in text and "no class of its own" in text


def test_a_deleted_set_teaches_rest(exports):
    workout = next(i for i in exports.items if "workout" in i.group)
    # Between the first two sets lie the rest, the deleted set and the rest again, and no lifting at all.
    first, second = workout.sets[0], workout.sets[1]
    between = [d for d in workout.doing if d["start"] >= first["end"] - 0.05 and d["end"] <= second["start"] + 0.05]
    assert sum(d["end"] - d["start"] for d in between) == pytest.approx(second["start"] - first["end"], abs=0.1)
    windows = ft.watch_windows([workout])
    assert (windows.y == NULL_INDEX).sum() > 40
    # The made-up set moves like a bench press, and is still labelled rest.
    moving = windows.seen[windows.lifting == 0][:, 0:3].std(axis=(1, 2))
    assert moving.max() > 0.05


def test_sets_keep_their_reps_and_their_place(exports):
    workout = next(i for i in exports.items if "workout" in i.group)
    assert [s["slug"] for s in workout.sets] == [PULL_UP, PULL_UP, BENCH, None]
    assert [s["reps"] for s in workout.sets[:3]] == [pytest.approx(r, abs=1) for r in (5, 4, 8)]
    ends = [s["end"] for s in workout.sets]
    assert all(s["end"] > s["start"] for s in workout.sets) and ends == sorted(ends)
    assert ends[-1] <= len(workout.channels) / 50
    assert np.allclose(np.linalg.norm(workout.channels[:, 6:9], axis=1), 1, atol=0.02)


def test_windows_cross_the_edge_of_a_set(exports):
    windows = ft.watch_windows(exports.items)
    assert windows.x.shape[1:] == (9, CONTEXT) and windows.seen.shape[1:] == (9, WINDOW)
    assert ((windows.lifting > 0.1) & (windows.lifting < 0.9)).any()  # how a set begins and ends
    assert set(np.unique(windows.y)) == {NULL_INDEX, UNKNOWN_EXERCISE, index_of(PULL_UP), index_of(BENCH), index_of("push-up")}


def test_what_cannot_be_read_is_left_out_with_a_reason(tmp_path):
    good = rows_of([(BENCH, 6)])
    write(tmp_path / "kinetix-workout-a.csv", good)
    write(tmp_path / "kinetix-workout-b.csv", good)
    (tmp_path / "empty.csv").write_text("")
    write(tmp_path / "header-only.csv", [])
    write(tmp_path / "other.csv", [["1", "2"]], ("steps", "calories"))
    write(tmp_path / "text.csv", [["x"] * len(CSV_COLUMNS)] * 200)
    write(tmp_path / "short.csv", good[:100])
    write(tmp_path / "metres.csv", [[r[0], *(str(9.81 * float(v)) for v in r[1:10]), *r[10:]] for r in good])
    write(tmp_path / "slow.csv", [[f"{0.2 * i}", *r[1:]] for i, r in enumerate(good)])
    (tmp_path / "binary.csv").write_bytes(b"\xff\xfe\x00\x01" * 50)
    found = ft.read_exports(tmp_path)
    assert found.files == ["kinetix-workout-a.csv"]
    reasons = found.skipped
    assert len(reasons) == 9 and "the same as kinetix-workout-a.csv" in reasons["kinetix-workout-b.csv"]
    for name, words in {"empty": "empty", "header-only": "no samples", "other": "columns are missing", "text": "damaged",
                        "short": "only 100 samples", "metres": "gravity", "slow": "samples a second", "binary": "not a readable"}.items():  # fmt: skip
        assert words in reasons[f"{name}.csv"], (name, reasons[f"{name}.csv"])


def test_a_line_that_broke_off_costs_only_itself(tmp_path):
    path = write(tmp_path / "kinetix-workout.csv", rows_of([(None, 0), (BENCH, 6)]))
    whole = ft.read_workout(path)
    text = path.read_text().rstrip("\n")
    path.write_text(text[: text.rindex("\n") + 12])
    cut = ft.read_workout(path)
    assert len(cut) == len(whole) and abs(len(cut[0].channels) - len(whole[0].channels)) <= 2


def test_a_sensor_gap_divides_a_recording_but_not_the_count(tmp_path):
    rows = rows_of([(BENCH, 10)])
    middle = len(rows) // 2
    late = [[f"{float(r[0]) + 3:.4f}", *r[1:]] for r in rows[middle:]]
    write(tmp_path / "kinetix-workout.csv", rows[:middle] + late)
    found = ft.read_exports(tmp_path)
    assert len(found.items) == 2 and found.sets == {BENCH: 1}


# MARK: Learning


@pytest.fixture(scope="module")
def replay() -> ft.Windows:
    recordings = sim.simulate_recordings(1, seed=77)
    windows = ft.cut(recordings, hop=100)
    return windows.take(np.arange(0, len(windows), 3))


@pytest.fixture(scope="module")
def base() -> torch.nn.Module:
    torch.manual_seed(0)
    return build_architecture("conv_conformer").eval()


def test_a_step_changes_the_copy_and_never_the_original(base, exports, replay):
    before = {k: v.clone() for k, v in base.state_dict().items()}
    tuned = ft.finetune(base, ft.watch_windows(exports.items), replay, QUICK, "cpu")
    assert all(torch.equal(v, before[k]) for k, v in base.state_dict().items())
    after = tuned.state_dict()
    assert any(not torch.equal(after[k], v) for k, v in before.items() if k.endswith("weight"))
    for k, v in before.items():
        if "running" in k or "num_batches" in k:
            assert torch.equal(after[k], v), "a few people's batches must not move the statistics"
    assert all(torch.isfinite(v).all() for v in after.values() if v.is_floating_point())


def test_the_anchor_holds_the_weights(base, exports, replay):
    def moved(anchor: float) -> float:
        settings = ft.Settings(steps=12, batch=16, lr=2e-3, ema=0.0, anchor=anchor)
        tuned = ft.finetune(base, ft.watch_windows(exports.items), replay, settings, "cpu").state_dict()
        return sum(float((tuned[k] - v).square().sum()) for k, v in base.named_parameters())

    assert moved(20.0) < 0.8 * moved(0.0)


def test_every_exercise_counts_alike(exports):
    windows = ft.watch_windows(exports.items)
    weights = ft.watch_weights(windows, 0.4)
    assert weights.sum() == pytest.approx(1)
    assert weights[windows.y == NULL_INDEX].sum() == pytest.approx(0.4)
    shares = [weights[windows.y == y].sum() for y in np.unique(windows.y) if y != NULL_INDEX]
    assert np.allclose(shares, shares[0])
    only_rest = windows.take(np.flatnonzero(windows.y == NULL_INDEX))
    assert ft.watch_weights(only_rest, 0.4).sum() == pytest.approx(1)


def test_the_last_set_is_kept_apart_once_there_are_three():
    n = 40
    windows = ft.Windows(
        np.zeros((n, 9, CONTEXT), np.float16), np.repeat([5, 5, 5, 7, 0, 0, 0, 0], 5), np.repeat([1, 1, 1, 1, 0, 0, 0, 0], 5).astype(np.float32),
        np.repeat(np.arange(8), 5),
    )  # fmt: skip
    apart = ft.held_out(windows, 0.15, np.random.default_rng(0))
    assert set(windows.piece[apart]) == {2}  # the third set of 5. One set of 7 and four rests are too few to spare any


def test_a_model_that_forgot_is_pulled_back(base, replay, monkeypatch):
    other = build_architecture("conv_conformer").eval()
    good = {"named right": 0.9, "noticed": 0.9, "false alarms": 0.01, "surprise": 0.3}
    home, away = base.classifier.weight, other.classifier.weight

    def look(model, windows, device):
        share = float((model.classifier.weight - home).norm() / (away - home).norm())
        return good | {"named right": 0.9 - 0.01 * share}

    monkeypatch.setattr(ft, "look", look)
    model, share = ft.settle(base, other, replay, "cpu")
    assert share == 0.35  # 0.4 points is what may get lost, and half of the way costs 0.5
    assert torch.allclose(model.classifier.weight, torch.lerp(home, away, 0.35))
    monkeypatch.setattr(ft, "look", lambda m, w, d: good | {"false alarms": 0.01 if m is base else 0.5})
    model, share = ft.settle(base, other, replay, "cpu")
    assert share == 0 and torch.equal(model.classifier.weight, home)


# MARK: Checking and installing


def record(**change) -> dict:
    parts = {"recofit_e2e": 0.95, "vgym_all31_set_top1": 0.99, "strict_fixed_hand_recall": 0.99, "vgym_few_shot": 1.0}
    rates = {"openreal_val": 0.0, "recofit_val": 0.4}
    return {
        "gates": {"package_size": True, "latency": change.pop("latency", True), "swift_tests": None},
        "composite_score": change.pop("score", 96.0),
        "parts": parts | {k: v for k, v in change.items() if k in parts},
        "streams": {k: {"false_per_hour": change.get(k, v)} for k, v in rates.items()}
        | {"strict": {"hold_false_open_rate": change.get("holds", 0.0)}},
    }


@pytest.mark.parametrize(
    ("change", "words"),
    [({}, None), ({"score": 95.5}, None), ({"score": 94.0}, "score"), ({"latency": False}, "latency"),
     ({"openreal_val": 0.12}, "everyday"), ({"recofit_val": 0.9}, "gym"), ({"holds": 0.04}, "planks"),
     ({"strict_fixed_hand_recall": 0.95}, "strict"), ({"recofit_e2e": 0.9}, "RecoFit")],
)  # fmt: skip
def test_only_a_model_that_lost_nothing_may_be_installed(change, words):
    found = ft.objections(record(**change), record())
    assert (not found) if words is None else (len(found) == 1 and words in found[0]), found


def test_installing_keeps_the_model_it_replaces(tmp_path):
    def package(folder: Path, text: str) -> Path:
        (folder / "ExerciseEncoder.mlpackage").mkdir(parents=True)
        (folder / "ExerciseEncoder.mlpackage/model").write_text(text)
        return folder / "ExerciseEncoder.mlpackage"

    resources, current = tmp_path / "Resources", tmp_path / "checkpoints/encoder.pt"
    package(resources, "old")
    current.parent.mkdir()
    current.write_text("old weights")
    new = package(tmp_path / "run", "new")
    (tmp_path / "run/encoder.pt").write_text("new weights")
    kept = ft.install(new, tmp_path / "run/encoder.pt", resources, current)
    assert (resources / "ExerciseEncoder.mlpackage/model").read_text() == "new" and current.read_text() == "new weights"
    assert (kept / "ExerciseEncoder.mlpackage/model").read_text() == "old" and (kept / "encoder.pt").read_text() == "old weights"
    assert len(json.loads((resources / "class_labels.json").read_text())) == 32
    assert sorted(p.name for p in resources.iterdir()) == ["ExerciseEncoder.mlpackage", "class_labels.json"]


def test_a_dry_run_reads_learns_and_saves_nothing(folder, replay, base, tmp_path, monkeypatch, capsys):
    from kinetix_ml.train import save_checkpoint

    checkpoint = tmp_path / "base.pt"
    save_checkpoint(checkpoint, base, {"seed": 0, "mmfit": None}, {}, arch="conv_conformer")
    monkeypatch.setattr(ft, "load_replay", lambda count: replay)
    monkeypatch.setattr(ft, "default_device", lambda: "cpu")
    monkeypatch.setattr(ft, "mps_training_lock", lambda tag: nullcontext())  # no GPU here, so nobody to wait for
    monkeypatch.setattr(ft, "OUT", tmp_path / "out")
    monkeypatch.setattr(sys, "argv", ["finetune_watch.py", "--watch-dir", str(folder), "--checkpoint", str(checkpoint), "--dry-run"])
    assert ft.main() == 0
    said = capsys.readouterr().out
    assert "2 × pull-up" in said and "Other people" in said and "nothing was saved" in said
    assert not (tmp_path / "out").exists()


def test_an_empty_folder_says_what_to_do(tmp_path):
    with pytest.raises(SystemExit, match="AirDrop or copy"):
        ft.run(ft.argparse.Namespace(watch_dir=tmp_path))


def test_data_watch_is_found_from_anywhere(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ft.found_folder(Path("data/watch")) == ft.ML / "data/watch"
    (tmp_path / "data/watch").mkdir(parents=True)
    assert ft.found_folder(Path("data/watch")).resolve() == (tmp_path / "data/watch").resolve()
