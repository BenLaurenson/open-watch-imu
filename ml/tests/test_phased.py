"""Phase D's data, its way from RecoFit's band to a watch, and the corpus that holds both."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from torch.nn import functional as F

from kinetix_ml.architectures import build_architecture
from kinetix_ml.datasets import CONTEXT, WINDOW
from kinetix_ml.labels import NULL_INDEX, UNKNOWN_EXERCISE, index_of
from kinetix_ml.synthetic_bootstrap import SUPPORTED_LIFTS, simulate_recordings
from kinetix_ml.train import load_checkpoint, save_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hillclimb"))
import distill_champion as distill  # noqa: E402
import phased_curriculum as curriculum  # noqa: E402
import phased_dev as dev  # noqa: E402
import train_b2_conformer as b2  # noqa: E402
import train_phased as phased  # noqa: E402
from corpus import Item, activity, labelled  # noqa: E402

SETTINGS = argparse.Namespace(pendulum=2.5, stretch=1.0, early=2.5)


def workout() -> Item:
    """Rest, a bench press, rest, a stretch, something that does not count, push-ups, all without a gap."""
    x = np.zeros((100 * 50, 9), np.float32)
    x[:, 0] = np.arange(len(x)) / 50  # seconds, to see where a piece was cut
    x[:, 6] = 1
    return Item(
        "w", x, [labelled(20, 40, 10, "Chest Press (rack)", "barbell-bench-press"), labelled(80, 96, 8, "Crunch", None)],
        "recofit-7", [[70, 80]],
        doing=[activity(0, 20, "Non-Exercise"), activity(40, 50, "Rest"), activity(50, 70, "Static stretch"),
               activity(70, 80, "Fast Alternating Punches"), activity(96, 100, "Non-Exercise")],
    )  # fmt: skip


@pytest.fixture(scope="module")
def corpus() -> distill.Corpus:
    recordings = simulate_recordings(1, seed=4321)
    real, kinds = curriculum.pieces_of(workout())
    drills, names = curriculum.drills(14, 3, "drill")
    return phased.corpus_of([*recordings, *real, *drills], ["around"] * len(recordings) + kinds + names)


# MARK: Data


def test_sets_keep_what_came_before_and_after_them():
    recordings, kinds = curriculum.pieces_of(workout(), around=6)
    bench = recordings[kinds.index("Chest Press (rack)")]
    assert bench.channels[0, 0] == pytest.approx(14) and bench.channels[-1, 0] == pytest.approx(46, abs=0.03)
    assert bench.channels[bench.active][0, 0] == pytest.approx(20) and bench.active.sum() == 20 * 50
    assert set(bench.label[bench.active]) == {index_of("barbell-bench-press")} and not bench.label[~bench.active].any()
    # Exercise without a class is lifting too, and never reaches into time that nobody is sure about.
    crunch = recordings[kinds.index("Crunch")]
    assert crunch.channels[0, 0] == pytest.approx(80) and set(crunch.label[crunch.active]) == {UNKNOWN_EXERCISE}


def test_rest_keeps_its_name_and_leaves_out_what_is_unclear():
    recordings, kinds = curriculum.pieces_of(workout())
    assert "Static stretch" in kinds and "Fast Alternating Punches" not in kinds
    for r in recordings:
        if not r.active.any():
            assert not ((r.channels[:, 0] > 20.01) & (r.channels[:, 0] < 39.99)).any()  # never into a set
            assert not ((r.channels[:, 0] > 70.01) & (r.channels[:, 0] < 79.99)).any()


def test_only_training_and_validation_people_can_be_asked_for():
    with pytest.raises(ValueError):
        curriculum.recofit_workouts("test")
    assert curriculum.SPLITS == ("train", "val")
    assert not any("test" in n or "mmfit" in n for n in (*dev.HEARD, *distill.VAL_STREAMS))


def test_drills_are_rhythmic_rest_that_a_watch_could_record():
    recordings, kinds = curriculum.drills(28, 0, "x")
    assert set(kinds) == set(curriculum.DRILLS)
    for r in recordings:
        assert not r.active.any() and np.isfinite(r.channels).all()
        assert np.allclose(np.linalg.norm(r.channels[:, 6:9], axis=1), 1, atol=0.01)
        # Core Motion clips at 2000 degrees a second, and nobody's warm-up comes close.
        assert np.abs(r.channels[:, 3:6]).max() < 30 and np.abs(r.channels[:, :3]).max() < 12
    again = curriculum.drills(28, 0, "x")[0]
    assert all(np.array_equal(a.channels, b.channels) for a, b in zip(recordings, again, strict=True))


def test_short_sets_start_out_of_something_else():
    recordings, _ = curriculum.short_sets(40, 0, "x")
    labels = [int(r.label[r.active][0]) for r in recordings]
    assert 0.15 < np.mean([y == index_of("pull-up") for y in labels]) < 0.55
    for r in recordings:
        assert not r.active[: 2 * 50].any() and not r.active[-50:].any()  # there is a before and an after
        assert np.allclose(np.linalg.norm(r.channels[:, 6:9], axis=1), 1, atol=0.01)
        assert np.abs(np.diff(r.channels[:, 6:9], axis=0)).max() < 0.35  # and no jump where they meet


def test_reaching_turns_gravity_the_way_the_gyro_says():
    rng = np.random.default_rng(0)
    for a, b in (([0, 0, -1.0], [-1.0, 0.1, 0]), ([1.0, 0, 0], [-1.0, 0, 0]), ([0.6, 0.8, 0], [0.6, 0.8, 0])):
        x = curriculum.reach(np.array(a), np.array(b), 1.0, rng)
        g = x[:, 6:9]
        assert np.allclose(g[0], np.array(a), atol=0.02) and np.allclose(g[-1], np.array(b), atol=0.02)
        expected = -np.cross(x[1:-1, 3:6], g[1:-1])  # what fixed gravity does in a frame that turns
        np.testing.assert_allclose(np.gradient(g, 1 / 50, axis=0)[1:-1], expected, atol=0.25)


def test_a_slower_lift_accelerates_less():
    t = np.arange(200) / 50
    x = np.stack([np.sin(3 * t)] * 9, axis=1).astype(np.float32)
    active = (t > 1) & (t < 3)
    slow, mask = curriculum.slowed(x, active, 1.5)
    assert len(slow) == 300 and mask.sum() == pytest.approx(1.5 * active.sum(), abs=2)
    assert np.abs(slow[:, 0]).max() == pytest.approx(1 / 1.5**2, rel=0.01)
    assert np.abs(slow[:, 3]).max() == pytest.approx(1 / 1.5, rel=0.01)
    assert np.abs(slow[:, 6]).max() == pytest.approx(1, rel=0.01)


def test_unracking_is_never_a_set():
    recordings, kinds = curriculum.unracking(12, 0, "x")
    assert set(kinds) == {"unracking"} and not any(r.active.any() for r in recordings)
    assert not {s for s in SUPPORTED_LIFTS} & set(kinds)


# MARK: Corpus


def same_windows(a: distill.Corpus, b: distill.Corpus) -> None:
    rows = np.linspace(0, len(a) - 1, 60).astype(int)
    assert len(a) == len(b) and np.array_equal(a.y, b.y) and np.array_equal(a.lifting, b.lifting)
    cut = [b2.Cutter(c, "cpu")(c.start[rows], rows) for c in (a, b)]
    assert torch.equal(*cut)
    assert np.array_equal(a.kind[a.recording], b.kind[b.recording])


def test_taking_a_source_out_and_putting_it_back_changes_nothing(corpus):
    assert not (phased.without(corpus, "recofit").source == phased.RECOFIT).any()
    parts = np.flatnonzero(corpus.kind == "around"), np.flatnonzero(corpus.kind != "around")
    assert parts[0].max() < parts[1].min()
    same_windows(corpus, phased.merged(*(phased.pick(corpus, p) for p in parts)))


def test_stretches_are_drawn_far_more_often_than_there_are_hours_of_them(corpus):
    weights = phased.drawing_weights(corpus, SETTINGS)
    assert weights.sum() == pytest.approx(1) and (weights >= 0).all()
    each = {k: weights[corpus.shows(k) & (corpus.y == NULL_INDEX)].mean() for k in ("Static stretch", "Non-Exercise", "Rest")}
    assert each["Static stretch"] > each["Rest"]
    assert distill.NULL_KIND.keys().isdisjoint(curriculum.DRILLS)  # borrowed for the call and given back
    more = phased.drawing_weights(corpus, argparse.Namespace(pendulum=2.5, stretch=3.0, early=2.5))
    stretch = corpus.shows("Static stretch") & (corpus.y == NULL_INDEX)
    assert more[stretch].sum() > weights[stretch].sum()
    real_rest = (corpus.source == phased.RECOFIT) & (corpus.y == NULL_INDEX)
    assert more[real_rest].sum() == pytest.approx(weights[real_rest].sum())  # it moves within RecoFit's rest


# MARK: From the band to a watch


def motion(rows: int = 64) -> torch.Tensor:
    torch.manual_seed(0)
    x = F.avg_pool1d(torch.randn(rows, 9, CONTEXT + 20), 21, 1) * 3
    x[:, 6:9] = F.normalize(x[:, 6:9] + torch.tensor([1.0, 0, 0])[None, :, None], dim=1)
    return x


def test_the_bridge_moves_the_watch_and_not_the_arm():
    x = motion()
    recofit = torch.arange(len(x)) % 2 == 0
    y = phased.bridge(x, recofit, 1.0)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert torch.allclose(y[:, 6:9].norm(dim=1), torch.ones(len(x), CONTEXT), atol=1e-3)
    change = (y - x).flatten(1).norm(dim=1) / x.flatten(1).norm(dim=1)
    assert (change > 0).all() and change.max() < 0.6
    # The band is the one whose place is unsure, so with the same dice it moves further.
    moves = []
    for band in (True, False):
        torch.manual_seed(2)
        moves.append((phased.bridge(x, torch.full((len(x),), band), 1.0) - x).norm())
    assert moves[0] > moves[1]
    assert torch.allclose(phased.bridge(x, recofit, 0.0), x, atol=1e-5)


def test_a_late_gravity_leaves_the_accelerometer_reading_alone():
    x = motion(400)
    x[:, 3:6] = 0  # without turning, moving the watch changes nothing
    x[:, 1] = 0  # and without a sideways pull the strap does not give
    torch.manual_seed(1)
    y = phased.bridge(x, torch.zeros(400, dtype=torch.bool), 1.0)
    # A slip turns all three alike, so lengths tell.
    total = (x[:, :3] + x[:, 6:9]).norm(dim=1)
    assert torch.allclose((y[:, :3] + y[:, 6:9]).norm(dim=1), total, atol=1e-3)
    assert ((y[:, 6:9] - x[:, 6:9]).abs().amax(dim=(1, 2)) > 0.01).float().mean() > 0.3


# MARK: Networks and the bench


def test_a_grown_conformer_starts_out_much_like_the_old_one():
    torch.manual_seed(0)
    model = build_architecture("conv_conformer").eval()
    larger, kwargs = phased.grown(model, {})
    assert kwargs["blocks"] == 4 and len(larger.eval().blocks) == 4
    x = motion(16)[:, :, :WINDOW]
    with torch.no_grad():
        a, b = model.logits(x), larger.logits(x)
    assert F.cosine_similarity(a[1], b[1]).min() > 0.9


def test_soup_is_the_weighted_mean(tmp_path):
    paths = []
    for seed in range(2):
        torch.manual_seed(seed)
        paths.append(tmp_path / f"{seed}.pt")
        save_checkpoint(paths[-1], build_architecture("conv_conformer"), b2.TRAINED_ON, {}, arch="conv_conformer")
    out = tmp_path / "soup.pt"
    phased.soup(argparse.Namespace(checkpoints=paths, weights=[3, 1], activity_shift=-0.5, class_shift="{}", out=out))
    a, b, mean = (load_checkpoint(p)[0].state_dict() for p in (*paths, out))
    assert torch.allclose(mean["classifier.weight"], 0.75 * a["classifier.weight"] + 0.25 * b["classifier.weight"], atol=1e-6)
    assert torch.allclose(mean["activity.2.bias"], 0.75 * a["activity.2.bias"] + 0.25 * b["activity.2.bias"] - 0.5, atol=1e-6)


def test_repeats_turn_the_watch_as_a_whole():
    x = motion(1)[0].T.numpy()
    y = dev.turned(x, 18, -5)
    turn = Rotation.from_euler("xy", [18, -5], degrees=True)
    for k in range(3):
        np.testing.assert_allclose(y[:, 3 * k : 3 * k + 3], turn.apply(x[:, 3 * k : 3 * k + 3]), atol=1e-5)
    assert len(dev.REPEATS) >= max(dev.HEARD.values()) and dev.REPEATS[0] == (0, 0.0, 0.0)
