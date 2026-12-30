"""Phase F: networks that grow without forgetting, strict pull-ups and heavy barbells, and shares that say what they mean."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.ndimage import uniform_filter1d

from kinetix_ml.architectures import build_architecture
from kinetix_ml.architectures.phasef import Stance, fronted, grown
from kinetix_ml.datasets import WINDOW
from kinetix_ml.labels import NULL_INDEX, NUM_CLASSES, UNKNOWN_EXERCISE, index_of
from kinetix_ml.model import EMBEDDING_DIM
from kinetix_ml.train import save_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hillclimb"))
import phasee_corpus  # noqa: E402
import phasef_corpus  # noqa: E402
import phasef_curriculum as curriculum  # noqa: E402
import train_phasef as phasef  # noqa: E402

SMALL = {"widths": (24, 32, 40), "pooled": 32}
LARGER = {
    "phasef_res2tcn": {"widths": (36, 48, 56), "pooled": 48, "stance": 16},
    "phasef_conformer": {"widths": (24, 32, 40), "width": 32, "blocks": 1, "pooled": 48, "stance": 16},
}


@pytest.fixture(scope="module")
def champion():
    torch.manual_seed(0)
    model = build_architecture("phasee_res2tcn", **SMALL)
    model.train()(torch.randn(16, 9, WINDOW) * 0.3)  # so that the running statistics are not all the same
    return model.eval()


# MARK: Networks


def test_a_wider_network_answers_as_the_champion_did(champion):
    torch.manual_seed(1)
    wider = grown(build_architecture("phasef_res2tcn", **LARGER["phasef_res2tcn"]), champion.state_dict()).eval()
    x = torch.randn(8, 9, WINDOW) * 0.3
    with torch.no_grad():
        for a, b in zip(champion.logits(x), wider.logits(x), strict=True):
            assert torch.allclose(a, b, atol=1e-5)
    # And it can put the new room to use.
    wider.train().logits(x)[0].square().sum().backward()
    assert wider.classifier.weight.grad[:, 2 * 48 :].abs().sum() > 0  # the stance
    assert wider.merge[0].weight.grad[:32, 40:56].abs().sum() > 0  # channels that nobody listened to


def test_part_of_the_way_from_the_champion_to_what_grew_out_of_it(champion, tmp_path):
    torch.manual_seed(1)
    save_checkpoint(tmp_path / "old.pt", champion, {}, {}, arch="phasee_res2tcn", arch_kwargs=SMALL)
    wider = grown(build_architecture("phasef_res2tcn", **LARGER["phasef_res2tcn"]), champion.state_dict())
    with torch.no_grad():
        for p in wider.parameters():
            p.add_(0.02 * torch.randn_like(p))
    save_checkpoint(tmp_path / "new.pt", wider, {}, {}, arch="phasef_res2tcn", arch_kwargs=LARGER["phasef_res2tcn"])
    x = torch.randn(8, 9, WINDOW) * 0.3
    with torch.no_grad():
        start, half, end = (phasef.blended(tmp_path / "old.pt", tmp_path / "new.pt", share)[0].logits(x)[0] for share in (0.0, 0.5, 1.0))
        before, after = champion.logits(x)[0], wider.eval().logits(x)[0]
    assert torch.allclose(start, before, atol=1e-5) and torch.allclose(end, after, atol=1e-5)
    assert (half - before).norm() < (after - before).norm()


def test_attention_starts_behind_the_champions_convolutions(champion):
    model = fronted(build_architecture("phasef_conformer", **LARGER["phasef_conformer"]), champion.state_dict()).eval()
    x = torch.randn(4, 9, WINDOW) * 0.3
    with torch.no_grad():
        theirs = champion.late[0](champion.early(champion.stem(champion.physics(x))))
        assert torch.equal(theirs, model.late(model.early(model.stem(model.physics(x)))))


@pytest.mark.parametrize("arch", LARGER)
def test_the_watch_can_load_both(arch, tmp_path):
    import coremltools as ct

    from kinetix_ml.export_coreml import TOLERANCE, convert, parity, verify_interface

    model = build_architecture(arch, **LARGER[arch]).eval()
    path = tmp_path / "Model.mlpackage"
    convert(model).save(str(path))
    loaded = ct.models.MLModel(str(path))
    verify_interface(loaded)
    x = np.random.default_rng(0).normal(0, 0.3, (4, 9, WINDOW)).astype(np.float32)
    x[:, 6:9] /= np.linalg.norm(x[:, 6:9], axis=1, keepdims=True)
    assert max(parity(model, loaded, x).values()) < TOLERANCE
    with torch.no_grad():
        logits, embedding, active = model(torch.from_numpy(x))
    assert logits.shape == (4, NUM_CLASSES) and embedding.shape == (4, EMBEDDING_DIM) and active.shape == (4, 1)


def test_stance_is_finite_and_tells_out_and_back_from_to_and_fro():
    still = torch.zeros(1, 9, WINDOW)
    still[:, 6] = -1
    x = torch.cat([still, torch.zeros(1, 9, WINDOW), 10 * torch.randn(1, 9, WINDOW)]).requires_grad_()
    y = Stance()(x)
    assert y.shape == (3, Stance.SIZE) and y.isfinite().all()
    y.sum().backward()
    assert x.grad.isfinite().all()
    t = torch.linspace(0, 2 * np.pi, WINDOW)
    rep, sway = still.repeat(2, 1, 1)
    rep, sway = rep.clone(), sway.clone()
    rep[7], sway[7] = 0.05 * (1 - torch.cos(t)), 0.05 * torch.sin(t)
    there = Stance()(torch.stack([rep, sway]))[:, 7].detach()  # the middle of the window against its ends
    assert there[0] > 0.5 and there[1].abs() < 0.1


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple's GPU")
@pytest.mark.parametrize("arch", LARGER)
def test_the_gpu_sees_the_same_however_the_samples_lie_in_memory(arch):
    """Validation windows are transposed, those of training are not. Pooling once got the first kind wrong."""
    torch.manual_seed(0)
    model = build_architecture(arch, **LARGER[arch]).eval()
    x = (torch.randn(8, WINDOW, 9) * 0.1 - 0.5).transpose(1, 2)
    with torch.no_grad():
        there = model.logits(x)
        model.to("mps")
        for seen in (x.to("mps"), x.contiguous().to("mps")):
            for a, b in zip(there, model.logits(seen), strict=True):
                assert torch.allclose(a, b.cpu(), atol=1e-4)
    stance = Stance()
    assert torch.allclose(stance(x), stance(x.to("mps")).cpu(), atol=1e-4)


# MARK: Simulated lifts


def tilt(x: np.ndarray) -> float:
    gravity = uniform_filter1d(x[:, 6:9], 9, axis=0)
    away = gravity - gravity.mean(axis=0)
    return float(np.degrees(np.ptp(away @ np.linalg.svd(away, full_matrices=False)[2][0])))


@pytest.mark.parametrize("make", phasef_corpus.MAKERS.values(), ids=phasef_corpus.MAKERS)
def test_every_piece_could_have_been_recorded(make):
    recordings, kinds = make(24, 3, "piece")
    assert len(recordings) == len(kinds) == 24
    for r in recordings:
        assert np.isfinite(r.channels).all() and r.source == "synthetic"
        assert np.allclose(np.linalg.norm(r.channels[:, 6:9], axis=1), 1, atol=0.02)
        assert (r.label[~r.active] == NULL_INDEX).all()
    again = make(24, 3, "piece")[0]
    assert all(np.array_equal(a.channels, b.channels) for a, b in zip(recordings, again, strict=True))


def test_strict_pull_ups_are_slow_and_small_and_the_hand_stays_put():
    recordings, _ = curriculum.strict_pull_ups(80, 5, "strict")
    tilts = [tilt(r.channels[r.active]) for r in recordings]
    assert 7 < np.median(tilts) < 13 and np.percentile(tilts, 10) < 8.5
    assert all(r.channels[r.active, 6].mean() < -0.5 for r in recordings)  # below the bar
    push = [np.sqrt((uniform_filter1d(r.channels[r.active, :3], 13, axis=0) ** 2).sum(axis=1).mean()) for r in recordings]
    assert np.median(push) < 0.05 and np.percentile(push, 10) < 0.01  # some hands are as still as the bar


def test_a_swaying_hang_tilts_as_far_and_is_no_set():
    recordings, kinds = curriculum.swaying_hangs(60, 5, "hangs")
    assert set(kinds) == {"swaying-hang"} and not any(r.active.any() for r in recordings)
    middle = [tilt(r.channels[len(r.channels) // 3 : 2 * len(r.channels) // 3]) for r in recordings]
    assert np.percentile(middle, 85) > 4


def test_heavy_sets_grind_and_come_after_a_setup():
    recordings, _ = curriculum.heavy_sets(80, 5, "heavy")
    labels = [int(r.label[r.active][0]) for r in recordings]
    assert {index_of("barbell-back-squat"), index_of("barbell-deadlift")} <= set(labels)
    assert 0.08 < np.mean([y == UNKNOWN_EXERCISE for y in labels]) < 0.35
    assert np.median([np.flatnonzero(r.active)[0] / 50 for r in recordings]) > 6
    assert not any(r.active.any() for r in curriculum.heavy_setups(12, 5, "setups")[0])


def test_not_every_deadlift_lands_with_a_knock():
    lift = curriculum.sim.LIFTS["barbell-deadlift"]
    knocks = [curriculum.grinding(lift, np.random.default_rng(i)).impact for i in range(200)]
    assert 0.35 < np.mean([k == 0 for k in knocks]) < 0.65 and max(knocks) > 0.5


def test_a_hauled_load_goes_up_and_down_and_the_forearm_hardly_turns():
    for seed in range(20):
        lift = curriculum.hauled(np.random.default_rng(seed))
        low, high = (np.array(p.fore) / np.linalg.norm(p.fore) for p in (lift.start, lift.end))
        assert np.degrees(np.arccos(np.clip(low @ high, -1, 1))) < 23 and -0.66 < lift.start.body[2] < -0.19


# MARK: Shares


def test_a_lift_and_its_twin_come_equally_often_from_the_simulators():
    everywhere, made = {"synthetic", "vgym", "recofit"}, {"synthetic", "vgym"}
    twins = {"barbell-bench-press": "barbell-incline-bench-press", "dumbbell-bicep-curl": "barbell-bicep-curl"}
    present = {index_of(a): everywhere for a in twins} | {index_of(b): made for b in twins.values()}
    present |= {index_of("barbell-overhead-press"): everywhere, index_of("pull-up"): made}
    shares = phasef.shares_of(present)
    assert sum(shares.values()) == pytest.approx(1)
    for a, b in twins.items():
        for source in made:
            assert shares[index_of(a), source] == pytest.approx(shares[index_of(b), source])
        assert shares[index_of(a), "recofit"] > 0
    pulls = sum(v for (label, _), v in shares.items() if label == index_of("pull-up"))
    assert pulls > 4 * shares[index_of("barbell-overhead-press"), "recofit"]


def settings(**changes) -> argparse.Namespace:
    given = {"early": 2.5, "pendulum": 2.5, "short": 2.0, "edge": 2.5, "strict": 0.5, "heavy": 1.0, "pulls": 2.0, "bridge": 0.5, "loaded": 0.6, "slow": 0.35,
             "quick": 0.12, "bench_tilt": 4.5, "shallowest": 6.5, "same": False, "rest": phasef.NULL_SHARE, "unnamed": phasef.UNKNOWN_SHARE}  # fmt: skip
    return argparse.Namespace(**given | changes)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    folder, before = tmp_path_factory.mktemp("phasef"), phasee_corpus.CACHE
    phasee_corpus.CACHE = folder
    try:
        for name, make in phasef_corpus.MAKERS.items():
            np.savez(phasee_corpus.path_of(name, "train"), **vars(phasee_corpus.corpus_of(*make(20, 0, f"synthetic-{name}-train"))))
        yield phasee_corpus.load("train", "cpu", tuple(phasef_corpus.MAKERS))
    finally:
        phasee_corpus.CACHE = before


def test_rest_and_lifts_get_the_shares_that_are_written_down(corpus):
    weights = phasef.drawing_weights(corpus[0], settings())
    assert weights.sum() == pytest.approx(1) and (weights >= 0).all()
    rest = weights[corpus[0].y == NULL_INDEX].sum()
    assert rest == pytest.approx(phasef.NULL_SHARE, rel=0.01)
    assert weights[corpus[0].y == UNKNOWN_EXERCISE].sum() == pytest.approx(phasef.UNKNOWN_SHARE, rel=0.01)
    alone = phasef.told_only(corpus[0], settings())
    assert alone.all()  # nothing here is known to an older committee
    assert 0 < phasef.told_only(corpus[0], settings(same=True)).mean() < 1


def test_strict_pull_ups_are_not_scaled(corpus):
    from train_phasee import Cutter

    bank, signal = corpus
    args = settings(loaded=0.0, bridge=0.0, slow=0.0)
    alter = phasef.Alteration.__new__(phasef.Alteration)
    donors = np.flatnonzero(bank.lifting >= 0.98)
    phasef.Alteration.__init__(alter, bank, Cutter(bank, signal, "cpu"), np.random.default_rng(0), args, "cpu")
    alter.donors = donors
    rows = np.flatnonzero(phasef.made_by(bank, "synthetic-strict") & (bank.lifting >= 0.98))[:256]
    y = torch.full((len(rows),), index_of("pull-up"))
    torch.manual_seed(0)
    seen, _, planted, slow = alter(rows, bank.start[rows], y, torch.ones(len(rows)))
    assert planted.all() and not slow.any() and seen.isfinite().all()
    before = phasef.b1.tilt_degrees(alter.cutter(bank.start[rows], rows, context=False))
    after = phasef.b1.tilt_degrees(seen)
    assert after.median() == pytest.approx(before.median().item(), rel=0.35)


def test_nobody_who_must_stay_out_gets_in():
    text = Path(phasef_corpus.__file__).read_text() + Path(curriculum.__file__).read_text()
    assert "mmfit" not in text.lower() and "applewatch" not in text.lower() and "_test" not in text
    assert set(phasee_corpus.PIECES) < set(phasef_corpus.PIECES)
