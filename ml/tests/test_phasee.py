"""Phase E: the physics of a loaded arm, its simulated lifts, and what training does to a window."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.ndimage import uniform_filter1d

from kinetix_ml import synthetic_bootstrap as sim
from kinetix_ml.architectures import build_architecture
from kinetix_ml.architectures.phasee import SUCCESSORS, LoadedArm, successor
from kinetix_ml.datasets import MARGIN, WINDOW, rotate_channels
from kinetix_ml.labels import NULL_INDEX, NUM_CLASSES, UNKNOWN_EXERCISE, index_of
from kinetix_ml.model import EMBEDDING_DIM
from kinetix_ml.train import save_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hillclimb"))
import phasee_corpus  # noqa: E402
import phasee_curriculum as curriculum  # noqa: E402
import train_phasee as phasee  # noqa: E402

SMALL = {
    "conv_conformer": {"width": 32, "blocks": 1, "stem": (16, 24)},
    "physics_se_res2tcn": {"widths": (24, 32, 32), "pooled": 32},
    "dual_branch_tcn": {"micro": 16, "macro": (16, 16, 24), "branch": 24, "rhythm": 16, "lean": True},
}


def windows_of(x: np.ndarray, active: np.ndarray) -> torch.Tensor:
    starts = [s for s in range(0, len(x) - WINDOW + 1, 25) if active[s : s + WINDOW].all()]
    return torch.from_numpy(np.stack([x[s : s + WINDOW].T for s in starts])).float()


@pytest.fixture(scope="module")
def sets():
    return curriculum.loaded_sets(60, 3, "loaded")


# MARK: Networks


@pytest.mark.parametrize("arch", SUCCESSORS)
def test_a_successor_answers_as_its_predecessor_did(arch):
    torch.manual_seed(0)
    before = build_architecture(arch, **SMALL[arch]).eval()
    after, name = successor(arch, SMALL[arch], before.state_dict())
    x = torch.randn(4, 9, WINDOW) * 0.3
    with torch.no_grad():
        for a, b in zip(before(x), after.eval()(x), strict=True):
            assert torch.equal(a, b)
    assert name == SUCCESSORS[arch]
    # And the new inputs can be learned from.
    after.train().logits(x)[0].square().sum().backward()
    first = {"conv_conformer": lambda m: m.stem[0], "physics_se_res2tcn": lambda m: m.stem.branches[0], "dual_branch_tcn": lambda m: m.micro_stem[0]}
    assert first[arch](after).weight.grad[:, -LoadedArm.CHANNELS :].abs().sum() > 0


def test_one_more_block_changes_little_at_first():
    torch.manual_seed(0)
    small = build_architecture("phasee_conformer", **SMALL["conv_conformer"]).eval()
    larger, kwargs = phasee.grown(small, SMALL["conv_conformer"])
    x = torch.randn(4, 9, WINDOW) * 0.3
    with torch.no_grad():
        change = (small(x).embedding * larger.eval()(x).embedding).sum(dim=1)
    assert kwargs["blocks"] == 2 and len(larger.blocks) == 2 and change.min() > 0.95


@pytest.mark.parametrize("arch", SUCCESSORS)
def test_the_watch_can_load_every_family(arch, tmp_path):
    import coremltools as ct

    from kinetix_ml.export_coreml import TOLERANCE, convert, parity, verify_interface

    model = build_architecture(SUCCESSORS[arch], **SMALL[arch]).eval()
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


def test_physics_is_finite_even_when_nothing_moves():
    still = torch.zeros(1, 9, WINDOW)
    still[:, 8] = -1
    x = torch.cat([still, torch.zeros(1, 9, WINDOW), 10 * torch.randn(1, 9, WINDOW)]).requires_grad_()
    y = LoadedArm()(x)
    assert y.shape == (3, LoadedArm.CHANNELS, WINDOW) and y.isfinite().all() and y[:2].abs().max() < 4
    y.sum().backward()
    assert x.grad.isfinite().all()


def test_the_push_of_a_press_shows_through_the_tremor_and_a_pull_up_has_none():
    physics, slow = LoadedArm(), {"pull-up": [], "barbell-overhead-press": []}
    for seed in range(8):
        rng = np.random.default_rng(seed)
        lifter = sim.Lifter.random(rng)
        press = curriculum.unhurried(sim.LIFTS["barbell-overhead-press"], rng)
        for slug, (x, active) in {
            "pull-up": curriculum.pull_ups(lifter, rng, 4),
            "barbell-overhead-press": sim.simulate_set("barbell-overhead-press", lifter, rng, 4, lift=press),
        }.items():
            shaken = curriculum.shake(x, rng)
            assert np.abs(shaken[:, :3] - x[:, :3]).std() > 0.01  # as large as what the hand does
            slow[slug].append(physics(windows_of(shaken, active))[:, 0].square().mean().sqrt().item())
    assert max(slow["pull-up"]) < min(slow["barbell-overhead-press"]) * 1.5
    assert np.mean(slow["pull-up"]) < 0.5 * np.mean(slow["barbell-overhead-press"])


# MARK: Simulated lifts


def test_loaded_sets_could_have_been_recorded(sets):
    recordings, kinds = sets
    labels = [int(r.label[r.active][0]) for r in recordings]
    assert 0.2 < np.mean([y == index_of("pull-up") for y in labels]) < 0.45
    assert 0.1 < np.mean([y == UNKNOWN_EXERCISE for y in labels]) < 0.35
    for r, y, kind in zip(recordings, labels, kinds, strict=True):
        assert np.isfinite(r.channels).all() and r.source == "synthetic"
        assert np.allclose(np.linalg.norm(r.channels[:, 6:9], axis=1), 1, atol=0.01)
        assert set(np.unique(r.label)) <= {NULL_INDEX, y}
        assert (kind in ("getting-ready", "hurried")) == (y != UNKNOWN_EXERCISE)
    again = curriculum.loaded_sets(60, 3, "loaded")[0]
    assert all(np.array_equal(a.channels, b.channels) for a, b in zip(recordings, again, strict=True))


def test_pull_ups_are_slow_and_the_hand_stays_on_the_bar():
    seconds, tilts = [], []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        x, active = curriculum.pull_ups(sim.Lifter.random(rng), rng, 5)
        seconds.append(active.sum() / 50 / 5)
        gravity = x[active, 6:9]
        assert gravity[:, 0].mean() < -0.5  # the hand is above the elbow
        smooth = uniform_filter1d(x[active, :3], 13, axis=0)
        assert np.sqrt((smooth**2).sum(axis=1).mean()) < 0.12
        away = gravity - gravity.mean(axis=0)
        tilts.append(2 * np.degrees(np.linalg.norm(away, axis=1).max()))
    assert 3 < np.median(seconds) < 6 and max(seconds) > 5
    assert 15 < np.median(tilts) < 45


def test_a_set_in_a_hurry_is_quick_and_still_a_set():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        slug, x, active = curriculum.hurried(sim.Lifter.random(rng), rng)
        assert index_of(slug) > 0 and len(x) == len(active) and np.isfinite(x).all()
        assert 8 * 0.5 < active.sum() / 50 < 28 * 1.6
        assert np.allclose(np.linalg.norm(x[:, 6:9], axis=1), 1, atol=0.02)


def test_holding_on_trembles_like_a_set_and_is_none():
    recordings, kinds = curriculum.loaded_rest(48, 0, "rest")
    assert not any(r.active.any() for r in recordings)
    assert {"loaded-hold", "dead-hang", "settling", "getting-ready"} <= set(kinds)
    rough = [np.std(r.channels[:, :3] - uniform_filter1d(r.channels[:, :3], 9, axis=0)) for r in recordings]
    assert np.median(rough) > 0.01


def test_a_hand_on_the_rail_rocks_but_does_not_lift():
    recordings, kinds = curriculum.holding_on(12, 0, "rail")
    assert set(kinds) == {"holding-on"} and not any(r.active.any() for r in recordings)
    for r in recordings:
        gravity = r.channels[:, 6:9]
        assert np.allclose(np.linalg.norm(gravity, axis=1), 1, atol=0.01)
        assert gravity[:, 0].mean() < 0.95  # never as upright as over the floor
        assert np.sqrt((r.channels[:, :3] ** 2).sum(axis=1).mean()) < 0.6


def test_every_unclassed_lift_moves_the_wrist():
    for name, (share, ways) in curriculum.UNCLASSED.items():
        assert share > 0
        for lift in ways:
            rng = np.random.default_rng(0)
            x, active = sim.simulate_set(name, sim.Lifter.random(rng), rng, 4, lift=lift)
            swing = x[active, 6:9].std(axis=0).max() + uniform_filter1d(x[active, :3], 13, axis=0).std(axis=0).max()
            assert swing > 0.02, name


# MARK: Alterations


def test_slowing_down_keeps_the_tremor():
    t = torch.arange(WINDOW + 2 * MARGIN) / 50
    x = torch.zeros(1, 9, len(t))
    x[:, 0] = 0.3 * torch.sin(2 * np.pi * 0.8 * t)
    x[:, 3] = 0.2 * torch.sin(2 * np.pi * 10 * t)
    x[:, 8] = -1
    y = phasee.warped(x, torch.tensor([0.5]))
    assert y[0, 0].abs().max() == pytest.approx(0.3 * 0.25, rel=0.15)  # a movement at half the pace
    assert y[0, 3].std() == pytest.approx(x[0, 3].std().item(), rel=0.2)  # a tremor at its own
    spectrum = torch.fft.rfft(y[0, 3]).abs()
    assert spectrum.argmax().item() * 50 / WINDOW == pytest.approx(10, abs=0.5)


def test_shaking_turns_gravity_the_way_the_gyro_says():
    torch.manual_seed(0)
    x = torch.zeros(16, 9, WINDOW)
    x[:, 7], x[:, 8] = 0.6, -0.8
    chosen = torch.arange(16) % 2 == 0
    y = phasee.shaken(x, torch.zeros_like(x), chosen)
    assert torch.equal(y[~chosen], x[~chosen])
    assert torch.allclose(y[:, 6:9].norm(dim=1), torch.ones(16, WINDOW), atol=1e-4)
    seen = (y[:, 6:9, 2:] - y[:, 6:9, :-2]) * 25
    expected = -torch.linalg.cross(y[:, 3:6, 1:-1], y[:, 6:9, 1:-1], dim=1)
    assert (seen - expected).abs().max() < 0.05
    donors = torch.randn(16, 9, WINDOW) * 0.1
    assert (phasee.shaken(x, donors, chosen)[chosen][:, :3] - y[chosen][:, :3]).std() > 0.03


def test_the_lag_of_the_band_brings_a_curl_to_the_wrist():
    x = torch.zeros(1, 9, 1)
    x[:, 6:9, 0] = torch.tensor([0.16, 0.35, -0.25])  # the mean of RecoFit's training curls
    turned = rotate_channels(x, phasee.about_the_forearm(torch.tensor([88.0])))[0, 6:9, 0]
    assert turned[1] > 0.15 and turned[2] > 0.3 and turned[0] == pytest.approx(0.16, abs=1e-5)


# MARK: Who may be seen


def test_nobody_who_must_stay_out_gets_in(tmp_path, monkeypatch):
    monkeypatch.setattr(phasee_corpus, "CACHE", tmp_path)
    recordings, kinds = curriculum.loaded_rest(2, 0, "applewatch-gym")
    np.savez(phasee_corpus.path_of("rest", "train"), **vars(phasee_corpus.corpus_of(recordings, kinds)))
    with pytest.raises(SystemExit, match="must stay out"):
        phasee_corpus.load("train", "cpu", ("rest",))
    assert "applewatch" not in Path(phasee_corpus.__file__).read_text().replace('("mmfit", "applewatch")', "").replace("Apple Watch", "").lower()
    assert phasee_corpus.SPLITS == ("train", "val")


def test_the_corpus_is_the_same_on_the_gpu_and_in_the_file(tmp_path, monkeypatch, sets):
    monkeypatch.setattr(phasee_corpus, "CACHE", tmp_path)
    monkeypatch.setitem(phasee_corpus.PIECES, "rest", None)
    parts = {"sets": sets, "rest": curriculum.loaded_rest(6, 0, "rest")}
    for name, made in parts.items():
        np.savez(phasee_corpus.path_of(name, "train"), **vars(phasee_corpus.corpus_of(*made)))
    corpus, signal = phasee_corpus.load("train", "cpu", ("sets", "rest"))
    whole = np.concatenate([r.channels for made in parts.values() for r in made[0]])
    assert np.allclose(signal.numpy(), whole, atol=0.01) and len(corpus.group) == 66
    settings = argparse.Namespace(early=2.5, pendulum=2.5, short=2.0, edge=2.5)
    weights = phasee.drawing_weights(corpus, settings)
    assert weights.sum() == pytest.approx(1) and (weights >= 0).all()
    assert weights[corpus.y == NULL_INDEX].sum() > 0.25 and weights[corpus.y == UNKNOWN_EXERCISE].sum() > 0.1


def test_an_average_with_an_older_network_counts_it_as_its_successor(tmp_path):
    torch.manual_seed(1)
    old = build_architecture("conv_conformer", **SMALL["conv_conformer"])
    save_checkpoint(tmp_path / "old.pt", old, {}, {}, arch="conv_conformer", arch_kwargs=SMALL["conv_conformer"])
    new, arch = successor("conv_conformer", SMALL["conv_conformer"], old.state_dict())
    with torch.no_grad():
        new.stem[0].weight += 1
    save_checkpoint(tmp_path / "new.pt", new, {}, {}, arch=arch, arch_kwargs=SMALL["conv_conformer"])
    args = argparse.Namespace(checkpoints=[tmp_path / "old.pt", tmp_path / "new.pt"], weights=[0.75, 0.25], activity_shift=0.5, class_shift="{}", out=tmp_path / "c.pt")
    phasee.soup(args)
    mixed, arch, _ = phasee.open_model(tmp_path / "c.pt")
    assert arch == "phasee_conformer"
    assert torch.allclose(mixed.stem[0].weight, new.stem[0].weight - 0.75, atol=1e-6)
    assert mixed.activity[-1].bias.item() == pytest.approx(new.activity[-1].bias.item() + 0.5, abs=1e-6)
