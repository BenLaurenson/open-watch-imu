"""The dual-branch network: what the watch needs from it, and what its training must never do."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from kinetix_ml.architectures import ARCHITECTURES, build_architecture, discover_architectures
from kinetix_ml.architectures.dual_branch_tcn import LAGS, MACRO_CHANNELS, MICRO_CHANNELS, DualBranchTCN
from kinetix_ml.datasets import CONTEXT, MARGIN, WINDOW, Recording
from kinetix_ml.labels import ML_ROOT, NULL_INDEX, NUM_CLASSES, UNKNOWN_EXERCISE, index_of
from kinetix_ml.model import EMBEDDING_DIM, EncoderOutput
from kinetix_ml.train import load_checkpoint, save_checkpoint

HILLCLIMB = ML_ROOT / "hillclimb"
CANDIDATE = HILLCLIMB / "candidates/b3_dual_branch.pt"
sys.path.insert(0, str(HILLCLIMB))

import train_b3_dual_branch as b3


def swing(degrees: float, period: float, count: int = WINDOW, axis: int = 1, noise: float = 0.0) -> np.ndarray:
    """`[count, 9]`: a hanging forearm that tilts over a hand that stays put, without any other motion."""
    t = np.arange(count) / 50
    angle = np.deg2rad(degrees) / 2 * np.sin(2 * np.pi * t / period)
    x = np.zeros((count, 9), np.float32)
    x[:, 6], x[:, 6 + axis] = -np.cos(angle), np.sin(angle)
    x[:, 3 + (3 - axis)] = np.gradient(angle, 1 / 50)
    return x + np.random.default_rng(0).normal(0, 1, x.shape).astype(np.float32) * noise


def windows(count: int = 6) -> torch.Tensor:
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.4, (count, 9, WINDOW)).astype(np.float32)
    x[:, 6:9] += rng.normal(0, 1, (count, 3, 1))
    x[:, 6:9] /= np.linalg.norm(x[:, 6:9], axis=1, keepdims=True)
    return torch.from_numpy(x)


@pytest.fixture(scope="module")
def trained() -> tuple[DualBranchTCN, dict]:
    """The candidate when there is one, otherwise fresh weights, and how to build it. Both keep every promise."""
    if CANDIDATE.exists():
        found, checkpoint = load_checkpoint(CANDIDATE)
        return found, checkpoint["arch_kwargs"]
    torch.manual_seed(0)
    fresh = build_architecture("dual_branch_tcn", **b3.LEAN)
    fresh.train()
    for _ in range(3):  # so that batch statistics are not the initial ones
        fresh(windows(32))
    return fresh.eval(), b3.LEAN


@pytest.fixture(scope="module")
def model(trained) -> DualBranchTCN:
    return trained[0]


# MARK: Network


def test_is_registered():
    discover_architectures()
    assert ARCHITECTURES["dual_branch_tcn"] is DualBranchTCN
    assert isinstance(build_architecture("dual_branch_tcn"), DualBranchTCN)


def test_outputs_follow_the_watch_contract(model):
    with torch.no_grad():
        out = model(windows(5))
    assert isinstance(out, EncoderOutput)
    assert out.class_logits.shape == (5, NUM_CLASSES)
    assert out.embedding.shape == (5, EMBEDDING_DIM)
    assert out.active_prob.shape == (5, 1)
    assert torch.allclose(out.embedding.norm(dim=1), torch.ones(5), atol=1e-4)
    assert ((out.active_prob >= 0) & (out.active_prob <= 1)).all()


def test_logits_and_forward_agree(model):
    x = windows(4)
    with torch.no_grad():
        logits, embedding, activity = model.logits(x)
        out = model(x)
        (again, _, _), alone = model.logits_with_specialists(x)
    assert torch.allclose(out.class_logits, logits)
    assert torch.allclose(out.embedding, embedding)
    assert torch.allclose(out.active_prob, torch.sigmoid(activity))
    assert torch.allclose(again, logits)
    assert [a.shape for a in alone] == [(4, NUM_CLASSES + 1)] * 3


@pytest.mark.parametrize("kwargs", [{}, b3.LEAN])
def test_every_branch_learns(kwargs):
    torch.manual_seed(0)
    fresh = build_architecture("dual_branch_tcn", **kwargs)
    logits, embedding, activity = fresh.logits(windows(8))
    (logits.square().mean() + embedding[:, 0].sum() + activity.sum()).backward()
    for part in (fresh.micro_stem, fresh.macro_stem, fresh.rhythm, fresh.gate, fresh.micro_pool, fresh.macro_pool):
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in part.parameters() if p.ndim > 1)


@pytest.mark.parametrize(
    "x", [np.zeros((WINDOW, 9)), swing(0, 2), np.tile([8.0, -8, 8, 30, -30, 30, 0, 0, 1], (WINDOW, 1))]
)
def test_extreme_windows_stay_finite(model, x):
    with torch.no_grad():
        out = model(torch.from_numpy(x.T[None].astype(np.float32).copy()))
    assert all(torch.isfinite(o).all() for o in out)


def test_the_micro_branch_sees_a_six_degree_pull_up(model):
    x = torch.from_numpy(swing(6, 2.5).T[None].copy())
    micro, macro = model.views(x)
    assert micro.shape == (1, MICRO_CHANNELS, WINDOW) and macro.shape == (1, MACRO_CHANNELS, WINDOW)
    # Gravity moves by 0.1 g from end to end. Magnified it fills most of the range, in ordinary units very little.
    assert float(micro[0, 4].max() - micro[0, 4].min()) > 1.5
    assert float(macro[0, 7].max() - macro[0, 7].min()) < 0.4


def test_rhythm_peaks_at_the_period_of_the_motion(model):
    period = LAGS[9] / 25
    with torch.no_grad():
        numbers = model.rhythm.describe(torch.from_numpy(swing(8, period, noise=1e-3).T[None].copy()))[0]
    assert len(numbers) == model.rhythm.COUNT
    by_lag = numbers[28 : 28 + 9 * len(LAGS)].view(len(LAGS), 9)[:, 7]  # gravity's Y, where this tilt shows
    assert by_lag[3:].argmax() + 3 == 9  # shorter lags still overlap themselves
    assert by_lag[9] > 0.6 and by_lag[4] < -0.6


# MARK: Checkpoint and Core ML


def test_checkpoint_round_trip(trained, tmp_path):
    model, kwargs = trained
    save_checkpoint(tmp_path / "m.pt", model, {"seed": 0}, {}, arch="dual_branch_tcn", arch_kwargs=kwargs)
    loaded, checkpoint = load_checkpoint(tmp_path / "m.pt")
    assert checkpoint["arch"] == "dual_branch_tcn" and not loaded.training
    x = windows(3)
    with torch.no_grad():
        for a, b in zip(model(x), loaded(x), strict=True):
            assert torch.equal(a, b)


def test_core_ml_package_matches(model, tmp_path):
    import coremltools as ct

    from kinetix_ml.export_coreml import TOLERANCE, convert, package_size, parity, verify_interface

    converted = convert(model, "test")
    verify_interface(converted)
    package = tmp_path / "ExerciseEncoder.mlpackage"
    converted.save(str(package))
    assert package_size(package) < 2.5e6
    saved = ct.models.MLModel(str(package))
    probes = [*windows(12).numpy(), swing(6, 3, noise=2e-3).T, swing(3, 2.4, noise=2e-3).T, np.zeros((9, WINDOW))]
    assert max(parity(model, saved, np.stack(probes)).values()) < TOLERANCE


def test_candidate_never_saw_held_out_people():
    if not CANDIDATE.exists():
        pytest.skip("no candidate yet")
    data = torch.load(CANDIDATE, map_location="cpu", weights_only=True)["data"]
    assert not data["mmfit"]
    assert data["seed"] == 0  # any other divides RecoFit differently than the benchmark


# MARK: Training


def _store() -> b3.Store:
    channels = swing(20, 2, 600)
    active = np.zeros(600, bool)
    active[200:500] = True
    lift = Recording(channels, np.where(active, index_of("pull-up"), 0), active, "vgym-lifter-1", "vgym")
    rest = Recording.uniform(channels, NULL_INDEX, False, "wisdm-1", "wisdm")
    odd = Recording.uniform(channels, UNKNOWN_EXERCISE, True, "realdisp-1", "realdisp")
    return b3.Store.build([lift, rest, odd], ["vgym/pull-up/chin-up", "wisdm/null", "realdisp/unknown"], hop=10)


def test_store_labels_windows_by_their_share_of_lifting():
    store = _store()
    lift = store.recording == 0
    assert (store.y[lift & (store.active >= 0.5)] == index_of("pull-up")).all()
    assert (store.y[lift & (store.active <= 0.2)] == NULL_INDEX).all()
    assert (store.y[lift & (store.active > 0.2) & (store.active < 0.5)] == UNKNOWN_EXERCISE).all()
    assert (store.y[store.recording == 1] == NULL_INDEX).all()
    # Every window, with its margins, lies inside its own recording.
    first = np.flatnonzero(np.diff(store.recording, prepend=-1))
    assert store.start[first].tolist() == [0, 600 + 2 * MARGIN, 2 * (600 + 2 * MARGIN)]
    assert store.start.max() + CONTEXT <= len(store.signal)


def test_sampling_weights_are_a_distribution():
    store = _store()
    weights = b3.sampling_weights(store)
    assert weights.sum() == pytest.approx(1)
    assert (weights >= 0).all()
    assert weights[store.y == NULL_INDEX].sum() > weights[store.y == UNKNOWN_EXERCISE].sum()


def test_still_moments_of_a_set_are_not_trusted():
    channels = np.concatenate([swing(0, 2, 200, noise=1e-3), swing(20, 2, 600, noise=1e-3)])
    recording = Recording.uniform(channels, index_of("push-up"), True, "recofit-1", "recofit")
    store = b3.Store.build([recording], ["recofit/push-up"], hop=10)
    assert not store.trusted[store.start < 60].any()
    assert store.trusted[store.start > 250].all()
    assert b3.sampling_weights(store)[~store.trusted].sum() == 0


def test_tilt_is_measured_from_end_to_end():
    recording = Recording.uniform(swing(20, 2, 600), index_of("push-up"), True, "a", "vgym")
    assert b3.tilt_of(recording) == pytest.approx(20, abs=1)
    assert b3.tilt_of(Recording.uniform(swing(20, 2, 600), NULL_INDEX, False, "a", "vgym")) == 0


def test_test_people_cannot_be_loaded():
    with pytest.raises(ValueError):
        b3.load_split("test", [], [], {})


def test_unsettled_holds_are_rest_and_shallow_sets_are_not():
    recordings, names, holds = b3.simulate_supported_extremes(15, seed=0)
    assert len(recordings) == len(names) == len(holds) <= 15
    for r, name, hold in zip(recordings, names, holds, strict=True):
        assert np.isfinite(r.channels).all()
        assert np.allclose(np.linalg.norm(r.channels[:, 6:9], axis=1), 1, atol=1e-3)
        assert r.active.any() == name.endswith("shallow") == (hold is None)
        assert hold is not None or b3.tilt_of(r) >= b3.SMALLEST_REP
    store = b3.Store.build(recordings, names, 25, holds)
    assert store.hold.any() and not (store.hold & (store.active > 0)).any()


def test_wavering_keeps_gyro_and_gravity_in_step():
    torch.manual_seed(0)
    x = torch.zeros(16, 9, WINDOW)
    x[:, 6] = 1.0
    moved = b3.unsteady(x, share=1.0, most=2.0)
    assert torch.allclose(moved[:, 6:9].norm(dim=1), torch.ones(16, WINDOW), atol=1e-4)
    # Core Motion's gravity turns against the watch: dg/dt = -w x g.
    change = (moved[:, 6:9, 2:] - moved[:, 6:9, :-2]) * 25
    expected = -torch.linalg.cross(moved[:, 3:6, 1:-1], moved[:, 6:9, 1:-1], dim=1)
    assert (change - expected).abs().max() < 0.03 and expected.abs().max() > 0.1


def test_augmentations_keep_gravity_a_direction():
    torch.manual_seed(0)
    x = torch.from_numpy(np.stack([swing(25, 2, CONTEXT, noise=1e-3).T] * 64).copy())
    y = torch.full((64,), index_of("pull-up"))
    no, whole = torch.zeros(64, dtype=torch.bool), torch.full((64,), 25.0)
    shrunk = b3.shrink_supported(x, whole, y, no, share=1.0)
    assert torch.allclose(shrunk[:, 6:9].norm(dim=1), torch.ones(64, CONTEXT), atol=1e-3)
    tilt = (shrunk[:, 7].amax(dim=1) - shrunk[:, 7].amin(dim=1)).rad2deg()
    assert tilt.min() > b3.SMALLEST_PULL_UP - 0.5 and tilt.max() < 27 and tilt.min() < 9
    same = b3.shrink_supported(x, whole, torch.full((64,), index_of("dumbbell-fly")), no, 1.0)
    assert torch.allclose(same[:, :6], x[:, :6], atol=1e-5)

    cut = x[:, :, MARGIN : MARGIN + WINDOW]
    for changed in (b3.blur(cut, 1.0), b3.bridge_gaps(cut, 1.0), b3.blend(cut, y, torch.ones(64), no, 1.0)):
        assert changed.shape == cut.shape and torch.isfinite(changed).all()
        assert torch.allclose(changed[:, 6:9].norm(dim=1), torch.ones(64, WINDOW), atol=0.05)
    back = b3.play_backwards(cut, y, share=1.0)
    assert torch.equal(back[:, 6:9], cut[:, 6:9].flip(2)) and torch.equal(back[:, 3:6], -cut[:, 3:6].flip(2))
    assert torch.equal(b3.play_backwards(cut, torch.full((64,), index_of("kettlebell-swing")), share=1.0), cut)


def test_pauses_in_strict_sets_do_not_count():
    x = torch.from_numpy(np.stack([swing(1, 2).T, swing(12, 2).T, swing(1, 2).T]).copy())
    weight = b3.telling(x, torch.tensor([True, True, False]))
    assert weight.tolist() == pytest.approx([0, 1, 1])
    planted = torch.ones(3, dtype=torch.bool)
    assert torch.equal(b3.blend(x, torch.full((3,), index_of("pull-up")), torch.ones(3), planted, 1.0)[:, :6], x[:, :6])


def test_contrastive_loss_rewards_clusters():
    y = torch.tensor([1, 1, 2, 2, 0, UNKNOWN_EXERCISE])
    pairs = b3.hardness()
    good = torch.nn.functional.one_hot(torch.tensor([0, 0, 1, 1, 2, 3]), 8).float()
    bad = torch.nn.functional.one_hot(torch.tensor([0, 1, 0, 1, 2, 3]), 8).float()
    assert b3.contrastive_loss(good, y, pairs) < b3.contrastive_loss(bad, y, pairs)
    assert torch.equal(pairs, pairs.T)


def test_only_owned_files_are_written():
    assert b3.CACHE == Path("/tmp/kinetix-b3")
