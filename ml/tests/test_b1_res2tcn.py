"""The physics-informed SE-Res2TCN: its interface, its physics, its checkpoint and its Core ML package."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from kinetix_ml.architectures import ARCHITECTURES, build_architecture, discover_architectures
from kinetix_ml.architectures.physics_se_res2tcn import PHYSICS_CHANNELS, PhysicsSERes2TCN, PhysicsStem
from kinetix_ml.datasets import rotate_channels, rotation_matrices
from kinetix_ml.labels import ML_ROOT, NUM_CLASSES
from kinetix_ml.model import DEFAULT_MEAN, DEFAULT_STD, EMBEDDING_DIM, parameter_count
from kinetix_ml.train import load_checkpoint, save_checkpoint

NAME = "physics_se_res2tcn"
CANDIDATE = ML_ROOT / "hillclimb/candidates/b1_res2tcn.pt"
MAX_MEGABYTES, TOLERANCE = 3.5, 1e-2


@pytest.fixture(scope="module")
def windows() -> torch.Tensor:
    """Smooth made-up motion in raw units, some of it perfectly still."""
    rng = np.random.default_rng(3)
    t = np.arange(128) / 50
    x = np.zeros((16, 9, 128), np.float32)
    for i in range(16):
        down = rng.normal(size=3)
        x[i, 6:9] = (down / np.linalg.norm(down))[:, None]
        if i % 4:  # every fourth one is a watch on a table
            waves = rng.uniform(0.3, 6, (6, 1)) * t + rng.uniform(0, 6, (6, 1))
            x[i, :6] = np.sin(2 * np.pi * waves) * rng.uniform([0.02] * 3 + [0.1] * 3, [1] * 3 + [5] * 3)[:, None]
            x[i, 6:9] += 0.2 * np.sin(2 * np.pi * waves[:3])
            x[i, 6:9] /= np.linalg.norm(x[i, 6:9], axis=0)
    return torch.from_numpy(x)


@pytest.fixture(scope="module")
def model() -> PhysicsSERes2TCN:
    torch.manual_seed(0)
    return build_architecture(NAME).eval()


def test_is_registered():
    discover_architectures()
    assert ARCHITECTURES[NAME] is PhysicsSERes2TCN


def test_outputs_keep_the_watch_contract(model, windows):
    with torch.no_grad():
        out = model(windows)
    assert out._fields == ("class_logits", "embedding", "active_prob")
    assert out.class_logits.shape == (16, NUM_CLASSES)
    assert out.embedding.shape == (16, EMBEDDING_DIM)
    assert out.active_prob.shape == (16, 1)
    assert all(torch.isfinite(o).all() for o in out)
    assert torch.allclose(out.embedding.norm(dim=1), torch.ones(16), atol=1e-4)
    assert ((out.active_prob >= 0) & (out.active_prob <= 1)).all()
    assert 600_000 <= parameter_count(model) <= 1_100_000


def test_one_window_gives_the_same_answer_as_a_batch(model, windows):
    with torch.no_grad():
        together, alone = model(windows), model(windows[5:6])
    for a, b in zip(together, alone, strict=True):
        assert torch.allclose(a[5:6], b, atol=1e-5)


def test_training_heads_do_not_change_what_ships(model, windows):
    with torch.no_grad():
        (logits, embedding, activity), extra = model.forward_with_aux(windows)
        out = model(windows)
    assert extra.fixed_hand_logit.shape == extra.tilt.shape == (16, 1)
    assert torch.equal(logits, out.class_logits) and torch.equal(embedding, out.embedding)
    assert torch.equal(torch.sigmoid(activity), out.active_prob)


def test_every_weight_learns(windows):
    model = build_architecture(NAME, drop_path=0.0).train()
    keep = torch.ones(16, 1, 128)
    keep[:, :, 40:60] = 0
    (logits, embedding, activity), extra = model.forward_with_aux(windows, keep)
    # A plain sum of the embedding's squares is always one and would teach the projector nothing.
    loss = logits.square().mean() + (embedding @ embedding.T).square().mean() + activity.square().mean()
    (loss + extra.fixed_hand_logit.square().mean() + extra.tilt.square().mean()).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing


def test_physics_matches_the_formulas(windows):
    stem = PhysicsStem(DEFAULT_MEAN, DEFAULT_STD)
    features = stem(windows)
    assert features.shape == (16, PHYSICS_CHANNELS, 128)
    a, w, g = windows[:, 0:3], windows[:, 3:6], windows[:, 6:9]
    invariants = features[:, 27:]
    vertical = (a * g).sum(dim=1)
    assert torch.allclose(invariants[:, 0], torch.tanh(vertical / 0.3), atol=1e-5)
    across = (a - vertical[:, None] * g).norm(dim=1)
    assert torch.allclose(invariants[:, 1], torch.tanh(across / 0.3), atol=5e-3)
    assert torch.allclose(invariants[:, 3:6], torch.tanh(torch.linalg.cross(w, g, dim=1) / 0.5), atol=1e-5)
    # A watch on a table shows nothing but gravity.
    assert features[0, 9:26].abs().max() < 1e-6 and features[0, 27:].abs().max() < 0.02


def test_scalar_invariants_do_not_care_how_the_watch_sits(windows):
    stem = PhysicsStem(DEFAULT_MEAN, DEFAULT_STD)
    turn = rotation_matrices(torch.tensor([[0.4, -0.2, 0.3]])).expand(16, 3, 3)
    before, after = stem(windows)[:, 27:], stem(rotate_channels(windows, turn))[:, 27:]
    for channel in (0, 1, 2, 6):  # vertical, across, spin, displacement
        assert torch.allclose(before[:, channel], after[:, channel], atol=1e-3)


def test_checkpoint_round_trip(model, windows, tmp_path: Path):
    path = tmp_path / "b1.pt"
    kwargs = {"mean": list(DEFAULT_MEAN), "std": [2 * s for s in DEFAULT_STD]}
    torch.manual_seed(1)
    trained = build_architecture(NAME, **kwargs).eval()
    save_checkpoint(path, trained, {"seed": 0}, {}, arch=NAME, arch_kwargs=kwargs)
    loaded, checkpoint = load_checkpoint(path)
    assert isinstance(loaded, PhysicsSERes2TCN) and not loaded.training
    assert checkpoint["arch"] == NAME
    with torch.no_grad():
        for a, b in zip(trained(windows), loaded(windows), strict=True):
            assert torch.equal(a, b)


def _check_package(model: torch.nn.Module, windows: torch.Tensor, folder: Path) -> None:
    ct = pytest.importorskip("coremltools")
    from kinetix_ml.export_coreml import convert, package_size, parity, verify_interface

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        converted = convert(model, "test")
    verify_interface(converted)
    package = folder / "ExerciseEncoder.mlpackage"
    converted.save(str(package))
    assert package_size(package) / 1e6 <= MAX_MEGABYTES
    differences = parity(model, ct.models.MLModel(str(package)), windows.numpy())
    assert max(differences.values()) < TOLERANCE, differences


def test_core_ml_agrees_with_pytorch(model, windows, tmp_path: Path):
    _check_package(model, windows, tmp_path)


@pytest.mark.skipif(not CANDIDATE.exists(), reason="no trained candidate here")
def test_trained_candidate_may_ship(windows, tmp_path: Path):
    model, checkpoint = load_checkpoint(CANDIDATE)
    assert checkpoint["arch"] == NAME
    assert not checkpoint["data"].get("mmfit"), "MM-Fit is the blind test"
    assert checkpoint["data"]["seed"] == 0, "another seed puts RecoFit's test people into training"
    _check_package(model, windows, tmp_path)
