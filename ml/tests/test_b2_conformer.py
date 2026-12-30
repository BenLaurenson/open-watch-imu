"""The Conv-Conformer keeps to the watch's interface, and its Core ML package says what PyTorch says."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import pytest
import torch

from kinetix_ml.architectures import build_architecture
from kinetix_ml.architectures.conv_conformer import ENRICHED_CHANNELS, ConvConformer, PhysicsFeatures
from kinetix_ml.datasets import CONTEXT, move_along_forearm, rotate_channels, rotation_matrices
from kinetix_ml.export_coreml import convert, package_size, parity, verify_interface
from kinetix_ml.labels import CLASS_LABELS, NUM_CLASSES, UNKNOWN_EXERCISE, index_of
from kinetix_ml.synthetic_bootstrap import simulate_recordings
from kinetix_ml.train import load_checkpoint, save_checkpoint

HILLCLIMB = Path(__file__).resolve().parents[1] / "hillclimb"
CANDIDATE = HILLCLIMB / "candidates/b2_conformer.pt"
sys.path.insert(0, str(HILLCLIMB))
import train_b2_conformer as trainer  # noqa: E402


@pytest.fixture(scope="module")
def recordings():
    return simulate_recordings(1, seed=4321)


@pytest.fixture(scope="module")
def windows(recordings) -> np.ndarray:
    """`[48, 9, 128]` of lifting and rest."""
    bank = trainer.bank_of(recordings)
    rows = np.linspace(0, len(bank) - 1, 48).astype(int)
    return trainer.Cutter(bank, "cpu")(bank.start[rows], rows, context=False).numpy()


def fresh(**kwargs) -> ConvConformer:
    torch.manual_seed(0)
    return build_architecture("conv_conformer", **kwargs).eval()


# MARK: Architecture


def test_registered_and_shaped_like_the_watch_expects(windows):
    model = fresh()
    assert isinstance(model, ConvConformer)
    out = model(torch.from_numpy(windows))
    assert out.class_logits.shape == (len(windows), NUM_CLASSES)
    assert out.embedding.shape == (len(windows), 64)
    assert out.active_prob.shape == (len(windows), 1)
    assert torch.allclose(out.embedding.norm(dim=1), torch.ones(len(windows)), atol=1e-4)
    assert ((out.active_prob >= 0) & (out.active_prob <= 1)).all()
    logits, embedding, activity = model.logits(torch.from_numpy(windows))
    assert torch.equal(logits, out.class_logits) and torch.equal(embedding, out.embedding)
    assert torch.allclose(torch.sigmoid(activity), out.active_prob)


def test_windows_do_not_influence_each_other(windows):
    model, x = fresh(), torch.from_numpy(windows[:6])
    together = model(x)
    alone = [model(w[None]) for w in x]
    for name in ("class_logits", "embedding", "active_prob"):
        assert torch.allclose(getattr(together, name), torch.cat([getattr(a, name) for a in alone]), atol=1e-4)


def test_flat_and_empty_signals_stay_finite():
    model = fresh()
    still = torch.zeros(2, 9, 128)
    still[1, 6] = 1.0
    assert all(torch.isfinite(o).all() for o in model(still))


def test_a_turned_watch_reads_the_same_along_and_across_gravity(windows):
    enrich, x = PhysicsFeatures((0.0,) * 9, (1.0,) * 9), torch.from_numpy(windows)
    turned = rotate_channels(x, rotation_matrices(torch.tensor([[0.6, 0.0, 0.0]]).repeat(len(x), 1)))
    plain, after = enrich(x), enrich(turned)
    assert plain.shape[1] == ENRICHED_CHANNELS
    assert torch.allclose(plain[:, -6:-3], after[:, -6:-3], atol=1e-3)


def test_checkpoint_round_trip(tmp_path, windows):
    kwargs = {"blocks": 2, "mean": [0.1] * 9, "std": [0.5] * 9}
    model = fresh(**kwargs)
    save_checkpoint(tmp_path / "m.pt", model, trainer.TRAINED_ON, {}, arch="conv_conformer", arch_kwargs=kwargs)
    loaded, checkpoint = load_checkpoint(tmp_path / "m.pt")
    assert checkpoint["arch"] == "conv_conformer"
    assert checkpoint["data"]["seed"] == 0 and not checkpoint["data"]["mmfit"]
    x = torch.from_numpy(windows)
    assert torch.equal(model(x).class_logits, loaded(x).class_logits)


# MARK: Core ML


def check_package(model, windows: np.ndarray, folder: Path) -> None:
    converted = convert(model)
    verify_interface(converted)
    path = folder / "ExerciseEncoder.mlpackage"
    converted.save(str(path))
    assert package_size(path) <= 2.5e6
    differences = parity(model, ct.models.MLModel(str(path)), windows)
    assert max(differences.values()) < 0.01, differences


def test_core_ml_export_matches_pytorch(tmp_path, windows):
    check_package(fresh(), windows, tmp_path)


@pytest.mark.skipif(not CANDIDATE.exists(), reason="the candidate has not been trained here")
def test_the_candidate_is_clean_and_matches_its_package(tmp_path, windows):
    model, checkpoint = load_checkpoint(CANDIDATE)
    assert checkpoint["arch"] == "conv_conformer" and checkpoint["labels"] == list(CLASS_LABELS)
    assert not checkpoint["data"].get("mmfit") and checkpoint["data"]["seed"] == 0
    check_package(model, windows, tmp_path)


# MARK: Training data


def test_bank_labels_and_edges(recordings):
    bank = trainer.bank_of(recordings)
    assert (bank.start >= bank.low).all() and (bank.start + 128 <= bank.high).all()
    row = int(np.flatnonzero((bank.label == index_of("push-up")) & (bank.lifting == 1))[0])
    recording = recordings[bank.recording[row]]
    offset = bank.start[row] - bank.low[row]
    cut = trainer.Cutter(bank, "cpu")
    x = cut(bank.start[[row]], np.array([row]), context=False)[0].numpy()
    assert np.allclose(x, recording.channels[offset : offset + 128].T, atol=0.01)
    # At the start of a recording the margin repeats the first sample and never reaches into the one before.
    first = int(np.flatnonzero(bank.start == bank.low)[1])
    assert np.allclose(cut(bank.start[[first]], np.array([first]))[0, :, :20], recordings[1].channels[0][:, None], atol=0.01)


def test_drawing_never_leaves_a_recording(recordings):
    bank = trainer.bank_of(recordings)
    row, start, y, lifting = trainer.Drawer(bank, np.random.default_rng(0))(4000)
    assert (start >= bank.low[row]).all() and (start + 128 <= bank.high[row]).all()
    assert ((y == 0) | (lifting >= 0.5)).all()
    assert set(np.unique(y)) == set(range(NUM_CLASSES))


def test_exercise_without_a_class_is_only_taught_not_to_be_null(recordings):
    bank = trainer.bank_of(recordings)
    rows = np.flatnonzero(bank.lifting == 1)[:8]
    x = trainer.Cutter(bank, "cpu")(bank.start[rows], rows, context=False)
    settings = argparse.Namespace(trust=0, match=0, blend=0, smoothing=0, margin=0, focal=1, null_weight=1, temperature=0.1)
    unknown = torch.full((8,), UNKNOWN_EXERCISE)
    table = trainer.likeness("cpu", 2.0)

    def loss_with(label: int) -> dict[str, torch.Tensor]:
        model = fresh()
        with torch.no_grad():
            model.classifier.bias[label] = 50.0
        return trainer.losses(model, [], x, unknown, torch.ones(8), table, settings)

    assert loss_with(0)["nameless"] > 3
    assert loss_with(7)["nameless"] < 0.1 and loss_with(26)["nameless"] < 0.1


def test_moving_the_watch_agrees_with_the_loader(windows):
    x = torch.from_numpy(windows)
    moved = trainer.move_watch(x, torch.full((len(x),), 0.05)).numpy()
    for before, after in zip(windows, moved, strict=True):
        reference = move_along_forearm((before[:3] + before[6:9]).T, before[3:6].T, 0.05).T - before[6:9]
        change, expected = (after - before)[:3, 8:-8], (reference - before[:3])[:, 8:-8]
        assert np.abs(change - expected).max() <= 0.35 * np.abs(expected).max() + 0.01


def test_alterations_keep_gravity_a_unit_vector(recordings):
    bank = trainer.bank_of(recordings)
    row, start, y, _ = trainer.Drawer(bank, np.random.default_rng(0))(256)
    x = trainer.Cutter(bank, "cpu")(start, row)
    assert x.shape[-1] == CONTEXT
    small = trainer.shrink(x, torch.full((len(x),), 0.5))
    assert torch.allclose(small[:, 6:9].norm(dim=1), torch.ones(256, CONTEXT), atol=1e-2)
    guessed = trainer.misjudge_gravity(x, torch.full((len(x),), 0.4))
    assert torch.allclose(guessed[:, :3] + guessed[:, 6:9], x[:, :3] + x[:, 6:9], atol=1e-3)
    assert torch.allclose(guessed[:, 6:9].norm(dim=1), torch.ones(256, CONTEXT), atol=1e-3)
    mixed = trainer.hide_time(trainer.mix(x[:, :, 20:148], torch.from_numpy(y), 1.0, 1.0), 1.0)
    assert torch.allclose(mixed[:, 6:9].norm(dim=1), torch.ones(256, 128), atol=1e-2)
