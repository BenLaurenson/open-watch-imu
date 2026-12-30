"""The committee and what a student is taught from it, and the champion that ships in the watch app."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from kinetix_ml import export_coreml
from kinetix_ml.architectures import build_architecture
from kinetix_ml.datasets import WINDOW
from kinetix_ml.labels import CLASS_LABELS, NULL_INDEX, NUM_CLASSES, UNKNOWN_EXERCISE, WATCH_RESOURCES, index_of
from kinetix_ml.model import EMBEDDING_DIM
from kinetix_ml.synthetic_bootstrap import simulate_recordings
from kinetix_ml.train import DEFAULT_CHECKPOINT, load_checkpoint

HILLCLIMB = Path(__file__).resolve().parents[1] / "hillclimb"
CHAMPION = HILLCLIMB / "candidates/phasee_champion.pt"
sys.path.insert(0, str(HILLCLIMB))
import distill_champion as distill  # noqa: E402
import train_b2_conformer as b2  # noqa: E402

SHIPPED = WATCH_RESOURCES / export_coreml.MODEL_NAME
needs_core_ml = pytest.mark.skipif(sys.platform != "darwin", reason="Core ML predictions need macOS")
needs_champion = pytest.mark.skipif(
    not (CHAMPION.exists() and DEFAULT_CHECKPOINT.exists()), reason="checkpoints are not in the repository"
)


def member(name: str, **say: float) -> distill.Member:
    return distill.Member(name, Path(f"{name}.pt"), **say)


def opinion(label: int, sure: float, active: float, rows: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    names = torch.full((rows, NUM_CLASSES), (1 - sure) / (NUM_CLASSES - 1))
    names[:, label] = sure
    return names, torch.full((rows, 1), active), F.normalize(torch.randn(rows, EMBEDDING_DIM), dim=1)


@pytest.fixture(scope="module")
def recordings():
    return simulate_recordings(1, seed=4321)


@pytest.fixture(scope="module")
def corpus(recordings) -> distill.Corpus:
    more = distill.pendulum_hangs(6, 0, "pendulum")
    bank = b2.bank_of([*recordings, *more])
    kinds = ["around"] * len(recordings) + ["pendulum-hang"] * len(more)
    return distill.Corpus(**vars(bank), kind=np.array(kinds), trusted=np.ones(len(bank), bool))


# MARK: The committee


def test_blending_weighs_names_and_activity_apart():
    members = [member("a", names=3.0, activity=1.0), member("b", names=1.0, activity=1.0)]
    named, active = distill.blend(members, None, [opinion(5, 0.9, 0.2), opinion(6, 0.9, 0.8)], None)
    assert torch.allclose(named.sum(dim=1), torch.ones(4))
    assert torch.allclose(active, torch.full((4, 1), 0.5))
    assert (named.argmax(dim=1) == 5).all() and (named[:, 5] / named[:, 6] > 2.5).all()


def test_the_anchor_is_only_heard_about_real_people():
    members, anchor = [member("a")], member("anchor", names=0.5, activity=0.5)
    opinions = [opinion(index_of("barbell-back-squat"), 0.9, 1.0), opinion(index_of("push-up"), 0.9, 0.0)]
    alone, active = distill.blend(members, None, opinions[:1], None)
    real = torch.tensor([True, False, True, False])
    named, both = distill.blend(members, anchor, opinions, real)
    assert torch.equal(named[~real], alone[~real]) and torch.equal(both[~real], active[~real])
    assert torch.allclose(both[real], torch.full((2, 1), 0.5))
    assert (named[real] - alone[real]).abs().max() > 0.3


def test_aligning_keeps_the_committee_as_careful_as_its_members():
    readings = {m.name: (0.8, 1.1, shift) for m, shift in zip(distill.CORE, (1.5, 1.0, 0.5), strict=True)}
    shifts = [distill.aligned(m, readings).shift for m in distill.CORE]
    assert np.isclose(np.mean(shifts), 0) and np.isclose(shifts[0] - shifts[2], 1.0)


def test_a_reading_undoes_a_wrong_temperature_and_bias():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(6000, NUM_CLASSES)) * 1.5
    chance = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    y = (chance.cumsum(axis=1) > rng.random((len(z), 1))).argmax(axis=1)
    a = rng.normal(size=6000) * 3
    on = rng.random(6000) < 1 / (1 + np.exp(-a))
    temperature, scale, shift = distill.fit_reading([z * 2], [y], [a * 2 + 1], [on])
    assert temperature == pytest.approx(2, rel=0.1)
    assert scale == pytest.approx(0.5, rel=0.1) and shift == pytest.approx(-0.5, abs=0.15)


# MARK: Lessons


def test_names_agree_only_when_the_softened_names_do():
    logits = torch.randn(16, NUM_CLASSES) * 2
    same = distill.distill_names(logits + 2.0, logits.softmax(dim=1), 2.0)
    assert same.abs().max() < 1e-3
    assert (distill.distill_names(logits.flip(1), logits.softmax(dim=1), 2.0) > 0.05).all()
    softer = distill.softened(logits.softmax(dim=1), 2.0)
    assert torch.allclose(softer, (logits / 2).softmax(dim=1), atol=1e-4)


def test_relations_do_not_care_how_an_embedding_is_turned():
    student = F.normalize(torch.randn(32, EMBEDDING_DIM), dim=1)
    turned = student @ torch.linalg.qr(torch.randn(EMBEDDING_DIM, EMBEDDING_DIM))[0]
    # Two teachers side by side, scaled so that their dot products average.
    both = torch.cat([turned, student], dim=1) / 2**0.5
    assert distill.relational(student, turned) < 1e-6 and distill.relational(student, both) < 1e-6
    assert distill.relational(student, F.normalize(torch.randn(32, EMBEDDING_DIM), dim=1)) > 0.01


def test_blends_keep_gravity_and_never_touch_planted_hands():
    x = torch.randn(400, 9, WINDOW)
    x[:, 6:9] = F.normalize(x[:, 6:9], dim=1)
    allowed = torch.arange(400) % 4 != 0
    mixed, blended, partner = distill.blend_pairs(x, allowed, 1.0)
    assert blended.any() and not blended[~allowed].any()
    assert allowed[partner[blended]].all()
    assert torch.equal(mixed[~blended], x[~blended])
    assert torch.allclose(mixed[:, 6:9].norm(dim=1), torch.ones(400, WINDOW), atol=1e-3)


class Doubter(torch.nn.Module):
    """A committee that takes everything for rest."""

    def judge(self, x, real):
        names = torch.full((len(x), NUM_CLASSES), 1e-4)
        names[:, NULL_INDEX] = 1 - 1e-4 * (NUM_CLASSES - 1)
        return names, torch.full((len(x), 1), 0.02), F.normalize(torch.randn(len(x), 192), dim=1)


def lesson_with(y: int, *, activity: float, still: bool = False, null: float = 0.0) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    student = build_architecture("physics_se_res2tcn").eval()
    with torch.no_grad():
        student.activity[-1].weight.zero_()
        student.activity[-1].bias.fill_(activity)
        student.classifier.bias[NULL_INDEX] += null
    n = 16
    lifting = torch.full((n,), 0.0 if y == NULL_INDEX else 1.0)
    batch = distill.Batch(
        torch.randn(n, 9, WINDOW) * 0.1, torch.full((n,), y), lifting, torch.ones(n), torch.ones(n, dtype=torch.bool),
        torch.full((n,), still), torch.full((n,), still),
    )  # fmt: skip
    settings = argparse.Namespace(match=1.0, trust=0.6, smoothing=0.04, temperature=2.0)
    return distill.lesson(student, Doubter(), batch, b2.likeness("cpu", 2.0), settings)


def test_unclassed_exercise_is_lifting_whatever_the_teachers_say():
    awake, asleep = (lesson_with(UNKNOWN_EXERCISE, activity=a) for a in (6.0, -6.0))
    assert awake["active"] < 0.01 and asleep["active"] > 3
    assert awake["told"] == 0 and awake["learnt"] == 0  # it has no name to learn
    assert lesson_with(UNKNOWN_EXERCISE, activity=6.0, null=30.0)["nameless"] > 3


def test_holds_are_rest_whatever_the_teachers_say(monkeypatch):
    # Teachers that are sure of a pull-up in every sway.
    sure = lambda self, x, real: (  # noqa: E731
        F.one_hot(torch.full((len(x),), index_of("pull-up")), NUM_CLASSES).float(), torch.ones(len(x), 1), torch.ones(len(x), 1),
    )  # fmt: skip
    monkeypatch.setattr(Doubter, "judge", sure)
    assert lesson_with(NULL_INDEX, activity=-6.0, still=True)["active"] < 0.01
    assert lesson_with(NULL_INDEX, activity=6.0, still=True)["active"] > 3
    assert lesson_with(NULL_INDEX, activity=6.0, still=True)["learnt"] == 0


# MARK: Data


def test_pendulums_swing_steadily_by_a_few_degrees(corpus):
    swings = distill.pendulum_hangs(24, 3, "test")
    tilts = []
    for r in swings:
        assert (r.label == NULL_INDEX).all() and not r.active.any()
        assert np.allclose(np.linalg.norm(r.channels[:, 6:9], axis=1), 1, atol=0.01)
        assert np.abs(r.channels[:, :3]).max() < 0.5  # nobody pulls
        away = r.channels[:, 6:9] - r.channels[:, 6:9].mean(axis=0)
        main = away @ np.linalg.eigh(away.T @ away)[1][:, -1]
        tilts.append(np.degrees(np.diff(np.quantile(main, (0.03, 0.97)))[0]))
        if tilts[-1] > 4.5:
            spectrum = np.abs(np.fft.rfft(main * np.hanning(len(main)), 4096))
            assert 1.9 < 4096 / 50 / (20 + spectrum[20:].argmax()) < 3.3
    assert 0.5 < np.mean(np.array(tilts) > 4) and max(tilts) < 11


def test_runners_swing_their_arms_twice_as_slowly_as_they_step():
    landings = []
    for r in distill.runners(16, 3, "test"):
        assert (r.label == NULL_INDEX).all() and not r.active.any() and np.isfinite(r.channels).all()
        assert np.allclose(np.linalg.norm(r.channels[:, 6:9], axis=1), 1, atol=0.01)
        turning = r.channels[:, 3:6] - r.channels[:, 3:6].mean(axis=0)
        main = turning @ np.linalg.eigh(turning.T @ turning)[1][:, -1]
        spectrum = np.abs(np.fft.rfft(main * np.hanning(len(main)), 4096))
        assert 0.5 < 4096 / 50 / (20 + spectrum[20:].argmax()) < 1.05
        landings.append(np.abs(r.channels[:, :3]).max())
    assert max(landings) > 1.5 * min(landings)  # some land hard and some softly


def test_drawing_gives_unclassed_exercise_and_sways_their_share(corpus):
    weights = distill.drawing_weights(corpus, pendulum=6.0)
    assert weights.sum() == pytest.approx(1) and (weights >= 0).all()
    sways = corpus.shows("pendulum-hang")
    assert weights[sways].sum() > 0.1  # this small corpus has hardly any other rest
    emphasis = np.where(sways, 5.0, 1.0)
    harder = distill.drawing_weights(corpus, 6.0, emphasis)
    assert harder[sways].sum() == pytest.approx(weights[sways].sum())  # mining moves draws within a share only


def test_pauses_that_are_labelled_as_lifting_are_never_drawn(corpus):
    lifts = np.flatnonzero(corpus.y > NULL_INDEX)[::2]
    doubted = replace(corpus, trusted=~np.isin(np.arange(len(corpus)), lifts))
    assert distill.drawing_weights(doubted, 6.0)[lifts].sum() == 0


def test_only_training_and_validation_people_can_be_loaded():
    with pytest.raises(ValueError):
        distill.build_split("test")
    assert not any("mmfit" in s or s.endswith("test") for s in distill.VAL_STREAMS)
    assert b2.TRAINED_ON["mmfit"] is None and b2.TRAINED_ON["seed"] == distill.SEED == 0


def test_shifting_heads_moves_only_what_it_should():
    model = build_architecture("conv_conformer").eval()
    x = torch.randn(4, 9, WINDOW)
    with torch.no_grad():
        before = model.logits(x)
        distill.shift_heads(model, -0.5, {"push-up": 0.4})
        after = model.logits(x)
    assert torch.allclose(after[2], before[2] - 0.5, atol=1e-5) and torch.equal(after[1], before[1])
    change = (after[0] - before[0])[0]
    assert change[index_of("push-up")] == pytest.approx(0.4, abs=1e-4) and change.abs().sum() == pytest.approx(0.4, abs=1e-3)


# MARK: The champion


@pytest.fixture(scope="module")
def windows(recordings) -> np.ndarray:
    bank = b2.bank_of(recordings)
    rows = np.linspace(0, len(bank) - 1, 64).astype(int)
    return b2.Cutter(bank, "cpu")(bank.start[rows], rows, context=False).numpy()


@needs_champion
def test_the_champion_is_what_the_app_is_built_from():
    champion, checkpoint = load_checkpoint(CHAMPION)
    shipped, theirs = load_checkpoint(DEFAULT_CHECKPOINT)
    if theirs["data"].get("watch"):
        pytest.skip("finetune_watch.py installed a personal model that went on from the champion")
    assert checkpoint["arch"] == theirs["arch"] and checkpoint["labels"] == list(CLASS_LABELS)
    for key, value in champion.state_dict().items():
        assert torch.equal(value, shipped.state_dict()[key]), key
    assert not checkpoint["data"]["mmfit"] and checkpoint["data"]["seed"] == 0


@needs_core_ml
def test_shipped_package_is_commercially_permissive():
    """The public CoreML package must never contain non-commercial BigThree100 training data."""
    import coremltools as ct

    if not SHIPPED.exists():
        pytest.skip("exported CoreML package is not present")
    meta = dict(ct.models.MLModel(str(SHIPPED)).get_spec().description.metadata.userDefined)
    trained_on = meta.get("trained_on", "")
    assert "NON-COMMERCIAL" not in trained_on and "BigThree100" not in trained_on


@needs_champion
def test_a_champion_that_may_not_be_sold_says_so():
    """The public Phase E champion must carry no non-commercial restriction."""
    clean = load_checkpoint(CHAMPION)[1]["data"]
    assert not clean.get("bigthree100") and "NON-COMMERCIAL" not in export_coreml.describe_data(clean)


@needs_core_ml
@needs_champion
def test_the_shipped_package_is_the_champion(windows):
    import coremltools as ct

    package = ct.models.MLModel(str(SHIPPED))
    export_coreml.verify_interface(package)
    assert export_coreml.package_size(SHIPPED) <= 3.5e6
    assert json.loads((WATCH_RESOURCES / export_coreml.LABELS_NAME).read_text()) == list(CLASS_LABELS)
    model, _ = load_checkpoint(DEFAULT_CHECKPOINT)
    differences = export_coreml.parity(model, package, windows)
    assert max(differences.values()) < export_coreml.TOLERANCE, differences


def share_taken_for_lifting(checkpoint: Path, recordings: list) -> float:
    model, _ = load_checkpoint(checkpoint)
    bank = b2.bank_of(recordings)
    rows = np.arange(0, len(bank), 3)
    with torch.no_grad():
        active = model(b2.Cutter(bank, "cpu")(bank.start[rows], rows, context=False)).active_prob[:, 0]
    return float((active >= 0.5).float().mean())


@needs_champion
@pytest.mark.skipif(not distill.ANCHOR.path.exists(), reason="the model it replaced is not here")
def test_the_champion_falls_for_far_fewer_swings_than_the_model_it_replaced():
    """Not for none of them: a swing of 5 to 7 degrees is all but the same as a strict chin-up on the wrist."""
    swings = distill.pendulum_hangs(40, 99, "unseen")
    before, now = (share_taken_for_lifting(p, swings) for p in (distill.ANCHOR.path, DEFAULT_CHECKPOINT))
    assert before > 0.5 and now < 0.5 * before


@needs_champion
def test_the_champion_knows_a_runner():
    assert share_taken_for_lifting(DEFAULT_CHECKPOINT, distill.runners(40, 99, "unseen")) < 0.05
