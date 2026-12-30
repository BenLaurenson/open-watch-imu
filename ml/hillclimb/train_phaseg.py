"""Phase G: what 62 real people with an Apple Watch under a barbell have to teach. PRIVATE, NON-COMMERCIAL USE ONLY.

    uv run python -I -m kinetix_ml.bigthree100                                        # the recordings at 50 Hz, once
    uv run python hillclimb/phasef_corpus.py                                          # everything else, once
    uv run python hillclimb/phaseg_streams.py                                         # the 18 validation people as streams
    uv run python hillclimb/train_phasee.py read A.pt B.pt --anchor D.pt               # makes these the committee
    uv run python hillclimb/train_phaseg.py train --student champion.pt --same --out new.pt
    uv run python hillclimb/train_phaseg.py soup champion.pt new.pt --weights 0.3 0.7 --out C.pt
    uv run python hillclimb/train_phaseg.py compare A.pt B.pt

BigThree100 may not be used commercially (`kinetix_ml/bigthree100.py`), and neither may a model that learned from it. Every
checkpoint from here says so in `data["bigthree100"]`, and the Core ML package in its metadata. `candidates/phasee_champion.pt`
is the best model without it.

Training is Phase F's, `train_phasef.py`, with one more source. What is different:

1. **Real barbells.** Until now every squat and deadlift was simulated. The champion finds nearly all sets of 18 people it has
   never seen, but calls 49 of 72 barbell squats goblet squats, because the simulator's elbows are elsewhere.
2. **Only the labels speak about them.** The committee is wrong about exactly these, so it is not asked.
3. **The tremor of an Apple Watch is lent to the simulated windows as well.** Otherwise it would be the mark of three lifts, as
   RecoFit's once was the mark of fifteen.
4. **Hardly any rest.** The recordings begin 0.6 s before the first rep and end 1.5 s after the last. Rest still comes from RecoFit,
   WISDM, RealDISP and the simulators.

How `candidates/phaseg_champion.pt` came about. C is `phasee_champion.pt` and F is `phasef_candidate.pt`. The committee was C and F with
`champion.pt` as anchor (`read C F --names 1.5 1.0 --anchor champion.pt --say 0.5 0.4`). The shares changed between the runs, so today's code
trains close relatives and not the same weights.

    train --student C --same --steps 3000 --lr 4e-4 --mine 0 0.4               = a      bench 0.7, romanian 1.3, no extra curls
    soup C a --weights 0.5 0.5                                                 = a_50
    train --student a_50 --same --steps 1600 --lr 3e-4 --seed 1 --mine 0 0.5   = b
    soup C b --weights 0.3 0.7                                                 = b_70
    blend b_70 F --share 0.35, and --share 0.5                                 = w_35, w_50     wider, half way to Phase F
    train --student w_50 --same --steps 2000 --lr 3e-4 --seed 2 --strict 0.8 --nameless 0.4 --mine 0 0.5     = c
    soup w_35 c --weights 0.7 0.3, then activity -0.15, null +0.4, barbell-incline-bench-press +0.5 = phaseg_champion.pt

Averages did better than every student, as in Phases C to F. A student that goes on for longer names squats no better and forgets the one
other person with an Apple Watch (76% of windows to 69%). The shifts were chosen on validation: without them its relatives had four or five
false alarms in `recofit_val` and not three, and lost one set of wrist curls. About 25 variants were scored there, so 97.07 flatters a little.

People are divided by `bigthree100.split_of`, 65 to 18 to 18. The 18 test people are never opened here.
"""

from __future__ import annotations

import argparse
import sys

import distill_champion as dc
import numpy as np
import phasee_corpus
import phasef_corpus
import phaseg_streams
import torch
import train_b2_conformer as b2
import train_phasee as phasee
import train_phasef as phasef

from kinetix_ml import bigthree100
from kinetix_ml.labels import CLASS_LABELS, NULL_INDEX, UNKNOWN_EXERCISE, index_of

SOURCE = bigthree100.SOURCE
TERMS = "data/private_noncommercial/bigthree100. NON-COMMERCIAL, private use only. Split 65/18/18 by person, seed 0"
LIFTS = ("barbell-bench-press", "barbell-back-squat", "barbell-deadlift", "barbell-romanian-deadlift")
BENCH, SQUAT, DEADLIFT, ROMANIAN = (index_of(s) for s in LIFTS)

# MARK: Corpus


def build(again: bool = False) -> None:
    """The training people as one more piece beside those of Phases E and F."""
    path = phasee_corpus.path_of(SOURCE, "train")
    if again or not path.exists():
        found = bigthree100.recordings(bigthree100.load_sets("train"))
        corpus = phasee_corpus.corpus_of(found, [SOURCE] * len(found))
        np.savez(path, **vars(corpus))
        print(f"{SOURCE}: {len(found)} recordings, {len(corpus):,} windows, {(corpus.y != NULL_INDEX).mean():.2f} lifting", flush=True)


def load(split: str, device: str) -> tuple[dc.Corpus, torch.Tensor]:
    if split != "train":
        raise ValueError("validation people come from the streams")
    build()
    corpus, signal = phasee_corpus.load(split, device, (*phasef_corpus.PIECES, SOURCE))
    held_out = {bigthree100.group_of(p) for p in bigthree100.PEOPLE if bigthree100.split_of(p) != "train"}
    if held_out & set(corpus.group.tolist()):
        raise SystemExit("Somebody of BigThree100 who must stay out of training is in it")
    return corpus, signal


# MARK: Validation windows


class Examiner(phasef.Examiner):
    """Phase F's gauges, and the names of the sets of 18 people under a real barbell."""

    def __init__(self, quick: bool = False) -> None:
        super().__init__(quick)
        self.barbells = dc.look_at(phaseg_streams.prefix_of("val"), 2 if quick else 1)

    def __call__(self, model: torch.nn.Module, device: str) -> dict[str, dict]:
        results, was_training = super().__call__(model, device), model.training
        model.eval()
        look = self.barbells
        probability, active, _ = dc.run_on(look, dc.judge_of(model), device)
        lifts = look.clear & (look.y > NULL_INDEX)
        truth, guess = phasef.set_names(look, probability)
        named = dc._named(probability[lifts])
        results["bigthree"] = {
            "sets": float(np.mean([(guess[truth == c] == c).mean() for c in np.unique(truth)])),
            "nll": -dc._macro(np.log(named[np.arange(lifts.sum()), look.y[lifts]].clip(1e-6)), look.y[lifts]),
            "active": dc._macro((active[lifts] >= 0.5).astype(float), look.y[lifts]),
            "firm": dc._macro(((active[lifts] >= 0.88) & (probability[lifts, NULL_INDEX] < 0.05)).astype(float), look.y[lifts]),
        } | {f"sets {CLASS_LABELS[c]}": float((guess[truth == c] == c).mean()) for c in np.unique(truth)}
        model.train(was_training)
        return results


COLUMNS = ("sets", *(f"sets {s}" for s in LIFTS), "nll", "active", "firm")
_overall, _table = phasef.overall, phasef.table


def overall(results: dict[str, dict]) -> float:
    g = results["bigthree"]
    return _overall(results) + 0.3 * g["sets"] + 0.1 * np.exp(-g["nll"]) + 0.1 * g["active"]


def table(rows: dict[str, dict[str, dict]]) -> str:
    lines = _table(rows).splitlines()[:-1]
    lines += ["| " + " | ".join([f"G {k}", *(f"{r['bigthree'][k]:.4f}" for r in rows.values())]) + " |" for k in COLUMNS]
    return "\n".join([*lines, "| " + " | ".join(["overall G", *(f"{overall(r):.4f}" for r in rows.values())]) + " |"])


# MARK: Drawing

# Of all draws, in percent. A class has about 1.5 from everywhere else together.
SHARES = {BENCH: 0.4, SQUAT: 1.8, DEADLIFT: 1.8, ROMANIAN: 1.7, UNKNOWN_EXERCISE: 0.5, NULL_INDEX: 0.6}
# Nobody of these 62 pressed on an inclined bench, so with them a real press is a flat one, and after 120 steps an inclined
# press on an Apple Watch was one as well (42% of windows to 10%). The simulator's inclined presses make up for it. The two do
# differ: at the bottom of the press gravity has a Z of -0.1 on an incline and of +0.15 on a flat bench, real or simulated.
INCLINE, INCLINED = index_of("barbell-incline-bench-press"), 1.6
# Phase F took a third of the dumbbell curls away, and then some on the Apple Watch became barbell curls, which fewer people do.
CURL, CURLS = index_of("dumbbell-bicep-curl"), 1.4
_drawing_weights, _told_only = phasef.drawing_weights, phasef.told_only


def drawing_weights(corpus: dc.Corpus, args: argparse.Namespace, emphasis: np.ndarray | None = None) -> np.ndarray:
    weights = _drawing_weights(corpus, args, emphasis)
    mine = corpus.source == b2.SOURCES.index(SOURCE)
    if weights[mine].any():
        raise RuntimeError("Phase F has begun to draw these windows itself")
    # Somebody who takes two minutes for a set is not worth four times as much as somebody who takes half a minute.
    counts = np.bincount(corpus.recording[mine], minlength=len(corpus.group))
    level = (np.ones(len(corpus)) if emphasis is None else emphasis) / np.sqrt(np.maximum(counts, 1))[corpus.recording]
    weights[corpus.y == INCLINE] *= INCLINED
    weights[corpus.y == CURL] *= CURLS
    weights /= weights.sum()
    shares = {label: args.barbells * share / 100 for label, share in SHARES.items()}
    weights = weights * (1 - sum(shares.values()))
    for label, share in shares.items():
        rows = mine & (corpus.y == label)
        weights[rows] = share * level[rows] / level[rows].sum()
    return weights / weights.sum()


def told_only(corpus: dc.Corpus, args: argparse.Namespace) -> np.ndarray:
    return _told_only(corpus, args) | corpus.shows(SOURCE)


class Alteration(phasef.Alteration):
    """Phase F's, with half of the lent tremor from people who wear an Apple Watch."""

    def __init__(self, corpus: dc.Corpus, cutter: phasee.Cutter, rng: np.random.Generator, args: argparse.Namespace, device: str) -> None:
        super().__init__(corpus, cutter, rng, args, device)
        mine = np.flatnonzero((corpus.source == b2.SOURCES.index(SOURCE)) & (corpus.lifting >= 0.98))
        self.donors = np.concatenate([self.donors, rng.choice(mine, len(self.donors))])


# MARK: Run


def take_over() -> None:
    """Puts these parts in the place of Phase F's. Its training loop looks them up by name."""
    vars(phasef).update(Examiner=Examiner, Alteration=Alteration, drawing_weights=drawing_weights, told_only=told_only, overall=overall, table=table)
    phasef.phasef_corpus = type("Corpus", (), {"load": staticmethod(load)})
    b2.TRAINED_ON = b2.TRAINED_ON | {"bigthree100": TERMS}


def main() -> None:
    take_over()
    if sys.argv[1:2] == ["soup"]:  # Phase E's, but what comes out says that BigThree100 is in it
        phasee.main()
        return
    # The one argument that Phase F does not know.
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--barbells", type=float, default=1.0, help="how much of `SHARES` is drawn")
    mine, rest = extra.parse_known_args()
    for run in ("train", "compare", "margin", "bias", "blend"):
        original = getattr(phasef, run)

        def wrapped(args: argparse.Namespace, original=original) -> None:
            args.barbells = mine.barbells
            original(args)

        setattr(phasef, run, wrapped)
    sys.argv = [sys.argv[0], *rest]
    phasef.main()


if __name__ == "__main__":
    main()
