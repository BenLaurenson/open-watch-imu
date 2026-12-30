"""The Phase E training data in pieces, so that changing one does not mean building all of them again.

    uv run python hillclimb/phasee_corpus.py            # what is missing
    uv run python hillclimb/phasee_corpus.py sets       # this piece again

Every piece is one source or one simulator for one split, stored as a `distill_champion.Corpus`. Nobody is in two splits:
RecoFit and the simulators are divided with seed 0 as everywhere else, and `load` stops if that ever fails. MM-Fit, the
test people and the Apple Watch validation person are never read here.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Callable
from pathlib import Path

import distill_champion as dc
import numpy as np
import phased_curriculum as phased
import torch
import train_b1_res2tcn as b1
import train_b2_conformer as b2
import train_b3_dual_branch as b3
from corpus import RATE
from train_phased import merged

from kinetix_ml.datasets import WINDOW, Recording
from kinetix_ml.labels import NULL_INDEX

CACHE = Path("/tmp/kinetix-phasee")
SPLITS = ("train", "val")
# How many of each simulated recording there are in training. Validation has a tenth, from other random numbers.
COUNTS = {"pendulum": 1600, "runners": 900, "extremes": 3000, "drills": 4200, "short": 4000, "unracking": 900,
          "sets": 10000, "rest": 5600, "rails": 2400}  # fmt: skip

Made = tuple[list[Recording], list[str]]


def share_of(name: str, split: str) -> tuple[int, int]:
    """How many recordings, and the seed they come from."""
    return (COUNTS[name], 0) if split == "train" else (max(20, COUNTS[name] // 10), 1)


def synthetic(split: str) -> Made:
    simulated = b1.simulate_recordings(b2.LIFTERS, b2.SEED)
    names, people = b1.synthetic_kinds(simulated), b2.people_of(simulated, "synthetic")
    # Every other lifter will do for training. `sets` has the same lifts in more ways, and this saves half a gigabyte.
    chosen = set(sorted(people[split])[:: 2 if split == "train" else 1])
    mine = [i for i, r in enumerate(simulated) if r.group in chosen]
    return [simulated[i] for i in mine], [names[i] for i in mine]


def everyday(split: str) -> Made:
    from kinetix_ml.real_datasets import load_all_extra_real

    found = load_all_extra_real(b2.PUBLIC, split=split)
    return found, [r.source for r in found]


def pendulum(split: str) -> Made:
    count, seed = share_of("pendulum", split)
    found = dc.pendulum_hangs(count, seed, f"synthetic-pendulum-{split}")
    return found, ["pendulum-hang"] * len(found)


def runners(split: str) -> Made:
    count, seed = share_of("runners", split)
    found = dc.runners(count, seed, f"synthetic-runner-{split}")
    return found, ["running"] * len(found)


def extremes(split: str) -> Made:
    if split != "train":
        return [], []
    found, names, _ = b3.simulate_supported_extremes(COUNTS["extremes"], b2.SEED)
    return found, ["around" if n.endswith("shallow") else n.split("/")[1] for n in names]


def from_phased(name: str, make: Callable) -> Callable[[str], Made]:
    def build(split: str) -> Made:
        count, seed = share_of(name, split)
        return make(count, seed, f"synthetic-{name}-{split}")

    return build


def new_sets(split: str) -> Made:
    import phasee_curriculum

    count, seed = share_of("sets", split)
    return phasee_curriculum.loaded_sets(count, seed, f"synthetic-loaded-{split}")


def new_rest(split: str) -> Made:
    import phasee_curriculum

    count, seed = share_of("rest", split)
    return phasee_curriculum.loaded_rest(count, seed, f"synthetic-resting-{split}")


def rails(split: str) -> Made:
    import phasee_curriculum

    count, seed = share_of("rails", split)
    return phasee_curriculum.holding_on(count, seed, f"synthetic-rail-{split}")


PIECES: dict[str, Callable[[str], Made]] = {
    "synthetic": synthetic,
    "vgym": b1.vgym_recordings,
    "recofit": phased.recofit_workouts,
    "everyday": everyday,
    "pendulum": pendulum,
    "runners": runners,
    "extremes": extremes,
    "drills": from_phased("drills", phased.drills),
    "short": from_phased("short", phased.short_sets),
    "unracking": from_phased("unracking", phased.unracking),
    "sets": new_sets,
    "rest": new_rest,
    "rails": rails,
}


def corpus_of(recordings: list[Recording], kinds: list[str]) -> dc.Corpus:
    """Windows of these recordings. Pauses at either end of what a real dataset calls a set are not trusted."""
    keep = [i for i, r in enumerate(recordings) if len(r.channels) >= WINDOW]
    recordings, kinds = [recordings[i] for i in keep], [kinds[i] for i in keep]
    bank = b2.bank_of(recordings)
    trusted, at = [], 0
    for r in recordings:
        starts = np.arange(0, len(r.channels) - WINDOW + 1, b2.HOP)
        lifting = bank.lifting[at : at + len(starts)] >= 0.5
        real = r.source in ("recofit", "realdisp") and lifting.any()
        trusted.append(b3.moves(r.channels, starts, lifting) if real else np.ones(len(starts), bool))
        at += len(starts)
    return dc.Corpus(**vars(bank), kind=np.array(kinds), trusted=np.concatenate(trusted))


def path_of(name: str, split: str) -> Path:
    return CACHE / f"{split}-{name}.npz"


def build(names: list[str] | None = None) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in names or PIECES:
        for split in SPLITS:
            if names is None and path_of(name, split).exists():
                continue
            began = time.monotonic()
            recordings, kinds = PIECES[name](split)
            if not recordings:
                continue
            corpus = corpus_of(recordings, kinds)
            np.savez(path_of(name, split), **vars(corpus))
            print(f"{split} {name}: {len(corpus.group):,} recordings, {len(corpus.signal) / RATE / 3600:.1f} h, "
                  f"{len(corpus):,} windows, {(corpus.y != NULL_INDEX).mean():.2f} lifting, {time.monotonic() - began:.0f} s", flush=True)  # fmt: skip
            del recordings, kinds, corpus
            gc.collect()


def load_piece(name: str, split: str) -> dc.Corpus:
    with np.load(path_of(name, split)) as f:
        return dc.Corpus(**{k: f[k] for k in f.files})


def load(split: str, device: str, names: tuple[str, ...] | None = None) -> tuple[dc.Corpus, torch.Tensor]:
    """All pieces of one split, end to end, and their samples on the GPU.

    The corpus comes back without its samples. Nothing reads them but the GPU, and two copies would be 4 GB.
    """
    wanted = [n for n in names or PIECES if not (split == "val" and n == "extremes")]
    if missing := [n for n in wanted if not path_of(n, split).exists()]:
        raise SystemExit(f"Not built yet: {missing}. Run phasee_corpus.py first.")
    counts = []
    for name in wanted:
        with np.load(path_of(name, split)) as f:
            counts.append(len(f["cum_active"]) - 1)
    signal, at, whole = torch.empty((sum(counts), 9), dtype=torch.float16, device=device), 0, None
    for name, count in zip(wanted, counts, strict=True):
        piece = load_piece(name, split)
        signal[at : at + count] = torch.from_numpy(piece.signal).to(device)
        at += count
        piece.signal = np.empty((count, 0), np.float16)
        whole = piece if whole is None else merged(whole, piece)
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
    people = set(whole.group.tolist())
    benchmark = {
        m["group"]
        for n in ("recofit_val", "openreal_val")
        if (dc.HERE / f"streams/{n}.json").exists()
        for m in json.loads((dc.HERE / f"streams/{n}.json").read_text())
    }
    if split == "train" and benchmark & people:
        raise SystemExit("Somebody is in training and in validation")
    if any(g.startswith(("mmfit", "applewatch")) for g in people):
        raise SystemExit("Somebody who must stay out of training is in it")
    return whole, signal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pieces", nargs="*", choices=[[], *PIECES], default=[], help="build these again")
    build(parser.parse_args().pieces or None)


if __name__ == "__main__":
    main()
