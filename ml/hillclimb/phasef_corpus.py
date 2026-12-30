"""The Phase F training data: every piece of `phasee_corpus` and four new ones beside them.

    uv run python hillclimb/phasef_corpus.py            # what is missing, of both phases
    uv run python hillclimb/phasef_corpus.py heavy      # this piece again

The new pieces lie in the same folder and are divided in the same way. MM-Fit, the test people and the Apple Watch
validation person are never read here either, and `phasee_corpus.load` stops if they ever turn up.
"""

from __future__ import annotations

import argparse
import gc
import time
from collections.abc import Callable

import distill_champion as dc
import numpy as np
import phasee_corpus
import phasef_curriculum as curriculum
import torch
from corpus import RATE

from kinetix_ml.labels import NULL_INDEX

COUNTS = {"strict": 3600, "hangs": 2600, "heavy": 5200, "setups": 1600}
MAKERS: dict[str, Callable] = {
    "strict": curriculum.strict_pull_ups,
    "hangs": curriculum.swaying_hangs,
    "heavy": curriculum.heavy_sets,
    "setups": curriculum.heavy_setups,
}
PIECES = (*phasee_corpus.PIECES, *MAKERS)


def make(name: str, split: str) -> phasee_corpus.Made:
    """One new piece. Validation has a tenth of it, from other random numbers."""
    count, seed = (COUNTS[name], 0) if split == "train" else (max(20, COUNTS[name] // 10), 1)
    return MAKERS[name](count, seed, f"synthetic-{name}-{split}")


def build(names: list[str] | None = None) -> None:
    older = names and [n for n in names if n in phasee_corpus.PIECES]
    if older != []:
        phasee_corpus.build(older)
    for name in [n for n in MAKERS if names is None or n in names]:
        for split in phasee_corpus.SPLITS:
            path = phasee_corpus.path_of(name, split)
            if names is None and path.exists():
                continue
            began = time.monotonic()
            corpus = phasee_corpus.corpus_of(*make(name, split))
            np.savez(path, **vars(corpus))
            print(f"{split} {name}: {len(corpus.group):,} recordings, {len(corpus.signal) / RATE / 3600:.1f} h, "
                  f"{len(corpus):,} windows, {(corpus.y != NULL_INDEX).mean():.2f} lifting, {time.monotonic() - began:.0f} s", flush=True)  # fmt: skip
            del corpus
            gc.collect()


def load(split: str, device: str) -> tuple[dc.Corpus, torch.Tensor]:
    return phasee_corpus.load(split, device, PIECES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pieces", nargs="*", choices=[[], *PIECES], default=[], help="build these again")
    build(parser.parse_args().pieces or None)


if __name__ == "__main__":
    main()
