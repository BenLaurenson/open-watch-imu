"""`uv run python -m kinetix_ml.virtual_gym`: fills the cache and writes the replay streams."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..labels import ML_ROOT
from .dataset import export_virtual_gym_replay_streams, generate_virtual_gym_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ML_ROOT / "data/virtual_gym")
    parser.add_argument("--lifters", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    summary = generate_virtual_gym_dataset(args.out, args.lifters, args.seed, args.workers)
    print(json.dumps(summary, indent=2))
    for split in ("val", "test"):
        print(export_virtual_gym_replay_streams(args.out, args.out / f"episodes_{split}", split))


if __name__ == "__main__":
    main()
