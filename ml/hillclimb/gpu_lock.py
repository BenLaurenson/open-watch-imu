"""Shared file lock so parallel hillclimb agents take clean turns on Apple Silicon MPS GPU."""

from __future__ import annotations

import fcntl
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LOCK_PATH = Path("/tmp/kinetix-mps-train.lock")


@contextmanager
def mps_training_lock(tag: str = "train") -> Iterator[None]:
    """Serializes heavy PyTorch MPS training loops so parallel agents never contend on GPU/RAM."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("w") as f:
        t0 = time.monotonic()
        print(f"[{tag}] acquiring MPS training lock...", flush=True)
        fcntl.flock(f, fcntl.LOCK_EX)
        waited = time.monotonic() - t0
        if waited > 1.0:
            print(f"[{tag}] acquired MPS training lock after waiting {waited:.1f}s", flush=True)
        try:
            yield
        finally:
            try:
                import gc
                import torch

                gc.collect()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass
            fcntl.flock(f, fcntl.LOCK_UN)
            print(f"[{tag}] released MPS training lock", flush=True)
