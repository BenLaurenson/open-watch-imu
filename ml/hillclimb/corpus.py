"""Reads and writes replay streams: `<prefix>.f32` with the samples and `<prefix>.json` with what is in them.

The samples are little-endian Float32, nine channels each, 50 Hz, in the canonical wrist frame. The JSON is a list
with one object per recording:

    name    unique within the stream
    offset  where it starts in the .f32 file, counted in Float32 values
    count   samples
    sets    [{start, end, reps, name, slug}]. Seconds from the start. `reps` is 0 or less when unknown. `slug` is the
            catalog id, or null for exercise without a class.
    group   the person
    ignore  [[start, end]] stretches that are neither a set nor known to be free of exercise
    holds   [{start, end, name}] planks, hangs and supports, which must not be taken for a set
    doing   [{start, end, name}] what the person did outside sets, for the breakdown of false alarms

Only the first four are required.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kinetix_ml.labels import CLASS_LABELS

RATE = 50.0
CHANNELS = 9


@dataclass
class Item:
    name: str
    channels: np.ndarray  # [T, 9]
    sets: list[dict] = field(default_factory=list)
    group: str = ""
    ignore: list[list[float]] = field(default_factory=list)
    holds: list[dict] = field(default_factory=list)
    doing: list[dict] = field(default_factory=list)


def labelled(start: float, end: float, reps: int, name: str, slug: str | None) -> dict:
    return {"start": float(start), "end": float(end), "reps": int(reps), "name": name, "slug": slug}


def activity(start: float, end: float, name: str) -> dict:
    return {"start": float(start), "end": float(end), "name": name}


def write_stream(prefix: Path, items: Iterable[Item]) -> dict:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    manifest, offset, seen = [], 0, set()
    # Written next to the real files first, so an interrupted run cannot leave half a stream behind.
    partial = prefix.with_suffix(".f32.partial")
    with partial.open("wb") as f:
        for item in items:
            x = np.ascontiguousarray(item.channels, dtype="<f4")
            if x.ndim != 2 or x.shape[1] != CHANNELS or not np.isfinite(x).all():
                raise ValueError(f"{item.name}: needs finite [T, 9] samples, got {x.shape}")
            if item.name in seen:
                raise ValueError(f"{item.name} appears twice")
            seen.add(item.name)
            f.write(x.tobytes())
            manifest.append(
                {
                    "name": item.name,
                    "offset": offset,
                    "count": len(x),
                    "sets": item.sets,
                    "group": item.group or item.name,
                    "ignore": item.ignore,
                    "holds": item.holds,
                    "doing": item.doing,
                }
            )
            offset += x.size
    partial.replace(prefix.with_suffix(".f32"))
    prefix.with_suffix(".json").write_text(json.dumps(manifest) + "\n")
    hours = offset / CHANNELS / RATE / 3600
    return {"recordings": len(manifest), "hours": round(hours, 3), "sets": sum(len(m["sets"]) for m in manifest)}


def exists(prefix: Path) -> bool:
    return prefix.with_suffix(".f32").exists() and prefix.with_suffix(".json").exists()


def read_manifest(prefix: Path) -> list[dict]:
    """The manifest with every optional field filled in, also for streams that another tool wrote."""
    manifest = json.loads(prefix.with_suffix(".json").read_text())
    values = prefix.with_suffix(".f32").stat().st_size // 4
    # Some writers count the offset in samples. The end of the file tells which it is.
    ends = [(m["offset"] + m["count"] * CHANNELS, (m["offset"] + m["count"]) * CHANNELS) for m in manifest]
    in_values, in_samples = (max((e[i] for e in ends), default=0) for i in (0, 1))
    if values not in (in_values, in_samples):
        raise ValueError(f"{prefix}.json describes {in_values} values but the .f32 file holds {values}")
    scale = 1 if values == in_values else CHANNELS
    result = []
    for m in manifest:
        sets = [
            labelled(s["start"], s["end"], s.get("reps") or 0, s["name"], s.get("slug", _slug(s["name"])))
            for s in m.get("sets", [])
        ]
        result.append(
            {
                "name": m["name"],
                "offset": m["offset"] * scale,
                "count": m["count"],
                "sets": sets,
                "group": m.get("group") or m["name"],
                "ignore": m.get("ignore") or [],
                "holds": m.get("holds") or [],
                "doing": m.get("doing") or [],
            }
        )
    return result


def _slug(name: str) -> str | None:
    return name if name in CLASS_LABELS[1:] else None


def read_items(prefix: Path) -> Iterator[tuple[dict, np.ndarray]]:
    samples = np.memmap(prefix.with_suffix(".f32"), dtype="<f4", mode="r")
    for m in read_manifest(prefix):
        yield m, samples[m["offset"] : m["offset"] + m["count"] * CHANNELS].reshape(-1, CHANNELS)


def fingerprint(prefix: Path) -> str:
    """Changes whenever the stream does. Scores on different streams cannot be compared."""
    digest = hashlib.sha256()
    for suffix in (".json", ".f32"):
        with prefix.with_suffix(suffix).open("rb") as f:
            while block := f.read(1 << 24):
                digest.update(block)
    return digest.hexdigest()[:16]
