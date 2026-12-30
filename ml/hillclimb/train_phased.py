"""Phase D: the Phase C recipe on real workouts from start to finish, stretches, warm-up drills and short sets.

    uv run python hillclimb/distill_champion.py cache                    # the Phase C corpus, once, no GPU
    uv run python hillclimb/train_phased.py cache                        # adds hillclimb/phased_curriculum.py to it
    uv run python hillclimb/train_phased.py read A.pt B.pt C.pt          # makes these three the committee
    uv run python hillclimb/train_phased.py train --student hillclimb/candidates/champion.pt --out D.pt
    uv run python hillclimb/train_phased.py soup A.pt B.pt C.pt --weights 0.5 0.25 0.25 --out E.pt
    uv run python hillclimb/train_phased.py compare A.pt B.pt            # window by window, a few seconds each
    uv run python hillclimb/phased_dev.py A.pt B.pt                      # through the Swift detector, minutes each

Training is `distill_champion.lesson`: labels, a committee of all three families, and blends that only the committee
judges. Three things are new. The data (see phased_curriculum.py). `bridge`, which moves a window from RecoFit's band to
somebody's watch in more ways than before. And drills and stretches, about which only the label is believed, because
taking them for a set is exactly what the committee does wrong.

MM-Fit and the test streams are never opened. RecoFit is divided with seed 0. Everything is chosen on validation people.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import fields, replace
from pathlib import Path

import distill_champion as dc
import numpy as np
import phased_curriculum as curriculum
import torch
import train_b1_res2tcn as b1
import train_b2_conformer as b2
from corpus import RATE, read_manifest
from gpu_lock import mps_training_lock
from sklearn.metrics import roc_auc_score
from torch import Tensor
from torch.nn import functional as F

from kinetix_ml.datasets import RECOFIT_ROLL_DEG, WINDOW, AugmentConfig
from kinetix_ml.labels import NULL_INDEX, UNKNOWN_EXERCISE
from kinetix_ml.model import parameter_count
from kinetix_ml.train import default_device, load_checkpoint, save_checkpoint

CACHE = Path("/tmp/kinetix-phased")
RECOFIT = b2.SOURCES.index("recofit")

# MARK: Corpus


def without(corpus: dc.Corpus, source: str) -> dc.Corpus:
    """The corpus without one source. Recordings lie end to end, so everything behind a gap moves up."""
    gone = np.zeros(len(corpus.group), bool)
    gone[corpus.recording[corpus.source == b2.SOURCES.index(source)]] = True
    return pick(corpus, np.flatnonzero(~gone))


def pick(corpus: dc.Corpus, recordings: np.ndarray) -> dc.Corpus:
    """Only these recordings, given in ascending order."""
    first = np.searchsorted(corpus.recording, np.arange(len(corpus.group)))  # every recording has a window
    low, high = corpus.low[first], corpus.high[first]
    active = np.diff(corpus.cum_active) > 0
    spans = [slice(low[i], high[i]) for i in recordings]
    lengths = (high - low)[recordings]
    offset = np.concatenate([[0], np.cumsum(lengths)])
    moved, renumbered = np.zeros(len(low), np.int64), np.full(len(low), -1)
    moved[recordings] = offset[:-1] - low[recordings]
    renumbered[recordings] = np.arange(len(recordings))
    rows = renumbered[corpus.recording] >= 0
    own = corpus.recording[rows]
    return dc.Corpus(
        signal=np.concatenate([corpus.signal[s] for s in spans]),
        cum_active=np.concatenate([[0], np.cumsum(np.concatenate([active[s] for s in spans]))]).astype(np.int32),
        start=corpus.start[rows] + moved[own], low=corpus.low[rows] + moved[own], high=corpus.high[rows] + moved[own],
        label=corpus.label[rows], source=corpus.source[rows], recording=renumbered[own],
        group=corpus.group[recordings], kind=corpus.kind[recordings], trusted=corpus.trusted[rows],
    )  # fmt: skip


def merged(a: dc.Corpus, b: dc.Corpus) -> dc.Corpus:
    later = {"start": len(a.signal), "low": len(a.signal), "high": len(a.signal), "recording": len(a.group)}
    parts = {
        f.name: np.concatenate([getattr(a, f.name), getattr(b, f.name) + later.get(f.name, 0)])
        if f.name in later else np.concatenate([getattr(a, f.name), getattr(b, f.name)])
        for f in fields(dc.Corpus) if f.name != "cum_active"
    }  # fmt: skip
    return dc.Corpus(**parts, cum_active=np.concatenate([a.cum_active, a.cum_active[-1] + b.cum_active[1:]]))


def corpus_of(recordings: list, kinds: list[str]) -> dc.Corpus:
    keep = [i for i, r in enumerate(recordings) if len(r.channels) >= WINDOW]
    recordings, kinds = [recordings[i] for i in keep], [kinds[i] for i in keep]
    bank = b2.bank_of(recordings)
    trusted, at = [], 0
    for r in recordings:
        starts = np.arange(0, len(r.channels) - WINDOW + 1, b2.HOP)
        lifting = bank.lifting[at : at + len(starts)] >= 0.5
        real = r.source == "recofit" and lifting.any()
        trusted.append(dc.b3.moves(r.channels, starts, lifting) if real else np.ones(len(starts), bool))
        at += len(starts)
    return dc.Corpus(**vars(bank), kind=np.array(kinds), trusted=np.concatenate(trusted))


def build_cache(_: argparse.Namespace) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    seen = {}
    for split in curriculum.SPLITS:
        new = corpus_of(*curriculum.everything_new(split))
        corpus = merged(without(dc.load_corpus(split), "recofit"), new)
        np.savez(CACHE / f"{split}.npz", **vars(corpus))
        seen[split] = set(corpus.group.tolist())
        windows = {s: int((corpus.source == i).sum()) for i, s in enumerate(b2.SOURCES)}
        print(f"{split}: {len(corpus.group):,} recordings, {len(corpus.signal) / RATE / 3600:.0f} h, windows {windows}, "
              f"{(~corpus.trusted).sum():,} not trusted", flush=True)  # fmt: skip
    if seen["train"] & seen["val"]:
        raise SystemExit("Somebody is in training and in validation")


def load_corpus(split: str) -> dc.Corpus:
    path = CACHE / f"{split}.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run `train_phased.py cache` first.")
    with np.load(path) as f:
        return dc.Corpus(**{k: f[k] for k in f.files})


# MARK: Validation windows


def beginnings(look: dc.Look, manifest: list[dict], seconds: float = 6.0) -> np.ndarray:
    """`[N]` bool, windows whose middle lies in the first seconds of a set: all that a set of three reps has."""
    first, offset = [], 0
    for m in manifest:
        first += [offset + round((s["start"] + 1.0) * RATE) for s in m["sets"]]
        offset += m["count"]
    first = np.array(first)
    middle = look.start + WINDOW // 2
    inside = look.set_id >= 0
    since = np.full(len(middle), -1.0)
    since[inside] = (middle[inside] - first[look.set_id[inside]]) / RATE
    return inside & (since >= 0) & (since <= seconds)


def doing(look: dc.Look, manifest: list[dict], names: tuple[str, ...]) -> np.ndarray:
    """`[N]` bool, windows of rest whose middle lies in one of these activities."""
    mask, offset = np.zeros(len(look.signal), bool), 0
    for m in manifest:
        for d in m["doing"]:
            if d["name"] in names:
                mask[offset + round(d["start"] * RATE) : offset + round(d["end"] * RATE)] = True
        offset += m["count"]
    return mask[look.start + WINDOW // 2] & (look.y == NULL_INDEX)


class Examiner:
    """`distill_champion`'s gauges, and those for what Phase D is about."""

    def __init__(self, quick: bool = False) -> None:
        self.looks = dc.validation_looks(quick)
        val = load_corpus("val")
        for kind in curriculum.DRILLS:
            self.looks[kind] = dc.look_at_kind(val, kind)
        self.looks["unracking"] = dc.look_at_kind(val, "unracking")
        manifest, look = read_manifest(dc.HERE / "streams/recofit_val"), self.looks["recofit_val"]
        self.early = beginnings(look, manifest)
        self.stretch = doing(look, manifest, curriculum.STRETCHES)
        self.others = (look.y == NULL_INDEX) & look.clear & ~self.stretch

    def __call__(self, model: torch.nn.Module, device: str) -> dict[str, dict[str, float]]:
        was_training = model.training
        model.eval()
        results = {}
        for name, look in self.looks.items():
            probability, active, embedding = dc.run_on(look, dc.judge_of(model), device)
            results[name] = dc.gauge(name, look, probability, active, embedding)
            if name == "recofit_val":
                results["phased"] = self.phased(look, probability, active)
        drills = [results.pop(k)["alarm"] for k in (*curriculum.DRILLS, "unracking")]
        results["phased"]["drills"] = float(np.mean(drills))
        model.train(was_training)
        return results

    def phased(self, look: dc.Look, probability: np.ndarray, active: np.ndarray) -> dict[str, float]:
        null = probability[:, NULL_INDEX]
        # What the detector still believes when the model hesitates (`KinetixReplay --doubt 2`).
        firm = (active >= 0.88) & (null < 0.05)
        rest = self.stretch | self.others
        lifts = np.r_[np.ones(self.early.sum()), np.zeros(rest.sum())]
        stretch = np.r_[np.ones(self.early.sum()), np.zeros(self.stretch.sum())]
        return {
            "early": float((active[self.early] >= 0.5).mean()), "early firm": float(firm[self.early].mean()),
            "early auroc": float(roc_auc_score(lifts, np.r_[active[self.early], active[rest]])),
            "stretch": float((active[self.stretch] >= 0.5).mean()), "stretch firm": float(firm[self.stretch].mean()),
            "stretch auroc": float(roc_auc_score(stretch, np.r_[active[self.early], active[self.stretch]])),
            "others": float((active[self.others] >= 0.5).mean()),
        }  # fmt: skip


def overall(results: dict[str, dict[str, float]]) -> float:
    """Phase C's number, plus how well the first reps of a set stand out from stretching."""
    p = results["phased"]
    return dc.overall(results) + 0.25 * p["early auroc"] + 0.25 * p["stretch auroc"] + 0.1 * p["early firm"] - 0.1 * p["drills"]


COLUMNS = (
    ("recofit_val", "f1"), ("recofit_val", "nll"), ("recofit_val", "auroc"), ("recofit_val", "unknown_auroc"),
    ("recofit_val", "neighbour"), ("phased", "early"), ("phased", "early firm"), ("phased", "early auroc"), ("phased", "stretch"),
    ("phased", "stretch firm"), ("phased", "stretch auroc"), ("phased", "others"), ("phased", "drills"), ("vgym_val", "f1"),
    ("vgym_val", "nll"), ("vgym_val", "rep_vs_hold"), ("openreal_val", "alarm"), ("strict", "shallow_vs_hold"),
    ("strict", "shallow>.18"), ("strict", "hold>.18"), ("pendulum", "hold>.18"), ("running", "alarm"),
)  # fmt: skip


def table(rows: dict[str, dict[str, dict[str, float]]]) -> str:
    lines = [["", *rows], ["---"] * (len(rows) + 1)]
    lines += [[f"{s.split('_')[0]} {k}", *(f"{r[s][k]:.4f}" for r in rows.values())] for s, k in COLUMNS]
    lines.append(["overall", *(f"{overall(r):.4f}" for r in rows.values())])
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


# MARK: Committee


def seat(paths: list[Path], names: list[float], readings: dict) -> list[dc.Member]:
    members = [dc.Member(p.stem, p, names=w) for p, w in zip(paths, names, strict=True)]
    middle = float(np.mean([readings[str(m.path)][2] for m in members]))
    return [
        replace(m, temperature=t, scale=scale, shift=shift - middle)
        for m in members for t, scale, shift in [readings[str(m.path)]]
    ]  # fmt: skip


def read(args: argparse.Namespace) -> None:
    """Aligns these models on validation windows, as `distill_champion.probe` does, and makes them the committee."""
    device, examiner, readings = default_device(), Examiner(), {}
    with mps_training_lock("phased-read"):
        for path in args.checkpoints:
            model, rows = load_checkpoint(path)[0].to(device), []
            for name in ("recofit_val", "vgym_val"):
                look = examiner.looks[name]
                z, _, a = dc.run_on(look, model.logits, device)
                known = look.clear & (look.y >= 0)
                rows.append((z[known], look.y[known], a[look.clear, 0], look.y[look.clear] != NULL_INDEX))
            readings[str(path)] = dc.fit_reading(*(list(c) for c in zip(*rows, strict=True)))
            print(f"{path.stem}: T {readings[str(path)][0]:.2f}, scale {readings[str(path)][1]:.2f}, shift {readings[str(path)][2]:+.2f}", flush=True)
        names = args.names or [1.0] * len(args.checkpoints)
        CACHE.joinpath("committee.json").write_text(json.dumps({"names": names, "readings": readings}, indent=1) + "\n")
        rows = {p.stem: examiner(load_checkpoint(p)[0].to(device), device) for p in args.checkpoints}
        rows["committee"] = examiner(committee().to(device), device)
    print(table(rows))


def committee() -> dc.Committee:
    found = json.loads((CACHE / "committee.json").read_text())
    paths = [Path(p) for p in found["readings"]]
    anchor = json.loads((dc.CACHE / "readings.json").read_text())
    return dc.Committee(seat(paths, found["names"], found["readings"]), dc.aligned(dc.ANCHOR, anchor))


# MARK: Drawing

# RecoFit's rest by what the person did. The names that are not here count once.
REST = dict.fromkeys(curriculum.STRETCHES, 6.0) | {"Arm Band Adjustment": 2.0, "Non-Exercise": 6.0, "Walk": 2.0,
                                                   "Running (treadmill)": 2.0, "Device on Table": 0.2}  # fmt: skip
DRILL = dict.fromkeys(curriculum.DRILLS, 1.5) | {"unracking": 2.5}


def drawing_weights(corpus: dc.Corpus, args: argparse.Namespace, emphasis: np.ndarray | None = None) -> np.ndarray:
    """Phase C's shares, with RecoFit's rest divided by activity and with every beginning of a real set drawn more."""
    emphasis = np.ones(len(corpus)) if emphasis is None else emphasis.copy()
    kind, y = corpus.kind[corpus.recording], corpus.y
    # In workouts, a window at the start of a set is one in twenty. In a set of three reps, all of them are.
    first = np.flatnonzero(np.r_[True, corpus.recording[1:] != corpus.recording[:-1]])
    began = corpus.start - corpus.start[first][corpus.recording]
    emphasis[(corpus.source == RECOFIT) & (y != NULL_INDEX) & (began < 12 * RATE)] *= args.early
    kinds = dc.NULL_KIND
    try:
        dc.NULL_KIND = kinds | DRILL
        weights = dc.drawing_weights(corpus, args.pendulum, emphasis)
    finally:
        dc.NULL_KIND = kinds
    rest = (y == NULL_INDEX) & (corpus.source == RECOFIT) & corpus.trusted
    share, weights[rest] = weights[rest].sum(), 0
    present = [k for k in np.unique(kind[rest]) if (rest & (kind == k)).sum() >= 20]
    say = {k: REST.get(k, 1.0 if k in curriculum.CARDIO else 0.6) * (args.stretch if k in curriculum.STRETCHES else 1) for k in present}
    # A label with little behind it would be learned by heart, so its weight goes with the root of its size.
    size = {k: math.sqrt((rest & (kind == k)).sum()) for k in present}
    total = sum(say[k] * size[k] for k in present)
    for k in present:
        mine = rest & (kind == k)
        weights[mine] = share * say[k] * size[k] / total * emphasis[mine] / emphasis[mine].sum()
    return weights / weights.sum()


MINE_EVERY = 5  # windows. Neighbours share four fifths of their samples, so they are about as hard.


def hardness(model: torch.nn.Module, cutter: b2.Cutter, strength: float) -> np.ndarray:
    """How much more often to draw what the model gets wrong, as in Phase C, and now among RecoFit's rest as well.

    Some of what people did while "stretching" is a real push-up or a real lunge. A window that the model is certain to be
    one of those is more likely labelled wrong than hard, and is drawn a quarter as often as the others.
    """
    corpus, rows = cutter.bank, np.arange(MINE_EVERY // 2, len(cutter.bank), MINE_EVERY)
    y, found = corpus.y[rows], b2.predict(model, cutter, rows)
    probability, active = found["probability"], found["active"]
    right = probability[np.arange(len(rows)), np.maximum(y, 0)]
    missed = np.where(y == NULL_INDEX, active, 1 - active)
    wrong = np.where(y == UNKNOWN_EXERCISE, missed, np.maximum(1 - right, missed))
    lifting = corpus.lifting[rows]
    wrong[(lifting > 0.05) & (lifting < 0.95)] = 0.3  # the edge of a set is unclear, not hard
    level = 1 + strength * np.minimum(wrong, 0.9)
    real_rest = (y == NULL_INDEX) & (corpus.source[rows] == RECOFIT)
    level[real_rest & (active > 0.97) & (probability[:, 1:].max(axis=1) > 0.9)] = 0.25
    return level[(np.arange(len(corpus)) // MINE_EVERY).clip(max=len(rows) - 1)]


# MARK: From the band to somebody's watch


def bridge(x: Tensor, recofit: Tensor, chance: float) -> Tensor:
    """`[B, 9, T]` as another watch on another arm might have recorded it.

    1. RecoFit's band is moved to the wrist by one fixed distance, though forearms and bands differ, so a few centimetres are
       added or taken away. Accelerations that come from turning grow or shrink with it.
    2. A strap gives. Under acceleration across the forearm the case rolls a little and comes back, and now and then it
       slips for good.
    3. Core Motion, a complementary filter and a simulator follow a turning arm with different delays, so gravity lags by
       up to a tenth of a second. The total that the accelerometer read stays what it was.
    """
    b, t, device = len(x), x.shape[2], x.device

    def uniform(low: float, high: float) -> Tensor:
        return torch.rand(b, device=device) * (high - low) + low

    metres = torch.where(recofit, uniform(-0.07, 0.07), uniform(-0.02, 0.02))
    x = b2.move_watch(x, metres * (uniform(0, 1) < chance))

    soft = F.avg_pool1d(F.pad(x[:, 1:2], (4, 4), mode="replicate"), 9, 1)[:, 0]
    give = soft * uniform(-0.12, 0.12)[:, None] * (uniform(0, 1) < chance)[:, None]  # radians for each g
    at, width = uniform(0, t), uniform(3, 15)
    slip = torch.sigmoid((torch.arange(t, device=device)[None] - at[:, None]) / width[:, None])
    slip = slip * (uniform(-0.2, 0.2) * (uniform(0, 1) < 0.3 * chance))[:, None]
    angle = (give + slip).clamp(-0.3, 0.3)
    c, s = angle.cos()[:, None], angle.sin()[:, None]
    parts = []
    for k in (0, 3, 6):
        ahead, across, up = x[:, k : k + 1], x[:, k + 1 : k + 2], x[:, k + 2 : k + 3]
        parts += [ahead, c * across - s * up, s * across + c * up]
    x = torch.cat(parts, dim=1)

    late = uniform(0, 5) * (uniform(0, 1) < 0.6 * chance)
    place = (torch.arange(t, device=device)[None] - late[:, None]).clamp(min=0)
    low = place.floor().long().clamp(max=t - 2)
    part = (place - low)[:, None]
    held = x[:, 6:9]
    index = low[:, None].expand(b, 3, t)
    gravity = held.gather(2, index) * (1 - part) + held.gather(2, index + 1) * part
    gravity = gravity / gravity.norm(dim=1, keepdim=True).clamp_min(1e-3)
    return torch.cat([x[:, 0:3] + held - gravity, x[:, 3:6], gravity], dim=1)


# MARK: Training


def told_only(corpus: dc.Corpus) -> np.ndarray:
    """`[N]` windows about which the committee is not asked: holds, drills and stretches."""
    return corpus.shows(*dc.STILL_KINDS, *curriculum.DRILLS, *curriculum.STRETCHES, "unracking", "running")


def grown(student: torch.nn.Module, kwargs: dict) -> tuple[torch.nn.Module, dict]:
    """The same conformer with one more block, a copy of the last one that starts out hardly doing anything."""
    from kinetix_ml.architectures import build_architecture

    kwargs = kwargs | {"blocks": len(student.blocks) + 1}
    larger = build_architecture("conv_conformer", **kwargs)
    state = student.state_dict()
    last = len(student.blocks) - 1
    state |= {k.replace(f"blocks.{last}.", f"blocks.{last + 1}."): v.clone() for k, v in state.items() if k.startswith(f"blocks.{last}.")}
    larger.load_state_dict(state)
    with torch.no_grad():
        block = larger.blocks[last + 1]
        for layer in (block.before.down, block.after.down, block.attention.out, block.convolution.body[3]):
            layer.weight.mul_(0.05)
            layer.bias.mul_(0.05)
    return larger, kwargs


def train(args: argparse.Namespace) -> None:
    device = default_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    corpus, examiner = load_corpus("train"), Examiner(quick=True)
    people = {json.dumps(m["group"]) for n in ("recofit_val", "openreal_val") for m in read_manifest(dc.HERE / "streams" / n)}
    if people & {json.dumps(g) for g in corpus.group.tolist()}:
        raise SystemExit("Somebody is in training and in validation")
    student, checkpoint = load_checkpoint(args.student)
    arch, kwargs = checkpoint["arch"], checkpoint["arch_kwargs"]
    if args.grow:
        student, kwargs = grown(student, kwargs)
    weigh = {"told": 1.0, "learnt": 1.0, "nameless": args.nameless, "active": args.activity,
             "relational": args.relational, "contrastive": args.contrastive}  # fmt: skip

    with mps_training_lock(f"phased-{arch}"):
        teachers = committee().to(device)
        cutter, student = b2.Cutter(corpus, device), student.to(device).train()
        for block in getattr(student, "blocks", ()):
            if hasattr(block, "drop"):
                block.drop = args.drop
        average, drawer, families = b2.Average(student, args.ema), b2.Drawer(corpus, rng), b2.likeness(device, args.family)
        drawer.use(drawing_weights(corpus, args))
        real = np.isin(corpus.source, [b2.SOURCES.index(s) for s in ("recofit", "wisdm", "realdisp")])
        still, quiet = corpus.shows(*dc.STILL_KINDS), told_only(corpus)
        roll = np.where(corpus.source == RECOFIT, RECOFIT_ROLL_DEG, AugmentConfig().roll_deg + 4)
        groups = [
            {"params": [p for p in student.parameters() if p.ndim >= 2], "weight_decay": args.decay},
            {"params": [p for p in student.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.98), fused=True)
        warmup = max(1, int(args.warmup * args.steps))

        def rate(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(args.steps - warmup, 1)))

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
        print(f"{arch}: {parameter_count(student):,} parameters on {device}, {len(corpus):,} windows", flush=True)
        results = {"start": examiner(average.model, device)}
        mine_at = {max(1, int(f * args.steps)) for f in args.mine}
        every, began, best, best_state, best_step = math.ceil(args.steps / args.evaluations), time.monotonic(), -math.inf, None, 0

        def tensor(values: np.ndarray, kind: torch.dtype | None = None) -> Tensor:
            return torch.from_numpy(values).to(device, kind)

        for step in range(1, args.steps + 1):
            if step in mine_at:
                drawer.use(drawing_weights(corpus, args, hardness(average.model, cutter, args.hard)))
                print(f"step {step}: looked for hard windows, {time.monotonic() - began:.0f} s", flush=True)
            row, start, y, lifting = drawer(args.batch)
            with torch.no_grad():
                y, lifting, held, alone = tensor(y), tensor(lifting), tensor(still[row]), tensor(quiet[row])
                set_of_planted = torch.isin(y, torch.tensor(dc.PLANTED, device=device)) & (lifting > 0)
                planted = held | set_of_planted
                x = cutter(start, row)
                # A planted wrist hardly turns, so moving the band along the arm says nothing about it.
                x = bridge(x, tensor(corpus.source[row] == RECOFIT) & ~set_of_planted, args.bridge)
                x = dc.alter(x, y, held, planted, tensor(roll[row], torch.float32), args.shallowest)
                counts = b1.decidable(y, lifting, b1.tilt_degrees(x), args.nothing, args.enough)
                batch = dc.Batch(x, y, lifting, counts, tensor(real[row]), planted | alone, held | (alone & (y == NULL_INDEX)))
            parts = dc.lesson(student, teachers, batch, families, args)
            loss = sum(weigh[k] * v for k, v in parts.items())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()
            schedule.step()
            average.update(student)
            if step == 100:
                print(f"{(time.monotonic() - began) * 10:.0f} ms a step", flush=True)
            if step % every == 0 or step == args.steps:
                results[str(step)] = found = examiner(average.model, device)
                print(f"step {step} {time.monotonic() - began:.0f}s overall {overall(found):.4f} "
                      + " ".join(f"{k} {v.item():.4f}" for k, v in parts.items()), flush=True)  # fmt: skip
                if not math.isfinite(loss.item()):
                    raise SystemExit("The loss is no longer a number")
                if overall(found) > best:
                    best, best_step = overall(found), step
                    best_state = {k: v.detach().cpu().clone() for k, v in average.model.state_dict().items()}
        last = average.model.cpu()
        del cutter, teachers, student
    print("\n" + table(results))
    settings = json.loads(json.dumps({k: v for k, v in vars(args).items() if k != "run"}, default=str))
    validation = {"script": "hillclimb/train_phased.py", "settings": settings, "history": results, "best_step": best_step,
                  "teachers": list(json.loads((CACHE / "committee.json").read_text())["readings"])}  # fmt: skip
    save_checkpoint(args.out.with_stem(args.out.stem + "_last"), last, b2.TRAINED_ON, validation, arch=arch, arch_kwargs=kwargs)
    last.load_state_dict(best_state)
    save_checkpoint(args.out, last, b2.TRAINED_ON, validation, arch=arch, arch_kwargs=kwargs)
    print(f"Saved {args.out}, from step {best_step}")


# MARK: Finishing


def soup(args: argparse.Namespace) -> None:
    """The weighted mean of checkpoints that all went on from the same one."""
    loaded = [load_checkpoint(p) for p in args.checkpoints]
    weights = np.array(args.weights or [1.0] * len(loaded), float)
    weights /= weights.sum()
    model, checkpoint = loaded[0]
    if len({json.dumps([c["arch"], c["arch_kwargs"]], sort_keys=True) for _, c in loaded}) > 1:
        raise SystemExit("These are not all the same network")
    states = [m.state_dict() for m, _ in loaded]
    model.load_state_dict({
        k: sum(float(w) * s[k] for w, s in zip(weights, states, strict=True)) if v.is_floating_point() else v
        for k, v in states[0].items()
    })  # fmt: skip
    validation = {"average_of": [str(p) for p in args.checkpoints], "weights": weights.tolist()}
    if args.activity_shift or args.class_shift != "{}":
        dc.shift_heads(model, args.activity_shift, json.loads(args.class_shift))
        validation["calibration"] = {"activity_shift": args.activity_shift, "class_shift": args.class_shift}
    save_checkpoint(args.out, model, checkpoint["data"], validation, arch=checkpoint["arch"], arch_kwargs=checkpoint["arch_kwargs"])
    print(f"Saved {args.out}: {validation}")


def compare(args: argparse.Namespace) -> None:
    device, examiner = default_device(), Examiner()
    with mps_training_lock("phased-compare"):
        print(table({p.stem: examiner(load_checkpoint(p)[0].to(device), device) for p in args.checkpoints}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("cache").set_defaults(run=build_cache)
    r = commands.add_parser("read")
    r.set_defaults(run=read)
    r.add_argument("checkpoints", type=Path, nargs="+")
    r.add_argument("--names", type=float, nargs="*", help="how much each one's name for a lift counts")
    t = commands.add_parser("train")
    t.set_defaults(run=train)
    t.add_argument("--student", type=Path, required=True, help="the checkpoint to start from")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--grow", action="store_true", help="add a block to a conformer first")
    for name, kind, default, text in (
        ("steps", int, 4000, None), ("batch", int, 512, None), ("lr", float, 4e-4, None), ("decay", float, 0.05, None),
        ("warmup", float, 0.08, None), ("ema", float, 0.999, None), ("evaluations", int, 4, None),
        ("seed", int, 0, "of the draws, never of who is held out"),
        ("match", float, 0.45, "share of windows blended for the committee to judge alone"),
        ("trust", float, 0.5, "weight of the committee against the labels on plain windows"),
        ("temperature", float, 2.0, None), ("smoothing", float, 0.04, None), ("nameless", float, 0.3, None),
        ("activity", float, 1.5, None), ("relational", float, 8.0, None), ("contrastive", float, 0.3, None),
        ("family", float, 2.5, "how much harder look-alikes are pushed apart in the embedding"),
        ("pendulum", float, 2.5, "share of steady swings among the simulator's rest"),
        ("stretch", float, 1.0, "how much more RecoFit's stretches count among its rest"),
        ("early", float, 2.5, "how much more often the first 12 s of a real set are drawn"),
        ("bridge", float, 0.5, "chance of each of the changes that `bridge` makes"),
        ("shallowest", float, 6.5, "degrees of tilt that a rep keeps when it is scaled down"),
        ("nothing", float, 4.5, "degrees of tilt under which a planted window is left out"),
        ("enough", float, 6.0, "degrees of tilt from which it counts in full"),
        ("drop", float, 0.1, None), ("hard", float, 3.0, None),
    ):  # fmt: skip
        t.add_argument(f"--{name}", type=kind, default=default, help=text)
    t.add_argument("--mine", type=float, nargs="*", default=[0.0, 0.5], help="when to look for hard windows")
    s = commands.add_parser("soup")
    s.set_defaults(run=soup)
    s.add_argument("checkpoints", type=Path, nargs="+")
    s.add_argument("--weights", type=float, nargs="*")
    s.add_argument("--activity-shift", type=float, default=0.0)
    s.add_argument("--class-shift", default="{}", help="JSON of exercise ids and what to add to their logits")
    s.add_argument("--out", type=Path, required=True)
    c = commands.add_parser("compare")
    c.set_defaults(run=compare)
    c.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()


