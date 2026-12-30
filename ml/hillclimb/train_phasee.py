"""Phase E: networks that know a loaded arm, and one of them that learned from all three families.

    uv run python hillclimb/phasee_corpus.py                                   # the training data, once, no GPU
    uv run python hillclimb/train_phasee.py read A.pt B.pt C.pt --anchor D.pt   # makes these the committee
    uv run python hillclimb/train_phasee.py train --student old.pt --out new.pt
    uv run python hillclimb/train_phasee.py train --student old.pt --grow --out new.pt          # one more block
    uv run python hillclimb/train_phasee.py train --scratch '{"blocks": 4, "width": 136}' --out new.pt
    uv run python hillclimb/train_phasee.py soup A.pt B.pt --weights 0.7 0.3 --out C.pt
    uv run python hillclimb/train_phasee.py compare A.pt B.pt                  # window by window
    uv run python hillclimb/train_phasee.py compare A.pt --watch               # every exercise of the real Apple Watch

The lessons are those of Phase C and D: labels, a committee, and blends that only the committee judges. What is new is
how a recorded window becomes the one that is learned from.

1. **Tremor belongs to the arm and not to the lift.** `shaken` lends simulated windows, sets and rest alike, the tremor of
   RecoFit's training people and an arm that turns about its own axis. Without it the network could tell the 15 lifts of
   real people from the 16 simulated ones by the trembling alone, and it did.
2. **Pace.** A third of the sets are slowed down to as little as 0.42 of their pace. The tremor keeps its own.
3. **RecoFit's band turns less than a wrist.** With the palms up it is behind by 88 degrees (`FOREARM_LAG`). Half of its
   curls are turned to where a watch would have been.

How `candidates/phasee_candidate.pt` came about, in hillclimb/candidates/phasee. The training data grew between the
runs, so today's code trains a close relative and not the same weights.

    read champion phasec_res2tcn b3_dual_branch --names 2 1 1 --anchor phasec_anchor_wave6b
    train --student phasec_res2tcn --steps 4000 --seed 1                      = res_a      teacher E2
    train --student b3_dual_branch --steps 4000 --seed 2                      = dual_a     teacher E3
    train --student champion --grow --steps 4500 --seed 3                     = conf4_a    teacher E1, four blocks
    read res_a dual_a conf4_a --names 1.5 0.8 1.5 --anchor champion --say 0.5 0.4       and again with every better res_*
    train --same --student res_a ... in six rounds of 3000 to 4500 steps      = res_b to res_h, the last is the candidate

It is not in the watch app. On the validation score it ties with the Phase C champion, and it was the best of fourteen that
were scored there. On the real Apple Watch it is far ahead at naming, and one rep too many slips in more often, because
`RepEnds.trimmed` in SharedCore keeps the last movement of a set whenever the model is sure of it, and this one is.
The conformers learned the pulls as well but never the slow way back of a cable row, whatever the committee said.

The older teachers fail at exactly these, so they are asked about the window before it was shaken, and not at all about
slow ones and the new simulated sets. With `--same` the committee knows as much as the student will and sees the same.

MM-Fit and the test streams are never opened. RecoFit is divided with seed 0. Everything is chosen on validation people.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import distill_champion as dc
import numpy as np
import phased_curriculum as phased
import phasee_corpus
import torch
import train_b1_res2tcn as b1
import train_b2_conformer as b2
from corpus import RATE, read_manifest
from gpu_lock import mps_training_lock
from sklearn.metrics import roc_auc_score
from torch import Tensor
from torch.nn import functional as F
from train_phased import REST, beginnings, bridge, doing

from kinetix_ml.architectures import build_architecture
from kinetix_ml.architectures.phasee import SUCCESSORS, successor
from kinetix_ml.datasets import (
    CONTEXT,
    MARGIN,
    RECOFIT_ROLL_DEG,
    WINDOW,
    AugmentConfig,
    rotate_channels,
    rotation_matrices,
    tempo_warp,
)
from kinetix_ml.labels import CLASS_LABELS, ML_ROOT, NULL_INDEX, NUM_CLASSES, UNKNOWN_EXERCISE, index_of
from kinetix_ml.model import parameter_count
from kinetix_ml.train import default_device, load_checkpoint, save_checkpoint

RECOFIT = b2.SOURCES.index("recofit")
SIMULATED = [b2.SOURCES.index(s) for s in ("synthetic", "vgym")]
WATCH = ML_ROOT / "data/public/applewatch_gym/applewatch_gym_val"
# Labelled as rest or stretching, and really a set of reps. Seconds in recordings of validation people.
MISLABELLED = {"recofit-81 file 57.0": (1140, 1356), "recofit-454 file 102.0": (1594,)}


def open_model(path: Path) -> tuple[torch.nn.Module, str, dict]:
    """A checkpoint as a Phase E network. One of an earlier phase goes on from where it was."""
    model, checkpoint = load_checkpoint(path)
    arch, kwargs = checkpoint.get("arch"), checkpoint["arch_kwargs"]
    if arch in SUCCESSORS:
        model, arch = successor(arch, kwargs, model.state_dict())
    return model, arch, kwargs


def grown(student: torch.nn.Module, kwargs: dict) -> tuple[torch.nn.Module, dict]:
    """The same conformer with one more block, a copy of the last one that starts out hardly doing anything."""
    last = len(student.blocks) - 1
    kwargs = kwargs | {"blocks": last + 2}
    larger, state = build_architecture("phasee_conformer", **kwargs), student.state_dict()
    old, new = f"blocks.{last}.", f"blocks.{last + 1}."
    larger.load_state_dict(state | {new + k.removeprefix(old): v.clone() for k, v in state.items() if k.startswith(old)})
    block = larger.blocks[last + 1]
    with torch.no_grad():
        for layer in (block.before.down, block.after.down, block.attention.out, block.convolution.body[3]):
            layer.weight.mul_(0.05)
            layer.bias.mul_(0.05)
    return larger, kwargs


# MARK: Validation windows


class Watch:
    """The Apple Watch validation person, exercise by exercise."""

    def __init__(self) -> None:
        manifest = read_manifest(WATCH)
        self.look = dc.look_at(WATCH)
        self.names = np.array([(s["slug"] or "") + "|" + s["name"] for m in manifest for s in m["sets"]])

    def rows(self) -> list[tuple[str, int | None, np.ndarray]]:
        """Each exercise, its class if it has one, and its windows. All sets of one class count together."""
        inside = self.look.set_id >= 0
        name = np.where(inside, self.names[self.look.set_id], "")
        slug = np.array([n.split("|")[0] or n.split("|")[-1] for n in name])
        return [(s, index_of(s) if s in CLASS_LABELS else None, inside & (slug == s)) for s in np.unique(slug[inside]).tolist()]

    def __call__(self, probability: np.ndarray, active: np.ndarray) -> dict[str, dict[str, float]]:
        named = dc._named(probability)
        result = {}
        for name, label, rows in self.rows():
            r = {"windows": int(rows.sum()), "active": float((active[rows] >= 0.5).mean()), "null": float(probability[rows, NULL_INDEX].mean())}
            if label is not None:
                r |= {"own": float(probability[rows, label].mean()), "top1": float((named[rows].argmax(axis=1) == label).mean())}
            order = probability[rows].mean(axis=0).argsort()[::-1][:3]
            r["seen as"] = ", ".join(f"{CLASS_LABELS[i]} {probability[rows, i].mean():.2f}" for i in order)
            result[name] = r
        return result


class Examiner:
    """The gauges of Phases C and D, and those of Phase E: a real Apple Watch, slow loaded sets and trembling holds."""

    def __init__(self, quick: bool = False) -> None:
        every = {"openreal_val": 3, "vgym_val": 8} if quick else {"vgym_val": 2}
        self.looks = {}
        for name in dc.VAL_STREAMS:
            prefix = b2.VIRTUAL_GYM / "episodes_val" if name == "vgym_val" else dc.HERE / "streams" / name
            self.looks[name] = dc.look_at(prefix, every.get(name, 1))
        self.looks["pendulum"] = dc.look_at_kind(phasee_corpus.load_piece("pendulum", "val"), "pendulum-hang", held=True)
        self.looks["running"] = dc.look_at_kind(phasee_corpus.load_piece("runners", "val"), "running")
        drills = phasee_corpus.load_piece("drills", "val")
        for kind in phased.DRILLS:
            self.looks[kind] = dc.look_at_kind(drills, kind)
        self.looks["unracking"] = dc.look_at_kind(phasee_corpus.load_piece("unracking", "val"), "unracking")
        manifest, look = read_manifest(dc.HERE / "streams/recofit_val"), self.looks["recofit_val"]
        wrong, offset = np.zeros(len(look.signal), bool), 0
        for m in manifest:
            for at in MISLABELLED.get(m["name"], ()):
                wrong[offset + round((at - 15) * RATE) : offset + round((at + 75) * RATE)] = True
            offset += m["count"]
        right = ~wrong[look.start + WINDOW // 2]
        self.early = beginnings(look, manifest)
        self.stretch = doing(look, manifest, phased.STRETCHES) & right
        self.others = (look.y == NULL_INDEX) & look.clear & ~self.stretch & right
        self.watch = Watch()
        self.loaded = {name: self.look_at_piece(name) for name in ("sets", "rest")}

    @staticmethod
    def look_at_piece(name: str) -> dc.Look:
        c = phasee_corpus.load_piece(name, "val")
        lifting, no = c.lifting, np.zeros(len(c), bool)
        return dc.Look(c.signal.astype(np.float32), c.start, c.y, (lifting <= 0.02) | (lifting >= 0.98), no, no, no, np.full(len(c), -1), c.recording)

    def __call__(self, model: torch.nn.Module, device: str) -> dict[str, dict]:
        was_training = model.training
        model.eval()
        judge, results = dc.judge_of(model), {}
        for name, look in self.looks.items():
            probability, active, embedding = dc.run_on(look, judge, device)
            results[name] = dc.gauge(name, look, probability, active, embedding)
            if name == "recofit_val":
                results["phased"] = self.beginnings_and_rest(probability, active)
        drills = [results.pop(k)["alarm"] for k in (*phased.DRILLS, "unracking")]
        results["phased"]["drills"] = float(np.mean(drills))

        probability, active, _ = dc.run_on(self.watch.look, judge, device)
        by_exercise = self.watch(probability, active)
        named = [r for r in by_exercise.values() if "own" in r]
        results["watch"] = {
            "top1": float(np.mean([r["top1"] for r in named])), "own": float(np.mean([r["own"] for r in named])),
            "active": float(np.mean([r["active"] for r in by_exercise.values()])),
            "pull-up": by_exercise["pull-up"]["own"], "row active": by_exercise["seated-cable-row"]["active"],
            "wrist curl active": by_exercise["Dumbbell Wrist Curl"]["active"],
        }  # fmt: skip
        results["_exercises"] = by_exercise

        look = self.loaded["sets"]
        probability, active, _ = dc.run_on(look, judge, device)
        lifts = look.clear & (look.y > NULL_INDEX)
        nameless = look.clear & (look.y == UNKNOWN_EXERCISE)
        named = dc._named(probability[lifts]).argmax(axis=1) == look.y[lifts]
        hold = dc.run_on(self.loaded["rest"], judge, device)[1]
        results["loaded"] = {
            "top1": dc._macro(named.astype(float), look.y[lifts]), "active": dc._macro((active[lifts] >= 0.5).astype(float), look.y[lifts]),
            "nameless active": float((active[nameless] >= 0.5).mean()), "hold>.5": float((hold >= 0.5).mean()),
        }  # fmt: skip
        model.train(was_training)
        return results

    def beginnings_and_rest(self, probability: np.ndarray, active: np.ndarray) -> dict[str, float]:
        firm = (active >= 0.88) & (probability[:, NULL_INDEX] < 0.05)  # what a hesitant model still gets across
        rest = self.stretch | self.others

        def apart(mask: np.ndarray) -> float:
            truth = np.r_[np.ones(self.early.sum()), np.zeros(mask.sum())]
            return float(roc_auc_score(truth, np.r_[active[self.early], active[mask]]))

        return {
            "early": float((active[self.early] >= 0.5).mean()), "early firm": float(firm[self.early].mean()), "early auroc": apart(rest),
            "stretch": float((active[self.stretch] >= 0.5).mean()), "stretch firm": float(firm[self.stretch].mean()),
            "stretch auroc": apart(self.stretch), "others": float((active[self.others] >= 0.5).mean()),
        }  # fmt: skip


def overall(results: dict[str, dict]) -> float:
    """One number to pick a step by. RecoFit's 14 people weigh more than the one with the Apple Watch."""
    p, w, s = results["phased"], results["watch"], results["loaded"]
    before = dc.overall(results) + 0.25 * p["early auroc"] + 0.25 * p["stretch auroc"] + 0.1 * p["early firm"] - 0.1 * p["drills"]
    return before + 0.15 * w["top1"] + 0.05 * w["own"] + 0.15 * w["active"] + 0.05 * s["top1"] - 0.1 * s["hold>.5"]


COLUMNS = (
    ("recofit_val", "f1"), ("recofit_val", "nll"), ("recofit_val", "auroc"), ("recofit_val", "unknown_auroc"),
    ("recofit_val", "unknown_active"), ("recofit_val", "neighbour"), ("phased", "early"), ("phased", "early firm"),
    ("phased", "early auroc"), ("phased", "stretch"), ("phased", "stretch firm"), ("phased", "stretch auroc"), ("phased", "others"),
    ("phased", "drills"), ("vgym_val", "f1"), ("vgym_val", "nll"), ("vgym_val", "rep_vs_hold"), ("openreal_val", "alarm"),
    ("strict", "shallow_vs_hold"), ("strict", "shallow>.18"), ("strict", "hold>.18"), ("pendulum", "hold>.18"), ("running", "alarm"),
    ("watch", "top1"), ("watch", "own"), ("watch", "active"), ("watch", "pull-up"), ("watch", "row active"), ("watch", "wrist curl active"),
    ("loaded", "top1"), ("loaded", "active"), ("loaded", "nameless active"), ("loaded", "hold>.5"),
)  # fmt: skip


def table(rows: dict[str, dict[str, dict]]) -> str:
    lines = [["", *rows], ["---"] * (len(rows) + 1)]
    lines += [[f"{s.split('_')[0]} {k}", *(f"{r[s][k]:.4f}" for r in rows.values())] for s, k in COLUMNS]
    lines.append(["overall", *(f"{overall(r):.4f}" for r in rows.values())])
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def watch_table(rows: dict[str, dict[str, dict]]) -> str:
    lines = [["exercise", "model", "windows", "active", "null", "own", "top 1", "seen as"], ["---"] * 8]
    for exercise in next(iter(rows.values()))["_exercises"]:
        for model, r in rows.items():
            e = r["_exercises"][exercise]
            own = [f"{e[k]:.2f}" if k in e else "-" for k in ("own", "top1")]
            lines.append([exercise, model, str(e["windows"]), f"{e['active']:.2f}", f"{e['null']:.2f}", *own, e["seen as"]])
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


# MARK: Committee


def read(args: argparse.Namespace) -> None:
    """Brings these models to one temperature and activity bias on validation windows, and makes them the committee."""
    device, examiner, readings = default_device(), Examiner(), {}
    with mps_training_lock("phasee-read"):
        for path in [*args.checkpoints, *([args.anchor] if args.anchor else [])]:
            model, rows = load_checkpoint(path)[0].to(device), []
            # The anchor is only ever asked about real people, so it is read on those.
            for name in ("recofit_val",) if path == args.anchor else ("recofit_val", "vgym_val"):
                look = examiner.looks[name]
                z, _, a = dc.run_on(look, model.logits, device)
                known = look.clear & (look.y >= 0)
                rows.append((z[known], look.y[known], a[look.clear, 0], look.y[look.clear] != NULL_INDEX))
            readings[str(path)] = dc.fit_reading(*(list(c) for c in zip(*rows, strict=True)))
            print(f"{path.stem}: T {readings[str(path)][0]:.2f}, scale {readings[str(path)][1]:.2f}, shift {readings[str(path)][2]:+.2f}", flush=True)
        found = {"names": args.names or [1.0] * len(args.checkpoints), "members": [str(p) for p in args.checkpoints], "readings": readings,
                 "anchor": args.anchor and [str(args.anchor), *args.say]}  # fmt: skip
        phasee_corpus.CACHE.joinpath("committee.json").write_text(json.dumps(found, indent=1) + "\n")
        rows = {p.stem: examiner(load_checkpoint(p)[0].to(device), device) for p in args.checkpoints}
        rows["committee"] = examiner(committee().to(device), device)
    print(table(rows))


def committee() -> dc.Committee:
    """All shifts have a common part, which is how careful the models are on average. It stays, only differences go."""
    found = json.loads((phasee_corpus.CACHE / "committee.json").read_text())
    middle = float(np.mean([found["readings"][m][2] for m in found["members"]]))

    def seat(member: dc.Member) -> dc.Member:
        temperature, scale, shift = found["readings"][str(member.path)]
        return replace(member, temperature=temperature, scale=scale, shift=shift - middle)

    members = [seat(dc.Member(Path(m).stem, Path(m), names=w)) for m, w in zip(found["members"], found["names"], strict=True)]
    if not found["anchor"]:
        return dc.Committee(members)
    path, names, activity = found["anchor"]
    return dc.Committee(members, seat(dc.Member(Path(path).stem, Path(path), names=names, activity=activity)))


# MARK: Drawing

NULL_SHARE, UNKNOWN_SHARE = 0.33, 0.14
NULL_SOURCES = {"synthetic": 0.18, "vgym": 0.18, "recofit": 0.31, "wisdm": 0.23, "realdisp": 0.10}
UNKNOWN_SOURCES = {"recofit": 0.58, "realdisp": 0.12, "synthetic": 0.30}
LIFT_SOURCES = {"synthetic": 1.3, "vgym": 1.8, "recofit": 2.6}
# Where two lifts look the same on the wrist, the one that more people do has the larger share and wins.
CLASS_SHARE = b2.CLASS_SHARE | {
    index_of(slug): share
    for slug, share in {"pull-up": 3.0, "seated-cable-row": 1.5, "lat-pulldown": 1.3, "dumbbell-bicep-curl": 1.5,
                        "dumbbell-lateral-raise": 1.4, "dumbbell-rear-delt-fly": 0.8}.items()
}  # fmt: skip
# "around" was 5. In the gym's quick sets every slow window in the pose of a lift is from before or after, and so the
# slow half of a real rep passed for rest.
NULL_KIND = dc.NULL_KIND | dict.fromkeys(phased.DRILLS, 1.5) | {
    "around": 3.5, "getting-ready": 9.0, "holding-on": 5.0, "unracking": 2.5, "loaded-hold": 4.0, "dead-hang": 3.0, "settling": 4.0, "drill-on-the-spot": 1.0,
}  # fmt: skip


# RecoFit's rest by what the person did. Who holds on to a treadmill rocks over a planted hand, as in push-ups.
REAL_REST = REST | {"Running (treadmill)": 6.0, "Walk": 3.0, "Elliptical machine": 2.0, "Jump Rope": 1.5}


def drawing_weights(corpus: dc.Corpus, args: argparse.Namespace, emphasis: np.ndarray | None = None) -> np.ndarray:
    """The chance of each window: first its class or the lack of one, then the source, then what somebody did.

    `emphasis` moves draws to the harder windows within such a share and changes no share.
    """
    names, kind = np.unique(corpus.kind, return_inverse=True)
    y, kind, weights = corpus.y, kind.astype(np.int16)[corpus.recording], np.zeros(len(corpus))
    emphasis = np.ones(len(corpus)) if emphasis is None else emphasis.copy()
    # In workouts, a window at the start of a set is one in twenty. In a set of three reps, all of them are.
    first = np.flatnonzero(np.r_[True, corpus.recording[1:] != corpus.recording[:-1]])
    began = corpus.start - corpus.start[first][corpus.recording]
    emphasis[(corpus.source == RECOFIT) & (y != NULL_INDEX) & (began < 12 * RATE)] *= args.early
    # Few recordings, but every heavy triple is one of them, and the detector has five seconds to believe in it.
    emphasis[np.char.startswith(corpus.group.astype(str), "synthetic-short")[corpus.recording] & (y != NULL_INDEX)] *= args.short
    # The simulators know to the sample when a set begins and ends. A model that is late to let go costs a rep too many.
    emphasis[np.isin(corpus.source, SIMULATED) & (corpus.lifting > 0.05) & (y == NULL_INDEX)] *= args.edge
    kinds = NULL_KIND | {"pendulum-hang": args.pendulum}

    def fill(rows: np.ndarray, share: float) -> None:
        weights[rows] = share * emphasis[rows] / emphasis[rows].sum()

    def fill_kinds(rows: np.ndarray, share: float, real: bool) -> None:
        present, counts = np.unique(kind[rows], return_counts=True)
        if real:  # RecoFit's rest by activity. One with little behind it would be learned by heart, hence the root.
            say = [REAL_REST.get(names[k], 1.0 if names[k] in phased.CARDIO else 0.6) * math.sqrt(c) for k, c in zip(present, counts, strict=True)]
        else:
            say = [kinds.get(names[k], 1.0) for k in present]
        for k, s in zip(present, say, strict=True):
            fill(rows & (kind == k), share * s / sum(say))

    def fill_sources(label: int, share: float, by_source: dict[str, float]) -> None:
        rows = {s: (y == label) & corpus.trusted & (corpus.source == b2.SOURCES.index(s)) for s in by_source}
        rows = {s: r for s, r in rows.items() if r.any()}
        total = sum(by_source[s] for s in rows)
        for source, mine in rows.items():
            part = share * by_source[source] / total
            if label == NULL_INDEX and source in ("synthetic", "vgym", "recofit"):
                fill_kinds(mine, part, source == "recofit")
            else:
                fill(mine, part)

    fill_sources(NULL_INDEX, NULL_SHARE, NULL_SOURCES)
    fill_sources(UNKNOWN_EXERCISE, UNKNOWN_SHARE, UNKNOWN_SOURCES)
    parts = {c: CLASS_SHARE.get(c, 1.0) for c in range(1, NUM_CLASSES)}
    for label, part in parts.items():
        share = (1 - NULL_SHARE - UNKNOWN_SHARE) * part / sum(parts.values())
        fill_sources(label, share, dc.REAL_FIRST.get(label, LIFT_SOURCES))
    return weights / weights.sum()


class Cutter(b2.Cutter):
    """B2's, for samples that are on the GPU already."""

    def __init__(self, bank: dc.Corpus, signal: Tensor, device: str) -> None:
        self.bank, self.signal, self.device = bank, signal, device
        self.reach = torch.arange(CONTEXT, device=device) - MARGIN


@torch.no_grad()
def predict(model: torch.nn.Module, cutter: Cutter, rows: np.ndarray, batch: int = 4096) -> dict[str, np.ndarray]:
    """`train_b2_conformer.predict`, with every other window of a simulated set at 0.6 of its pace, as in a real gym."""
    was_training = model.training
    model.eval()
    probability, active, corpus = [], [], cutter.bank
    slow = np.isin(corpus.source[rows], SIMULATED) & (np.arange(len(rows)) % 2 == 0)
    for i in range(0, len(rows), batch):
        r = rows[i : i + batch]
        tempo = torch.from_numpy(np.where(slow[i : i + batch], 0.6, 1.0)).to(cutter.device, torch.float32)
        out = model(warped(cutter(corpus.start[r], r), tempo))
        probability.append(out.class_logits.softmax(dim=1).cpu())
        active.append(out.active_prob[:, 0].cpu())
    model.train(was_training)
    return {"probability": torch.cat(probability).numpy(), "active": torch.cat(active).numpy()}


MINE_EVERY = 5  # windows. Neighbours share four fifths of their samples, so they are about as hard.


def hardness(model: torch.nn.Module, cutter: Cutter, strength: float) -> np.ndarray:
    """How much more often to draw what the model gets wrong. See `train_phased.hardness`."""
    corpus, rows = cutter.bank, np.arange(MINE_EVERY // 2, len(cutter.bank), MINE_EVERY)
    y, found = corpus.y[rows], predict(model, cutter, rows)
    probability, active = found["probability"], found["active"]
    if not (np.isfinite(active).all() and np.isfinite(probability).all()):
        raise SystemExit("The model says something that is no number about a window of the corpus")
    right = probability[np.arange(len(rows)), np.maximum(y, 0)]
    missed = np.where(y == NULL_INDEX, active, 1 - active)
    wrong = np.where(y == UNKNOWN_EXERCISE, missed, np.maximum(1 - right, missed))
    lifting = corpus.lifting[rows]
    # The edge of a real set is unclear, not hard. That of a simulated one is known.
    edge = (lifting > 0.05) & (lifting < 0.95)
    wrong[edge] = np.where(np.isin(corpus.source[rows], SIMULATED), np.abs(active - ((lifting - 0.3) / 0.4).clip(0, 1)), 0.3)[edge]
    level = 1 + strength * np.minimum(wrong, 0.9)
    # Some of what people did while "stretching" is a real push-up. Rest that the model is certain about is a wrong label.
    real_rest = (y == NULL_INDEX) & (corpus.source[rows] == RECOFIT)
    level[real_rest & (active > 0.97) & (probability[:, 1:].max(axis=1) > 0.9)] = 0.25
    return level[(np.arange(len(corpus)) // MINE_EVERY).clip(max=len(rows) - 1)]


# MARK: From a recording to somebody's watch

# Degrees that the skin under RecoFit's band, high on the forearm, stays behind a wrist that turns. Measured on training
# people as the roll that brings their gravity in line with the Virtual Gym's wrists: +88 for curls (middle half of the
# sets 50 to 105), which turn the palm up, and -20 (-138 to -4) for lateral raises, which turn it down. Extensions with
# a neutral grip are off by 18 and need nothing. Chance, least and most.
FOREARM_LAG = {"dumbbell-bicep-curl": (0.55, 45.0, 100.0), "dumbbell-lateral-raise": (0.35, -50.0, 0.0)}
NEAR = 9  # samples of smoothing that tell movement from tremor, as in `architectures.phasee`


def smoothed(x: Tensor) -> Tensor:
    return F.avg_pool1d(F.pad(x, (NEAR // 2, NEAR // 2), mode="replicate"), NEAR, 1)


def warped(x: Tensor, tempo: Tensor) -> Tensor:
    """`[B, 9, 168]` to `[B, 9, 128]` at another pace. Muscles tremble at their own, so the tremor is left as it was."""
    move = smoothed(x[:, 0:6])
    rough = (x[:, 0:6] - move)[:, :, MARGIN : MARGIN + WINDOW]
    y = tempo_warp(torch.cat([move, x[:, 6:9]], dim=1), tempo)
    return torch.cat([y[:, 0:6] + rough, y[:, 6:9]], dim=1)


def about_the_forearm(degrees: Tensor) -> Tensor:
    zero = torch.zeros_like(degrees)
    return rotation_matrices(torch.stack([degrees * math.pi / 180, zero, zero], dim=1))


def shaken(x: Tensor, donors: Tensor, chosen: Tensor) -> Tensor:
    """The chosen windows as an arm under load would have moved them.

    Args:
        donors: `[B, 9, 128]` windows of sets that RecoFit's training people did. Only their tremor is taken.
    """
    b, t, device = len(x), x.shape[2], x.device
    # The forearm turns to and fro about its own axis, at 0.2 to 2.5 Hz and by 0.05 to 0.5 rad/s.
    clock = torch.arange(t, device=device) / RATE
    pace = 0.2 * torch.exp(torch.rand(b, 3, 1, device=device) * math.log(12.5))
    phase = 2 * math.pi * (pace * clock + torch.rand(b, 3, 1, device=device))
    size = 0.05 * torch.exp(torch.rand(b, 1, 1, device=device) * math.log(10.0)) * torch.rand(b, 3, 1, device=device)
    width = (size / (2 * math.pi * pace)).clamp(max=0.35)  # radians
    angle, rate = (width * torch.sin(phase)).sum(dim=1), (width * 2 * math.pi * pace * torch.cos(phase)).sum(dim=1)
    c, s = angle.cos()[:, None], angle.sin()[:, None]
    parts = []
    for k in (0, 3, 6):  # the watch turns by the angle, so what it sees turns back
        along, y, z = x[:, k : k + 1], x[:, k + 1 : k + 2], x[:, k + 2 : k + 3]
        parts += [along + rate[:, None] if k == 3 else along, c * y + s * z, c * z - s * y]
    turned = torch.cat(parts, dim=1)
    tremor = donors[:, 0:6] - smoothed(donors[:, 0:6])
    strength = 0.4 + 1.0 * torch.rand(b, 1, 1, device=device)
    turned = torch.cat([turned[:, 0:6] + strength * tremor, turned[:, 6:9]], dim=1)
    return torch.where(chosen[:, None, None], turned, x)


class Alteration:
    """Everything between a window of the corpus and the two versions of it that student and committee see."""

    def __init__(self, corpus: dc.Corpus, cutter: Cutter, rng: np.random.Generator, args: argparse.Namespace, device: str) -> None:
        self.corpus, self.cutter, self.rng, self.args, self.device = corpus, cutter, rng, args, device
        self.roll = np.where(corpus.source == RECOFIT, RECOFIT_ROLL_DEG, AugmentConfig().roll_deg + 4)
        self.held = corpus.shows(*dc.STILL_KINDS)
        self.donors = np.flatnonzero((corpus.source == RECOFIT) & corpus.trusted & (corpus.lifting >= 0.98) & (corpus.y != NULL_INDEX))
        self.lag = torch.zeros(NUM_CLASSES + 1, 3, device=device)
        for slug, row in FOREARM_LAG.items():
            self.lag[index_of(slug)] = torch.tensor(row)

    def tensor(self, values: np.ndarray, kind: torch.dtype | None = None) -> Tensor:
        return torch.from_numpy(values).to(self.device, kind)

    def __call__(self, row: np.ndarray, start: np.ndarray, y: Tensor, lifting: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """What the student sees, what a committee without Phase E's knowledge is shown, planted windows and slow ones."""
        args, config, b, device = self.args, AugmentConfig(), len(row), self.device

        def uniform(low: float, high: float) -> Tensor:
            return torch.rand(b, device=device) * (high - low) + low

        recofit, simulated = self.tensor(self.corpus.source[row] == RECOFIT), self.tensor(np.isin(self.corpus.source[row], SIMULATED))
        still = self.tensor(self.held[row])
        reps = torch.isin(y, torch.tensor(dc.PLANTED, device=device)) & (lifting > 0)
        planted = still | reps
        # A planted wrist hardly turns, so moving the band along the arm says nothing about it.
        x = bridge(self.cutter(start, row), recofit & ~reps, args.bridge)
        x = b1.rescale_rocking(x, reps & ~still, still, shallowest=args.shallowest, widest=7.0)
        slow = uniform(0, 1) < torch.where(lifting > 0, args.slow, 0.6 * args.slow)
        pace = torch.where(uniform(0, 1) < args.quick, uniform(1.15, 1.31), uniform(0.68, 1.28))
        x = warped(x, torch.where(slow, uniform(0.42, 0.75), pace))
        x = b1.blur(x, uniform(0, 1) < 0.15)
        x = b2.move_watch(x, torch.randn(b, device=device).clamp(-2, 2) * 0.02)
        x = b2.misjudge_gravity(x, uniform(-0.25, 0.5) * (uniform(0, 1) < 0.5))

        chance, least, most = self.lag[torch.where(y < 0, NUM_CLASSES, y)].unbind(1)
        lag = (least + (most - least) * uniform(0, 1)) * (recofit & (uniform(0, 1) < chance))
        roll, tilt = self.tensor(self.roll[row], torch.float32), torch.where(recofit, 10.0, 7.0)
        noise = torch.randn(b, 3, device=device) * torch.stack([roll, tilt, tilt], dim=1) * math.pi / 180
        x = rotate_channels(x, rotation_matrices(noise) @ about_the_forearm(lag))
        size = [uniform(*config.amplitude)] * 3 + [uniform(*config.amplitude)] * 3 + [torch.ones(b, device=device)] * 3
        x = x * torch.stack(size, 1)[:, :, None]
        x = b2.hide_time(torch.where(planted[:, None, None], x, b2.mix(x, y, 0.15, 0.15)), 0.15)

        sigma = torch.tensor([config.accel_noise] * 3 + [config.gyro_noise] * 3 + [config.gravity_noise] * 3, device=device)
        grain = torch.randn_like(x) * sigma[None, :, None] * torch.rand(b, 1, 1, device=device)
        grain[:, 3:6] += torch.randn(b, 3, 1, device=device) * config.gyro_bias
        donor = self.rng.choice(self.donors, b)
        donors = self.cutter(self.corpus.start[donor], donor, context=False)
        chosen = uniform(0, 1) < torch.where(simulated, args.loaded, 0.1 * args.loaded)
        return shaken(x, donors, chosen) + grain, x + grain, planted, slow


# MARK: Training


def tidy(device: str) -> None:
    """Gives memory back that the last look at all those windows left behind. Somebody is using this Mac as well."""
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


def lesson(student: torch.nn.Module, teachers: dc.Committee, seen: Tensor, shown: Tensor, batch: dc.Batch, families: Tensor, args: argparse.Namespace) -> dict[str, Tensor]:
    """`distill_champion.lesson`, with a committee that may be shown another version of the window than the student."""
    y, unknown = batch.y, batch.y == UNKNOWN_EXERCISE
    if args.same:
        shown = seen
    mixed, blended, partner = dc.blend_pairs(shown, ~batch.planted & ~unknown, args.match)
    x = torch.where(blended[:, None, None], mixed, seen)
    with torch.no_grad():
        named, believed, cosines = teachers.judge(mixed, batch.real & (~blended | batch.real[partner]))
    logits, embedding, activity = student.logits(x)

    # 1. Names. Windows half in and half out of a set have no clear answer, and unclassed exercise has no name at all.
    clear = (0.25 + 0.75 * ((batch.lifting <= 0.3) | (batch.lifting >= 0.7)).float()) * batch.counts
    trust = torch.where(blended, 1.0, torch.where(unknown | batch.still, 0.0, args.trust))
    truth = F.one_hot(y.clamp_min(0), NUM_CLASSES).float() * (1 - args.smoothing) + args.smoothing / NUM_CLASSES
    told = -(truth * logits.log_softmax(dim=1)).sum(dim=1) * clear * ~unknown * (1 - trust)
    learnt = dc.distill_names(logits, named, args.temperature) * torch.where(blended, 1.0, batch.counts) * trust
    # Unclassed exercise is still not "null". The detector drops any set whose windows are null on average.
    nameless = -torch.log1p(-logits.softmax(dim=1)[:, NULL_INDEX].clamp(max=1 - 1e-4)) * clear * unknown

    # 2. Activity. All exercise is lifting, with a class or without.
    target = torch.lerp(((batch.lifting - 0.3) / 0.4).clamp(0, 1), believed[:, 0], trust)
    miss = (torch.sigmoid(activity[:, 0]) - target).abs().detach()
    found = F.binary_cross_entropy_with_logits(activity[:, 0], target, reduction="none") * (0.5 + miss)
    settled = torch.where(blended | (batch.counts < 0.5), UNKNOWN_EXERCISE, y)
    return {
        "told": told.mean(),
        "learnt": learnt.mean(),
        "nameless": nameless.sum() / unknown.sum().clamp_min(1),
        "active": (found * torch.where(blended, 1.0, batch.counts)).mean(),
        "relational": dc.relational(embedding.float(), cosines),
        "contrastive": b2.contrastive(embedding.float(), settled, families, 0.1),
    }


def told_only(corpus: dc.Corpus, args: argparse.Namespace) -> np.ndarray:
    """`[N]` windows about which the committee is not asked."""
    alone = corpus.shows(*dc.STILL_KINDS, *phased.DRILLS, *phased.STRETCHES, "unracking", "running", "holding-on")
    if not args.same:
        fresh = np.char.startswith(corpus.group.astype(str), "synthetic-loaded")
        alone |= fresh[corpus.recording]
    return alone


def train(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    device = default_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    weigh = {"told": 1.0, "learnt": 1.0, "nameless": args.nameless, "active": args.activity,
             "relational": args.relational, "contrastive": args.contrastive}  # fmt: skip

    with mps_training_lock(f"phasee-{args.out.stem}"):
        examiner = Examiner(quick=True)
        corpus, signal = phasee_corpus.load("train", device)
        cutter, drawer, families = Cutter(corpus, signal, device), b2.Drawer.__new__(b2.Drawer), b2.likeness(device, args.family)
        drawer.bank, drawer.rng = corpus, rng
        drawer.use(drawing_weights(corpus, args))
        if args.student:
            student, arch, kwargs = open_model(args.student)
            if args.grow:
                student, kwargs = grown(student, kwargs)
        else:
            row, start, *_ = drawer(20_000)
            sample = cutter(start, row, context=False)
            arch, kwargs = args.arch, json.loads(args.scratch) | {
                "mean": [round(v, 5) for v in sample.mean(dim=(0, 2)).tolist()], "std": [round(v, 5) for v in sample.std(dim=(0, 2)).tolist()],
            }  # fmt: skip
            student = build_architecture(arch, **kwargs)
        teachers = committee().to(device)
        student = student.to(device).train()
        for block in getattr(student, "blocks", ()):
            block.drop = args.drop
        average, alter = b2.Average(student, args.ema), Alteration(corpus, cutter, rng, args, device)
        real, quiet = ~np.isin(corpus.source, SIMULATED), told_only(corpus, args)
        # A planted hand that hardly tilts is left out, because a hold looks the same. Not so where the body jolts it once
        # a rep, as in quick push-ups, and where a real person really did them.
        plain = real | corpus.shows("hurried")
        # The new inputs of the first layer start at zero and have to catch up.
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
        results = {"start": examiner(average.model, device)} if args.student else {}
        tidy(device)
        mine_at = {max(1, int(f * args.steps)) for f in args.mine}
        every, began, best, best_state, best_step = math.ceil(args.steps / args.evaluations), time.monotonic(), -math.inf, None, 0

        for step in range(1, args.steps + 1):
            if step in mine_at:
                drawer.use(drawing_weights(corpus, args, hardness(average.model, cutter, args.hard)))
                tidy(device)
                print(f"step {step}: looked for hard windows, {time.monotonic() - began:.0f} s", flush=True)
            row, start, y, lifting = drawer(args.batch)
            with torch.no_grad():
                y, lifting, alone = alter.tensor(y), alter.tensor(lifting), alter.tensor(quiet[row])
                seen, shown, planted, slow = alter(row, start, y, lifting)
                # All teachers hold on to a set for a second too long, and would teach it to each other.
                alone = alone | ((lifting > 0.02) & (lifting < 0.98))
                if not args.same:
                    alone = alone | slow
                counts = b1.decidable(y, lifting, b1.tilt_degrees(shown), args.nothing, args.enough)
                counts = torch.where(alter.tensor(plain[row]), 1.0, counts)
                batch = dc.Batch(seen, y, lifting, counts, alter.tensor(real[row]), planted | alone, alone)
            parts = lesson(student, teachers, seen, shown, batch, families, args)
            loss = sum(weigh[k] * v for k, v in parts.items())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()
            schedule.step()
            average.update(student)
            if step in (20, 100, 300) and not math.isfinite(loss.item()):
                raise SystemExit(f"The loss is no longer a number at step {step}")
            if step == 100:
                print(f"{(time.monotonic() - began) * 10:.0f} ms a step", flush=True)
            if step % every == 0 or step == args.steps:
                results[str(step)] = found = examiner(average.model, device)
                tidy(device)
                w = found["watch"]
                print(f"step {step} {time.monotonic() - began:.0f}s overall {overall(found):.4f} watch top1 {w['top1']:.3f} active {w['active']:.3f} "
                      f"pull-up {w['pull-up']:.3f} | " + " ".join(f"{k} {v.item():.4f}" for k, v in parts.items()), flush=True)  # fmt: skip
                if not math.isfinite(loss.item()):
                    raise SystemExit("The loss is no longer a number")
                if overall(found) > best:
                    best, best_step = overall(found), step
                    best_state = {k: v.detach().cpu().clone() for k, v in average.model.state_dict().items()}
        last = average.model.cpu()
        del cutter, signal, alter, teachers, student, optimizer
        tidy(device)
    print("\n" + table(results) + "\n\n" + watch_table({"start": results["start"], "best": results[str(best_step)]} if args.student else {"best": results[str(best_step)]}))
    settings = json.loads(json.dumps({k: v for k, v in vars(args).items() if k != "run"}, default=str))
    teachers = json.loads((phasee_corpus.CACHE / "committee.json").read_text())["members"]
    validation = {"script": "hillclimb/train_phasee.py", "settings": settings, "history": results, "best_step": best_step, "teachers": teachers}
    validation = json.loads(json.dumps(validation))  # nothing of NumPy, which `load_checkpoint` refuses to open
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(args.out.with_stem(args.out.stem + "_last"), last, b2.TRAINED_ON, validation, arch=arch, arch_kwargs=kwargs)
    last.load_state_dict(best_state)
    save_checkpoint(args.out, last, b2.TRAINED_ON, validation, arch=arch, arch_kwargs=kwargs)
    print(f"Saved {args.out}, from step {best_step}")


# MARK: Finishing


def soup(args: argparse.Namespace) -> None:
    """The weighted mean of checkpoints of one lineage. One of an earlier phase counts as its own successor."""
    loaded = [open_model(p) for p in args.checkpoints]
    weights = np.array(args.weights or [1.0] * len(loaded), float)
    weights /= weights.sum()
    model, arch, kwargs = loaded[0]
    if len({json.dumps([a, k], sort_keys=True) for _, a, k in loaded}) > 1:
        raise SystemExit("These are not all the same network")
    states = [m.state_dict() for m, _, _ in loaded]
    model.load_state_dict({
        k: sum(float(w) * s[k] for w, s in zip(weights, states, strict=True)) if v.is_floating_point() else v
        for k, v in states[0].items()
    })  # fmt: skip
    validation = {"average_of": [str(p) for p in args.checkpoints], "weights": weights.tolist()}
    if args.activity_shift or args.class_shift != "{}":
        dc.shift_heads(model, args.activity_shift, json.loads(args.class_shift))
        validation["calibration"] = {"activity_shift": args.activity_shift, "class_shift": args.class_shift}
    save_checkpoint(args.out, model, b2.TRAINED_ON, validation, arch=arch, arch_kwargs=kwargs)
    print(f"Saved {args.out}: {validation}")


def compare(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    device, examiner = default_device(), Examiner(args.quick)
    with mps_training_lock("phasee-compare"):
        rows = {p.stem: examiner(load_checkpoint(p)[0].to(device), device) for p in args.checkpoints}
    print(table(rows))
    if args.watch:
        print("\n" + watch_table(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    r = commands.add_parser("read")
    r.set_defaults(run=read)
    r.add_argument("checkpoints", type=Path, nargs="+")
    r.add_argument("--names", type=float, nargs="*", help="how much each one's name for a lift counts")
    r.add_argument("--anchor", type=Path, help="one more model, which has a say about real people only")
    r.add_argument("--say", type=float, nargs=2, default=[0.15, 0.2], help="how far the anchor moves names and activity")
    t = commands.add_parser("train")
    t.set_defaults(run=train)
    begin = t.add_mutually_exclusive_group(required=True)
    begin.add_argument("--student", type=Path, help="the checkpoint to start from")
    begin.add_argument("--scratch", help="JSON arguments of a new network")
    t.add_argument("--grow", action="store_true", help="add a block to a conformer first")
    t.add_argument("--arch", default="phasee_conformer", help="of the new network")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--same", action="store_true", help="the committee knows Phase E, so it sees what the student sees")
    for name, kind, default, text in (
        ("steps", int, 4000, None), ("batch", int, 512, None), ("lr", float, 6e-4, None), ("decay", float, 0.05, None),
        ("warmup", float, 0.08, None), ("ema", float, 0.999, None), ("evaluations", int, 4, None),
        ("seed", int, 0, "of the draws, never of who is held out"),
        ("match", float, 0.35, "share of windows blended for the committee to judge alone"),
        ("trust", float, 0.5, "weight of the committee against the labels on plain windows"),
        ("temperature", float, 2.0, None), ("smoothing", float, 0.04, None), ("nameless", float, 0.3, None),
        ("activity", float, 1.5, None), ("relational", float, 6.0, None), ("contrastive", float, 0.3, None),
        ("family", float, 2.5, "how much harder look-alikes are pushed apart in the embedding"),
        ("pendulum", float, 2.5, "share of steady swings among the simulator's rest"),
        ("early", float, 2.5, "how much more often the first 12 s of a real set are drawn"),
        ("edge", float, 2.5, "how much more often windows just outside a simulated set are drawn"),
        ("short", float, 1.0, "how much more often the simulated sets of one to six reps are drawn"),
        ("bridge", float, 0.5, "chance of each of the changes that `bridge` makes"),
        ("loaded", float, 0.6, "chance that a simulated window gets a real arm's tremor"),
        ("slow", float, 0.35, "share of sets played at 0.42 to 0.75 of their pace. Rest has 0.6 of it"),
        ("quick", float, 0.12, "share of the others played at 1.15 to 1.31 of their pace"),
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
    c.add_argument("--watch", action="store_true", help="list every exercise of the Apple Watch person")
    c.add_argument("--quick", action="store_true", help="the subset of windows that training looks at")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
