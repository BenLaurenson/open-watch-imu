"""Phase F: the same lessons with the shares put right, strict pull-ups taught and not bent into place, and more room.

    uv run python hillclimb/phasef_corpus.py                                          # the training data, once, no GPU
    uv run python hillclimb/train_phasee.py read A.pt B.pt C.pt --anchor D.pt          # makes these the committee
    uv run python hillclimb/train_phasef.py train --grow champion.pt --out new.pt      # wider, starting from its answers
    uv run python hillclimb/train_phasef.py train --front champion.pt --out new.pt     # attention behind its convolutions
    uv run python hillclimb/train_phasef.py train --student old.pt --same --out new.pt
    uv run python hillclimb/train_phasef.py blend champion.pt new.pt --share 0.5 --out C.pt   # part of the way
    uv run python hillclimb/train_phasef.py compare A.pt B.pt                          # window by window
    uv run python hillclimb/train_phasef.py margin A.pt B.pt                           # strict pull-ups on ten seeds
    uv run python hillclimb/train_phasef.py bias A.pt                                  # is it a lack of knowledge or of balance?

`train_phasee.py` still makes committees and averages. What was wrong with Phase E, all of it found on validation people:

1. **A share that nobody had meant.** Flat bench presses came from RecoFit first, which left the Virtual Gym's with 14% of
   the draws of that class, while inclined ones, which RecoFit does not have, got 58%. In the gym an inclined bench was
   therefore four times as likely as a flat one before anybody looked at the arm, and one flat set in five was called
   inclined. A logit of 1.0 on "flat" puts 97% of both right, so the network knew all along. `WITH_A_TWIN` sees to it.
   Putting *all* of RecoFit's lifts on top of the simulated ones, the first try, is too much: three times as many real
   overhead presses made real pull-ups on the Apple Watch overhead presses again (0.80 to 0.67).
2. **Benches that tip.** Every simulated wrist got 7 degrees of random pitch and yaw on top of the strap that the simulator
   had turned already. A bench is inclined by 20 to 45 degrees and the forearm by a third of that, so under a barbell it
   is `--bench-tilt` 4.5. Everywhere else 7 stays. With 4.5 for all, a real Apple Watch is recognised less often.
3. **No strict pull-ups and no grinding.** See `phasef_curriculum`.

How `candidates/phasef_candidate.pt` came about. The curriculum and the shares changed between the runs, so today's code
trains a close relative and not the same weights.

    --grow champion (5000 steps), then --student (3000)    = res_b     teacher, wide Res2TCN
    --front champion (5000)                                = conf_b    teacher, attention behind the champion's convolutions
    --student phasee/dual_a (3000)                         = dual_b    teacher
    blend champion res_b --share 0.5, then --same (2700)   = res_c     blend champion res_c --share 0.35 = mix_b
    --student mix_b --same (3000), --same again (2200)     = res_d, res_e
    blend champion res_e --share 0.7                       = phasef_candidate.pt

**It is not in the watch app.** On six repeats of the validation workouts it is level with the champion (96.67 against 96.57), on
the one run that counts it is behind (96.63 against 97.03). It finds far more hesitant heavy sets, and it needs no shift of its
activity to pass the gate for strict pull-ups on nine seeds out of ten. On real people it tells lifting from rest no better
(AUROC 0.995 both), though it is 1.7 times as large. Every run lost some of the real Apple Watch the longer it learned from
simulators, which is why averages with the champion did best. The next gain needs more real people, not more weights.

The conformer finds slow cable rows now (37% to 82% of windows) and passes the gate on every seed after a round with `--same`, but
raises more false alarms and takes 0.47 ms.

MM-Fit and the test streams are never opened. RecoFit is divided with seed 0. Everything is chosen on validation people.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import distill_champion as dc
import numpy as np
import phased_curriculum as phased
import phasee_corpus
import phasef_corpus
import torch
import train_b1_res2tcn as b1
import train_b2_conformer as b2
import train_phasee as phasee
from corpus import RATE
from gpu_lock import mps_training_lock
from sklearn.metrics import roc_auc_score
from torch import Tensor

from kinetix_ml import benchmark
from kinetix_ml.architectures import build_architecture
from kinetix_ml.architectures.phasef import fronted, grown
from kinetix_ml.datasets import RECOFIT_ROLL_DEG, AugmentConfig, rotate_channels, rotation_matrices
from kinetix_ml.labels import NULL_INDEX, NUM_CLASSES, UNKNOWN_EXERCISE, index_of
from kinetix_ml.model import parameter_count
from kinetix_ml.train import default_device, load_checkpoint, save_checkpoint

PULL_UP = index_of("pull-up")

# MARK: Validation windows

LOOKALIKES = (
    ("barbell-bench-press", "barbell-incline-bench-press"), ("dumbbell-bicep-curl", "barbell-bicep-curl"),
    ("dumbbell-lateral-raise", "dumbbell-rear-delt-fly"),
)  # fmt: skip


def set_names(look: dc.Look, probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The class of every set and what the mean of its windows calls it, as the detector does it."""
    rows = look.clear & (look.y > NULL_INDEX)
    sets, member = np.unique(look.set_id[rows], return_inverse=True)
    total, truth = np.zeros((len(sets), NUM_CLASSES)), np.zeros(len(sets), int)
    np.add.at(total, member, dc._named(probability[rows]))
    truth[member] = look.y[rows]
    return truth, total.argmax(axis=1)


class Examiner(phasee.Examiner):
    """Phase E's gauges, and strict pull-ups against sways, heavy sets, and the names of whole sets."""

    def __init__(self, quick: bool = False) -> None:
        super().__init__(quick)
        self.fresh = {name: self.look_at_piece(name) for name in ("strict", "hangs", "heavy", "setups")}
        self.strict_tilt = tilts(self.fresh["strict"])

    def __call__(self, model: torch.nn.Module, device: str) -> dict[str, dict]:
        results, was_training = super().__call__(model, device), model.training
        model.eval()
        judge, active, named = dc.judge_of(model), {}, {}
        for name, look in self.fresh.items():
            named[name], active[name], _ = dc.run_on(look, judge, device)
        strict, heavy = self.fresh["strict"], self.fresh["heavy"]
        inside, small = strict.clear & (strict.y > 0), (self.strict_tilt >= 5) & (self.strict_tilt < 9)
        lifting = heavy.clear & (heavy.y > 0)
        firm = (active["heavy"] >= 0.88) & (named["heavy"][:, NULL_INDEX] < 0.05)
        results["phasef"] = {
            "strict": float(active["strict"][inside & small].mean()), "strict all": float(active["strict"][inside].mean()),
            "sway": float((active["hangs"] >= 0.5).mean()), "sway>.18": float((active["hangs"] >= 0.18).mean()),
            "strict auroc": float(roc_auc_score(np.r_[np.ones((inside & small).sum()), np.zeros(len(active["hangs"]))], np.r_[active["strict"][inside & small], active["hangs"]])),
            "heavy firm": float(firm[lifting].mean()), "setups": float((active["setups"] >= 0.5).mean()),
        }  # fmt: skip
        for name in ("vgym_val", "recofit_val"):
            truth, guess = set_names(self.looks[name], dc.run_on(self.looks[name], judge, device)[0])
            results["phasef"][f"{name.split('_')[0]} sets"] = float(np.mean([(guess[truth == c] == c).mean() for c in np.unique(truth)]))
            if name == "vgym_val":
                twins = [index_of(s) for pair in LOOKALIKES for s in pair]
                results["phasef"]["twins"] = float(np.mean([(guess[truth == c] == c).mean() for c in twins if (truth == c).any()]))
        model.train(was_training)
        return results


def tilts(look: dc.Look) -> np.ndarray:
    signal, reach = torch.from_numpy(look.signal), torch.arange(128)
    return torch.cat([b1.tilt_degrees(signal[torch.from_numpy(s)[:, None] + reach].transpose(1, 2)) for s in np.array_split(look.start, max(1, len(look.start) // 4096))]).numpy()


def overall(results: dict[str, dict]) -> float:
    f = results["phasef"]
    return phasee.overall(results) + 0.15 * f["strict auroc"] + 0.1 * f["strict"] - 0.1 * f["sway"] + 0.1 * f["heavy firm"] - 0.05 * f["setups"] + 0.2 * f["vgym sets"] + 0.1 * f["recofit sets"]


COLUMNS = ("strict", "strict all", "strict auroc", "sway", "sway>.18", "heavy firm", "setups", "vgym sets", "twins", "recofit sets")


def table(rows: dict[str, dict[str, dict]]) -> str:
    lines = phasee.table(rows).splitlines()[:-1]
    lines += ["| " + " | ".join([f"F {k}", *(f"{r['phasef'][k]:.4f}" for r in rows.values())]) + " |" for k in COLUMNS]
    return "\n".join([*lines, "| " + " | ".join(["overall F", *(f"{overall(r):.4f}" for r in rows.values())]) + " |"])


GATE = ("pull-up / strict, small tilt", "null / dead hang, swaying", "null / dead hang")


@torch.no_grad()
def strict_margin(model: torch.nn.Module, seeds: range = range(1, 11), sets: int = 12) -> dict[str, np.ndarray]:
    """Mean activity for each seed of the gate in `test_pipeline.py`, which only ever draws seed 7."""
    model.eval()
    device = next(model.parameters()).device
    return {
        name: np.array([model(torch.from_numpy(benchmark.case_windows(name, sets, seed).model_input).to(device)).active_prob.mean().item() for seed in seeds])
        for name in GATE
    }


# MARK: Drawing

SIMULATED_SHARES = {"synthetic": 1.3, "vgym": 1.8}
# How a class that RecoFit has as well is divided: the part from simulators and the part from real people.
SIMULATED_PART, REAL_PART = 0.54, 0.46
# These two have a twin that RecoFit does not have. Among simulated lifts neither twin may come more often.
WITH_A_TWIN = {index_of("barbell-bench-press"): (1.0, 0.8), index_of("dumbbell-bicep-curl"): (1.0, 0.75)}
# RecoFit's forearms lean back in an overhead press and stay upright on the bench. The gym's lean the other way. (B3)
REAL_FIRST = {index_of("barbell-overhead-press"): (0.36, 0.64)}
# A pull-up that somebody really did looks most like RecoFit's overhead presses, the only real arms above a head. There
# are no real pull-ups to set against them, so the simulated ones have to outnumber them.
CLASS_SHARE = phasee.CLASS_SHARE | {PULL_UP: 3.4, index_of("dumbbell-bicep-curl"): 1.0}
NULL_SHARE, UNKNOWN_SHARE = 0.31, 0.14
NULL_SOURCES = {"synthetic": 0.20, "vgym": 0.17, "recofit": 0.33, "wisdm": 0.21, "realdisp": 0.09}
UNKNOWN_SOURCES = {"recofit": 0.62, "realdisp": 0.12, "synthetic": 0.26}
# A body that sways on the bar by 5 degrees and a strict pull-up of 5 degrees are the same to a window of 2.6 s, so how sure a
# model is of either is a matter of how often it has seen them. The detector sees the whole set and can tell, if the model lets
# it look. Phase E drew the sways twice as often and then had to add 0.3 to the activity of everything.
NULL_KIND = phasee.NULL_KIND | {
    "swaying-hang": 1.5, "swaying-dead-hang": 2.0, "unsettled-pull-up-hold": 2.0, "heavy-setup": 0.5, "getting-ready": 9.0,
}  # fmt: skip


def made_by(corpus: dc.Corpus, *prefixes: str) -> np.ndarray:
    """`[N]` windows of the simulated pieces whose people are called that."""
    group = corpus.group.astype(str)
    return np.any([np.char.startswith(group, p) for p in prefixes], axis=0)[corpus.recording]


def shares_of(present: dict[int, set[str]]) -> dict[tuple[int, str], float]:
    """How often each class is drawn from each source.

    Args:
        present: The sources that have each class.
    """
    shares = {}
    for label, sources in present.items():
        simulated = {s: w for s, w in SIMULATED_SHARES.items() if s in sources}
        made, real = WITH_A_TWIN.get(label) or REAL_FIRST.get(label, (SIMULATED_PART, REAL_PART)) if "recofit" in sources else (1.0, 0.0)
        total = CLASS_SHARE.get(label, 1.0)
        shares |= {(label, s): total * made * w / sum(simulated.values()) for s, w in simulated.items()}
        if real:
            shares[label, "recofit"] = total * real
    total = sum(shares.values())
    return {k: v / total for k, v in shares.items()}


def drawing_weights(corpus: dc.Corpus, args: argparse.Namespace, emphasis: np.ndarray | None = None) -> np.ndarray:
    """The chance of each window: first what it shows and who made it, then how hard it is within such a share."""
    names, kind = np.unique(corpus.kind, return_inverse=True)
    y, kind, weights = corpus.y, kind.astype(np.int16)[corpus.recording], np.zeros(len(corpus))
    emphasis = np.ones(len(corpus)) if emphasis is None else emphasis.copy()
    first = np.flatnonzero(np.r_[True, corpus.recording[1:] != corpus.recording[:-1]])
    began = corpus.start - corpus.start[first][corpus.recording]
    emphasis[(corpus.source == phasee.RECOFIT) & (y != NULL_INDEX) & (began < 12 * RATE)] *= args.early
    for prefix, factor in (("synthetic-short", args.short), ("synthetic-strict", args.strict), ("synthetic-heavy", args.heavy)):
        emphasis[made_by(corpus, prefix) & (y != NULL_INDEX)] *= factor
    # Most people's pull-ups tip the forearm by 20 to 45 degrees. The strict ones must not crowd those out.
    emphasis[made_by(corpus, "synthetic-loaded") & (y == PULL_UP)] *= args.pulls
    emphasis[np.isin(corpus.source, phasee.SIMULATED) & (corpus.lifting > 0.05) & (y == NULL_INDEX)] *= args.edge
    kinds = NULL_KIND | {"pendulum-hang": args.pendulum}
    sources = {s: corpus.source == b2.SOURCES.index(s) for s in b2.SOURCES}

    def fill(rows: np.ndarray, share: float) -> None:
        weights[rows] = share * emphasis[rows] / emphasis[rows].sum()

    def split(label: int, share: float, by_source: dict[str, float]) -> None:
        rows = {s: (y == label) & corpus.trusted & sources[s] for s in by_source}
        rows = {s: r for s, r in rows.items() if r.any()}
        total = sum(by_source[s] for s in rows)
        for source, mine in rows.items():
            part = share * by_source[source] / total
            if label != NULL_INDEX or source not in ("synthetic", "vgym", "recofit"):
                fill(mine, part)
                continue
            present, counts = np.unique(kind[mine], return_counts=True)
            if source == "recofit":
                say = [phasee.REAL_REST.get(names[k], 1.0 if names[k] in phased.CARDIO else 0.6) * math.sqrt(c) for k, c in zip(present, counts, strict=True)]
            else:
                say = [kinds.get(names[k], 1.0) for k in present]
            for k, s in zip(present, say, strict=True):
                fill(mine & (kind == k), part * s / sum(say))

    split(NULL_INDEX, args.rest, NULL_SOURCES)
    split(UNKNOWN_EXERCISE, args.unnamed, UNKNOWN_SOURCES)
    present = {c: {s for s in (*SIMULATED_SHARES, "recofit") if ((y == c) & corpus.trusted & sources[s]).any()} for c in range(1, NUM_CLASSES)}
    for (label, source), share in shares_of({c: s for c, s in present.items() if s}).items():
        fill((y == label) & corpus.trusted & sources[source], (1 - args.rest - args.unnamed) * share)
    return weights / weights.sum()


def hardness(model: torch.nn.Module, cutter: phasee.Cutter, args: argparse.Namespace) -> np.ndarray:
    """Phase E's. Without `--edge`, the borders of a simulated set are as unclear as those of a real one.

    A model that is drilled on them lets go of a set in time, and of the last rep with it.
    """
    level, corpus = phasee.hardness(model, cutter, args.hard), cutter.bank
    if args.edge <= 1:
        lifting = corpus.lifting
        border = np.isin(corpus.source, phasee.SIMULATED) & (lifting > 0.05) & (lifting < 0.95)
        level[border] = np.minimum(level[border], 1 + 0.3 * args.hard)
    return level


# MARK: From a recording to somebody's watch


BENCHES = tuple(index_of(s) for s in ("barbell-bench-press", "barbell-incline-bench-press"))


class Alteration(phasee.Alteration):
    """Phase E's, with strict pull-ups left as they are and benches that keep their inclination."""

    def __init__(self, corpus: dc.Corpus, cutter: phasee.Cutter, rng: np.random.Generator, args: argparse.Namespace, device: str) -> None:
        super().__init__(corpus, cutter, rng, args, device)
        self.roll = np.where(corpus.source == phasee.RECOFIT, RECOFIT_ROLL_DEG, AugmentConfig().roll_deg)
        self.held |= corpus.shows("swaying-hang")
        # These are as small and as large as they should be. Scaled up or down they would be somebody else's lesson.
        self.exact = made_by(corpus, "synthetic-strict", "synthetic-hangs")

    def __call__(self, row: np.ndarray, start: np.ndarray, y: Tensor, lifting: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """What the student sees, what a committee without this phase's knowledge is shown, planted windows and slow ones."""
        args, config, b, device = self.args, AugmentConfig(), len(row), self.device

        def uniform(low: float, high: float) -> Tensor:
            return torch.rand(b, device=device) * (high - low) + low

        recofit = self.tensor(self.corpus.source[row] == phasee.RECOFIT)
        simulated, exact = self.tensor(np.isin(self.corpus.source[row], phasee.SIMULATED)), self.tensor(self.exact[row])
        still = self.tensor(self.held[row])
        reps = torch.isin(y, torch.tensor(dc.PLANTED, device=device)) & (lifting > 0)
        planted = still | reps
        x = phasee.bridge(self.cutter(start, row), recofit & ~reps, args.bridge)
        x = b1.rescale_rocking(x, reps & ~still & ~exact, still & ~exact, shallowest=args.shallowest, widest=7.0)
        slow = (uniform(0, 1) < torch.where(lifting > 0, args.slow, 0.6 * args.slow)) & ~exact
        pace = torch.where(uniform(0, 1) < args.quick, uniform(1.15, 1.31), uniform(0.68, 1.28))
        x = phasee.warped(x, torch.where(slow, uniform(0.42, 0.75), torch.where(exact, uniform(0.85, 1.25), pace)))
        x = b1.blur(x, uniform(0, 1) < 0.15)
        x = b2.move_watch(x, torch.randn(b, device=device).clamp(-2, 2) * 0.02)
        x = b2.misjudge_gravity(x, uniform(-0.25, 0.5) * (uniform(0, 1) < 0.5))

        chance, least, most = self.lag[torch.where(y < 0, NUM_CLASSES, y)].unbind(1)
        lag = (least + (most - least) * uniform(0, 1)) * (recofit & (uniform(0, 1) < chance))
        lying = torch.isin(y, torch.tensor(BENCHES, device=device))
        roll, tilt = self.tensor(self.roll[row], torch.float32), torch.where(recofit, 10.0, torch.where(lying, args.bench_tilt, 7.0))
        noise = torch.randn(b, 3, device=device) * torch.stack([roll, tilt, tilt], dim=1) * math.pi / 180
        x = rotate_channels(x, rotation_matrices(noise) @ phasee.about_the_forearm(lag))
        size = [uniform(*config.amplitude)] * 3 + [uniform(*config.amplitude)] * 3 + [torch.ones(b, device=device)] * 3
        x = x * torch.stack(size, 1)[:, :, None]
        x = b2.hide_time(torch.where(planted[:, None, None], x, b2.mix(x, y, 0.15, 0.15)), 0.15)

        sigma = torch.tensor([config.accel_noise] * 3 + [config.gyro_noise] * 3 + [config.gravity_noise] * 3, device=device)
        grain = torch.randn_like(x) * sigma[None, :, None] * torch.rand(b, 1, 1, device=device)
        grain[:, 3:6] += torch.randn(b, 3, 1, device=device) * config.gyro_bias
        donor = self.rng.choice(self.donors, b)
        donors = self.cutter(self.corpus.start[donor], donor, context=False)
        chosen = uniform(0, 1) < torch.where(simulated, args.loaded, 0.1 * args.loaded)
        return phasee.shaken(x, donors, chosen) + grain, x + grain, planted, slow


# MARK: Training


def told_only(corpus: dc.Corpus, args: argparse.Namespace) -> np.ndarray:
    """`[N]` windows about which the committee is not asked. It never is about strict pull-ups, which it half believes in.
    Without `--same` it has not seen the heavy sets either."""
    alone = phasee.told_only(corpus, args) | corpus.shows("swaying-hang", "heavy-setup") | made_by(corpus, "synthetic-strict")
    return alone if args.same else alone | made_by(corpus, "synthetic-heavy")


def beginning(args: argparse.Namespace) -> tuple[torch.nn.Module, str, dict]:
    """The network to train, filled with what an earlier one knew."""
    if args.student:
        return phasee.open_model(args.student)
    source = args.grow or args.front
    old, checkpoint = load_checkpoint(source)
    if checkpoint["arch"] != "phasee_res2tcn":
        raise SystemExit(f"{source} is a {checkpoint['arch']}, and only a phasee_res2tcn can grow")
    kwargs = {k: v for k, v in checkpoint["arch_kwargs"].items() if k in ("mean", "std")} | json.loads(args.shape)
    arch, fill = ("phasef_res2tcn", grown) if args.grow else ("phasef_conformer", fronted)
    return fill(build_architecture(arch, **kwargs), old.state_dict()), arch, kwargs


def groups_of(student: torch.nn.Module, args: argparse.Namespace) -> list[dict]:
    """Weights of the convolutions that came from the champion learn at `--front-rate` of the speed of those behind them."""
    known = ("physics.", "stem.", "early.", "late.") if args.front else ()
    found: dict[tuple[float, float], list] = {}
    for name, p in student.named_parameters():
        key = (args.lr * (args.front_rate if name.startswith(known) and known else 1.0), args.decay if p.ndim >= 2 and name != "place" else 0.0)
        found.setdefault(key, []).append(p)
    return [{"params": p, "lr": lr, "weight_decay": decay} for (lr, decay), p in found.items()]


def train(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    device = default_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    weigh = {"told": 1.0, "learnt": 1.0, "nameless": args.nameless, "active": args.activity,
             "relational": args.relational, "contrastive": args.contrastive}  # fmt: skip

    with mps_training_lock(f"phasef-{args.out.stem}"):
        examiner = Examiner(quick=True)
        corpus, signal = phasef_corpus.load("train", device)
        cutter, drawer, families = phasee.Cutter(corpus, signal, device), b2.Drawer.__new__(b2.Drawer), b2.likeness(device, args.family)
        drawer.bank, drawer.rng = corpus, rng
        drawer.use(drawing_weights(corpus, args))
        student, arch, kwargs = beginning(args)
        teachers = phasee.committee().to(device)
        student = student.to(device).train()
        for block in getattr(student, "blocks", ()):
            block.drop = args.drop
        average, alter = b2.Average(student, args.ema), Alteration(corpus, cutter, rng, args, device)
        real, quiet = ~np.isin(corpus.source, phasee.SIMULATED), told_only(corpus, args)
        # Tilts of less than `--nothing` say nothing, except where a real person or a hurried one made them. A slow and
        # strict pull-up is told from a sway by its shape, so there half as much will do.
        plain, slight = real | corpus.shows("hurried"), alter.exact
        optimizer = torch.optim.AdamW(groups_of(student, args), lr=args.lr, betas=(0.9, 0.98), fused=True)
        warmup = max(1, int(args.warmup * args.steps))

        def rate(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(args.steps - warmup, 1)))

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
        print(f"{arch}: {parameter_count(student):,} parameters on {device}, {len(corpus):,} windows", flush=True)
        results = {"start": examiner(average.model, device)}
        phasee.tidy(device)
        mine_at = {max(1, int(f * args.steps)) for f in args.mine}
        every, began, best, best_state, best_step = math.ceil(args.steps / args.evaluations), time.monotonic(), -math.inf, None, 0

        for step in range(1, args.steps + 1):
            if step in mine_at:
                drawer.use(drawing_weights(corpus, args, hardness(average.model, cutter, args)))
                phasee.tidy(device)
                print(f"step {step}: looked for hard windows, {time.monotonic() - began:.0f} s", flush=True)
            row, start, y, lifting = drawer(args.batch)
            with torch.no_grad():
                y, lifting, alone = alter.tensor(y), alter.tensor(lifting), alter.tensor(quiet[row])
                seen, shown, planted, slow = alter(row, start, y, lifting)
                alone = alone | ((lifting > 0.02) & (lifting < 0.98))
                if not args.same:
                    alone = alone | slow
                tilt = b1.tilt_degrees(shown)
                counts = b1.decidable(y, lifting, tilt, args.nothing, args.enough)
                counts = torch.where(alter.tensor(slight[row]), b1.decidable(y, lifting, tilt, args.strict_nothing, args.strict_enough), counts)
                counts = torch.where(alter.tensor(plain[row]), 1.0, counts)
                # The detector needs to hear of the last rep. A window that holds less than half of it still counts for something.
                lifting = torch.where((lifting > 0.05) & (lifting < 0.95), (lifting + args.border).clamp(max=1.0), lifting)
                batch = dc.Batch(seen, y, lifting, counts, alter.tensor(real[row]), planted | alone, alone)
            parts = phasee.lesson(student, teachers, seen, shown, batch, families, args)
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
                phasee.tidy(device)
                w, f = found["watch"], found["phasef"]
                print(f"step {step} {time.monotonic() - began:.0f}s overall {overall(found):.4f} watch {w['top1']:.3f} {w['active']:.3f} "
                      f"strict {f['strict']:.3f} sway {f['sway']:.3f} heavy {f['heavy firm']:.3f} sets {f['vgym sets']:.3f} twins {f['twins']:.3f} | "
                      + " ".join(f"{k} {v.item():.4f}" for k, v in parts.items()), flush=True)  # fmt: skip
                if not math.isfinite(loss.item()):
                    raise SystemExit("The loss is no longer a number")
                if overall(found) > best:
                    best, best_step = overall(found), step
                    best_state = {k: v.detach().cpu().clone() for k, v in average.model.state_dict().items()}
        last = average.model.cpu()
        del cutter, signal, alter, teachers, student, optimizer
        phasee.tidy(device)
    print("\n" + table(results) + "\n\n" + phasee.watch_table({"start": results["start"], "best": results[str(best_step)]}))
    settings = json.loads(json.dumps({k: v for k, v in vars(args).items() if k != "run"}, default=str))
    teachers = json.loads((phasee_corpus.CACHE / "committee.json").read_text())["members"]
    validation = {"script": "hillclimb/train_phasef.py", "settings": settings, "history": results, "best_step": best_step, "teachers": teachers}
    validation = json.loads(json.dumps(validation))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(args.out.with_stem(args.out.stem + "_last"), last, b2.TRAINED_ON, validation, arch=arch, arch_kwargs=kwargs)
    last.load_state_dict(best_state)
    save_checkpoint(args.out, last, b2.TRAINED_ON, validation, arch=arch, arch_kwargs=kwargs)
    print(f"Saved {args.out}, from step {best_step}")


# MARK: Finishing


def blended(champion: Path, wider: Path, share: float) -> tuple[torch.nn.Module, str, dict]:
    """`share` of the way from a champion to the wider network that grew out of it.

    The champion's weights are put into the wider network first, where its new channels already are. They listen as they
    have learned to and nobody listens to them, so at a share of 0 this answers as the champion does, and every step
    on the way there is a network that works.
    """
    model, checkpoint = load_checkpoint(wider)
    theirs = {k: v.clone() for k, v in model.state_dict().items()}
    mine = grown(model, load_checkpoint(champion)[0].state_dict()).state_dict()
    model.load_state_dict({k: torch.lerp(v, theirs[k], share) if v.is_floating_point() else v for k, v in mine.items()})
    return model.eval(), checkpoint["arch"], checkpoint["arch_kwargs"]


def blend(args: argparse.Namespace) -> None:
    for share in args.share:
        model, arch, kwargs = blended(args.champion, args.wider, share)
        dc.shift_heads(model, args.activity_shift, json.loads(args.class_shift))
        validation = {"from": str(args.champion), "to": str(args.wider), "share": share, "activity_shift": args.activity_shift, "class_shift": args.class_shift}
        out = args.out if len(args.share) == 1 else args.out.with_stem(f"{args.out.stem}_{round(100 * share)}")
        save_checkpoint(out, model, b2.TRAINED_ON, validation, arch=arch, arch_kwargs=kwargs)
        print(f"Saved {out}: {validation}")


# MARK: Looking


def compare(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    device, examiner = default_device(), Examiner(args.quick)
    with mps_training_lock("phasef-compare"):
        rows = {p.stem: examiner(load_checkpoint(p)[0].to(device), device) for p in args.checkpoints}
    print(table(rows))
    if args.watch:
        print("\n" + phasee.watch_table(rows))


def margin(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    print("| model | " + " | ".join(f"{name}: least, mean, most" for name in GATE) + " |\n|---|---|---|---|")
    for path in args.checkpoints:
        found = strict_margin(load_checkpoint(path)[0].to(default_device()))  # a CPU takes minutes for each
        print(f"| {path.stem} | " + " | ".join(f"{v.min():.3f}, {v.mean():.3f}, {v.max():.3f}" for v in found.values()) + " |")


def bias(args: argparse.Namespace) -> None:
    """Sets of validation people named right for each pair of look-alikes when one logit is moved.

    Where a shift helps one side and costs the other nothing, the network knows the difference and only the shares it was
    trained with are off. Where nothing helps, it does not know.
    """
    torch.set_num_threads(4)
    device = default_device()
    looks = {"vgym": dc.look_at(b2.VIRTUAL_GYM / "episodes_val"), "recofit": dc.look_at(dc.HERE / "streams/recofit_val")}
    with mps_training_lock("phasef-bias"):
        for path in args.checkpoints:
            model = load_checkpoint(path)[0].to(device).eval()
            for name, look in looks.items():
                probability = dc.run_on(look, dc.judge_of(model), device)[0]
                for a, b in (*LOOKALIKES, ("barbell-bench-press", "barbell-overhead-press")):
                    cells = []
                    for shift in (-1.0, 0.0, 0.5, 1.0, 1.5):
                        moved = probability.copy()
                        moved[:, index_of(a)] *= math.exp(shift)
                        truth, guess = set_names(look, moved)
                        right = ["-" if not (truth == index_of(s)).any() else f"{(guess[truth == index_of(s)] == index_of(s)).mean():.2f}" for s in (a, b)]
                        cells.append(f"{shift:+.1f}: {'/'.join(right)}")
                    print(f"{path.stem} {name} {a} against {b}  " + "  ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    t = commands.add_parser("train")
    t.set_defaults(run=train)
    begin = t.add_mutually_exclusive_group(required=True)
    begin.add_argument("--student", type=Path, help="the checkpoint to go on from, as it is")
    begin.add_argument("--grow", type=Path, help="a phasee_res2tcn that gets wider layers first")
    begin.add_argument("--front", type=Path, help="a phasee_res2tcn whose convolutions go in front of new attention blocks")
    t.add_argument("--shape", default="{}", help="JSON arguments of the network that --grow or --front build")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--same", action="store_true", help="the committee knows Phase F, so it sees what the student sees")
    for name, kind, default, text in (
        ("steps", int, 5000, None), ("batch", int, 512, None), ("lr", float, 6e-4, None), ("decay", float, 0.05, None),
        ("front-rate", float, 0.3, "with --front, how fast the known convolutions learn"),
        ("warmup", float, 0.08, None), ("ema", float, 0.999, None), ("evaluations", int, 4, None),
        ("seed", int, 0, "of the draws, never of who is held out"),
        ("match", float, 0.35, "share of windows blended for the committee to judge alone"),
        ("trust", float, 0.5, "weight of the committee against the labels on plain windows"),
        ("temperature", float, 2.0, None), ("smoothing", float, 0.04, None), ("rest", float, NULL_SHARE, "share of the draws that show no lifting"),
        ("unnamed", float, UNKNOWN_SHARE, "share of the draws that show exercise without a class"), ("nameless", float, 0.3, None),
        ("activity", float, 1.5, None), ("relational", float, 6.0, None), ("contrastive", float, 0.3, None),
        ("family", float, 2.5, "how much harder look-alikes are pushed apart in the embedding"),
        ("border", float, 0.1, "how much more of a window at either end of a set counts as lifting"),
        ("pendulum", float, 0.8, "share of steady swings among the simulator's rest. In 2.6 s one is the same as a strict pull-up, and the detector tells them apart"),
        ("early", float, 2.5, "how much more often the first 12 s of a real set are drawn"),
        ("edge", float, 1.0, "how much more often windows just outside a simulated set are drawn. 2.5 cost the last reps of real sets"),
        ("short", float, 2.0, "how much more often the simulated sets of one to six reps are drawn"),
        ("strict", float, 0.5, "the same for strict pull-ups"), ("heavy", float, 1.0, "and for heavy barbells"),
        ("pulls", float, 2.0, "and for pull-ups of the usual size at the pace of a gym"),
        ("bridge", float, 0.5, "chance of each of the changes that `bridge` makes"),
        ("loaded", float, 0.6, "chance that a simulated window gets a real arm's tremor"),
        ("slow", float, 0.35, "share of sets played at 0.42 to 0.75 of their pace. Rest has 0.6 of it"),
        ("quick", float, 0.12, "share of the others played at 1.15 to 1.31 of their pace"),
        ("bench-tilt", float, 4.5, "degrees by which a simulated watch tips on the arm under a barbell on a bench. Elsewhere 7"),
        ("shallowest", float, 6.5, "degrees of tilt that a rep keeps when it is scaled down"),
        ("nothing", float, 4.5, "degrees of tilt under which a planted window is left out"),
        ("enough", float, 6.0, "degrees of tilt from which it counts in full"),
        ("strict-nothing", float, 2.0, "the same for the strict pull-ups"), ("strict-enough", float, 5.0, None),
        ("drop", float, 0.1, None), ("hard", float, 3.0, None),
    ):  # fmt: skip
        t.add_argument(f"--{name}", type=kind, default=default, help=text)
    t.add_argument("--mine", type=float, nargs="*", default=[0.0, 0.35, 0.7], help="when to look for hard windows")
    m = commands.add_parser("blend")
    m.set_defaults(run=blend)
    m.add_argument("champion", type=Path, help="the phasee_res2tcn that it grew from")
    m.add_argument("wider", type=Path)
    m.add_argument("--share", type=float, nargs="+", default=[0.5], help="how far to go from the first to the second")
    m.add_argument("--activity-shift", type=float, default=0.0)
    m.add_argument("--class-shift", default="{}")
    m.add_argument("--out", type=Path, required=True)
    for name, run in (("compare", compare), ("margin", margin), ("bias", bias)):
        c = commands.add_parser(name)
        c.set_defaults(run=run)
        c.add_argument("checkpoints", type=Path, nargs="+")
        if name == "compare":
            c.add_argument("--watch", action="store_true", help="list every exercise of the Apple Watch person")
            c.add_argument("--quick", action="store_true", help="the subset of windows that training looks at")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
