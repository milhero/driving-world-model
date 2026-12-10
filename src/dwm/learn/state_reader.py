"""The state reader, the measuring instrument of the test bench.

    python -m dwm.learn.state_reader train --data <dir> --summary <file> --seed N
        --runs <dir> --records <dir> [--device cpu|cuda] [--until <time with zone>]
        [--steps N] [--batch N] [--width N] [--hidden N]
    python -m dwm.learn.state_reader measure --data <dir> --summary <file>
        --run <dir> --records <dir> [--device cpu|cuda] [--until <time with zone>]

A small convolutional network reads ``STACK`` consecutive frames and returns,
for the last of them, the lateral offset ``d``, the heading error, the speed
and the probability that the vehicle is beside the road. Speed needs more
than one frame, since a single image holds no motion. The reader is trained
on real frames of ``train`` with the values of the simulator; later it reads
dreamed frames, and its own error on real frames is the line every dream is
measured against.

Targets. Each of the three quantities is normed with the mean and spread of
``train``. The norms are buffers of the network, so a checkpoint alone is a
complete instrument. The loss is a Huber loss with its bend at one spread on
each normed quantity, the heading error taken the short way round, plus the
binary cross entropy of "beside the road", all four with the same weight.
Offset and heading count only on valid frames: where ``valid`` is False the
simulator holds them over from the last frame it could place.

Measuring. ``measure`` reads every window of ``val`` that ends at frame
``STACK - 1`` or later and reports, next to the baseline that predicts the
mean of ``train`` for every frame:

- the mean and root mean square error of each quantity, overall and per kind
  of driver, and for "beside the road" the Brier score, the accuracy, the
  share of such frames found and the share of false alarms;
- the position along the track, summed from the read speed with the
  trapezoid rule over 1, 2, 5 and 10 seconds from the starts ``STACK - 1``,
  ``STACK - 1 + START_EVERY`` and so on, only over stretches whose frames are
  all valid. The same sum over the true speed shows the error of summing
  itself, since speed is not the whole progress along the centre line; the
  distance between the two sums is the error of the reader alone; the sum
  over the mean speed of ``train`` is the baseline;
- two probes of whether the speed comes from motion: ``still`` shows the
  last frame ``STACK`` times, ``shuffled`` shows the frames of each window in
  a random order other than the true one. A probe is passed when the speed
  error under it is at least that of the baseline. That rule was set before
  the first run. Since a reading that is merely shifted or scaled also has a
  large error, each probe further reports the information it keeps: the
  reading is mapped onto the true speed by a straight line fitted on half of
  the tracks of ``val`` and scored on the other half, both ways, and
  compared with a constant fitted alike. ``kept`` is the share of the error
  of that constant that the line removes; a probe keeps no information worth
  the name when ``kept`` is at most ``KEPT_LIMIT``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dwm.data.build import file_sha256
from dwm.learn import gpu
from dwm.learn.data import SplitData, load_split
from dwm.learn.loop import CHECKPOINT, LoopConfig, train
from dwm.runs import shown_path, write_run_record
from dwm.sim.config import CameraParams, SimConfig

STACK = 4  # frames the reader sees
QUANTITIES = ("d", "heading_error", "speed")
# Columns of ``states`` that the reader returns: d, heading error, speed, beside the road.
TARGET_COLUMNS = (1, 2, 3, 5)
S_COLUMN = 0  # distance along the track
FRAME_SECONDS = SimConfig().physics_dt * SimConfig().substeps
HORIZONS = tuple(round(seconds / FRAME_SECONDS) for seconds in (1, 2, 5, 10))  # in frames
START_EVERY = 10  # frames between two starts of a stretch along the track
PURPOSE_PROBE = 6  # random stream of the shuffled probe, after those of ``dwm.learn``
PROBE_RULE = "passed if the speed error under the probe is at least that of the baseline"
KEPT_LIMIT = 0.2
INFORMATION_RULE = (
    f"passed if the probe keeps at most {KEPT_LIMIT} of the information on the speed, "
    "by a line fitted on half of the tracks and scored on the other half"
)

# Training recipe of the reader.
STEPS = 20_000
LR = 2e-3
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.05
CHECKPOINT_EVERY = 1_000
LOG_EVERY = 100
EVAL_EVERY = 2_000


@dataclass(frozen=True)
class ReaderConfig:
    width: int = 32  # channels of the first layer; later layers have 1.5, 2, 3 and 4 times as many
    hidden: int = 96
    batch: int = 256


@dataclass(frozen=True)
class TargetStats:
    mean: np.ndarray  # (3,) of d, heading error, speed
    std: np.ndarray  # (3,)
    off_road_share: float


def target_stats(states: np.ndarray, valid: np.ndarray) -> TargetStats:
    """Norms of the targets: offset and heading over valid frames, speed over all."""
    columns = [states[..., 1][valid], states[..., 2][valid], states[..., 3].ravel()]
    mean = np.array([c.mean(dtype=np.float64) for c in columns])
    # A floor keeps the norm finite on data where a quantity does not vary at all.
    std = np.array([max(c.std(dtype=np.float64), 1e-3) for c in columns])
    return TargetStats(mean, std, float(states[..., 5].mean(dtype=np.float64)))


def _wrap(angle):
    """An angle, or a tensor of them, moved into (-pi, pi]."""
    if isinstance(angle, torch.Tensor):
        return torch.atan2(torch.sin(angle), torch.cos(angle))
    return np.arctan2(np.sin(angle), np.cos(angle))


class StateReader(torch.nn.Module):
    """``STACK`` frames of uint8 in, four numbers out: three normed quantities and a logit."""

    def __init__(self, config: ReaderConfig, stats: TargetStats) -> None:
        super().__init__()
        w = config.width
        widths = (w, w * 3 // 2, 2 * w, 3 * w, 4 * w)
        layers: list[torch.nn.Module] = []
        channels = 3 * STACK
        for out, kernel, stride in zip(widths, (5, 3, 3, 3, 3), (2, 2, 1, 2, 2), strict=True):
            layers += [
                torch.nn.Conv2d(channels, out, kernel, stride, padding=kernel // 2),
                torch.nn.GroupNorm(4, out),
                torch.nn.SiLU(),
            ]
            channels = out
        self.features = torch.nn.Sequential(*layers)
        camera = CameraParams()
        cells = (camera.height // 16) * (camera.width // 16)  # four halvings
        self.head = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(channels * cells, config.hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(config.hidden, 4),
        )
        self.register_buffer("target_mean", torch.tensor(stats.mean, dtype=torch.float32))
        self.register_buffer("target_std", torch.tensor(stats.std, dtype=torch.float32))
        self.register_buffer(
            "off_road_share", torch.tensor(float(stats.off_road_share), dtype=torch.float32)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        b, n, h, w, c = images.shape
        x = images.permute(0, 1, 4, 2, 3).reshape(b, n * c, h, w).float() / 127.5 - 1.0
        return self.head(self.features(x))

    def to_values(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """The output in the units of the simulator, and "beside the road" as a probability."""
        z = z.float()
        values = z[..., :3] * self.target_std + self.target_mean
        return {
            "d": values[..., 0],
            "heading_error": _wrap(values[..., 1]),
            "speed": values[..., 2],
            "off_road": torch.sigmoid(z[..., 3]),
        }

    def stats(self) -> TargetStats:
        return TargetStats(
            self.target_mean.cpu().double().numpy(),
            self.target_std.cpu().double().numpy(),
            float(self.off_road_share),
        )


def reader_loss(
    z: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, stats: TargetStats
) -> dict[str, torch.Tensor]:
    """The loss of one batch and its four parts, see the module."""
    z = z.float()
    mean = torch.as_tensor(stats.mean, dtype=torch.float32, device=z.device)
    std = torch.as_tensor(stats.std, dtype=torch.float32, device=z.device)
    diff = z[:, :3] * std + mean - target[:, :3]
    diff = torch.stack([diff[:, 0], _wrap(diff[:, 1]), diff[:, 2]], dim=1) / std
    huber = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none", beta=1.0)
    weight = valid.float()
    count = weight.sum().clamp(min=1.0)
    parts = {
        "d": (huber[:, 0] * weight).sum() / count,
        "heading_error": (huber[:, 1] * weight).sum() / count,
        "speed": huber[:, 2].mean(),
        "off_road": F.binary_cross_entropy_with_logits(z[:, 3], target[:, 3]),
    }
    return {"loss": sum(parts.values()), **parts}


class ReaderTask:
    """The state reader as a task of ``dwm.learn.loop``."""

    kind = "train-state-reader"

    def __init__(self, train_data: SplitData, val: SplitData, config: ReaderConfig) -> None:
        self.train_data, self.val, self.config = train_data, val, config
        self.data_manifest_sha256 = train_data.manifest_sha256
        self.stats = target_stats(train_data.states, train_data.valid)

    def describe(self) -> dict:
        return {
            "reader": asdict(self.config),
            "stack": STACK,
            "val_manifest_sha256": self.val.manifest_sha256,
        }

    def build_model(self) -> StateReader:
        return StateReader(self.config, self.stats)

    def batch(self, rng: np.random.Generator, device: torch.device):
        clip = self.train_data.sample(rng, self.config.batch, STACK)
        last = clip.states[:, -1][:, list(TARGET_COLUMNS)].astype(np.float32)
        return (
            torch.from_numpy(clip.images).to(device),
            torch.from_numpy(last).to(device),
            torch.from_numpy(clip.valid[:, -1]).to(device),
        )

    def loss(self, model, batch, step: int) -> dict[str, torch.Tensor]:
        images, target, valid = batch
        return reader_loss(model(images), target, valid, self.stats)

    def evaluate(self, model, device: torch.device) -> dict:
        z = _read(model, self.val, device)
        truth, valid = window_truth(self.val)
        parts = reader_loss(
            z.reshape(-1, 4),
            torch.from_numpy(truth.reshape(-1, 4)),
            torch.from_numpy(valid.reshape(-1)),
            self.stats,
        )
        found = errors(_values(model, z), truth, valid, self.stats, self.val.driver_kind)
        return {
            "loss": float(parts["loss"]),
            **{f"{name}_mae": found[name]["mae"] for name in QUANTITIES},
            "off_road_brier": found["off_road"]["brier"],
        }


def window_truth(data: SplitData) -> tuple[np.ndarray, np.ndarray]:
    """Targets and validity of the windows of ``data`` that end at frame ``STACK - 1`` or later."""
    truth = data.states[:, STACK - 1 :][..., list(TARGET_COLUMNS)].astype(np.float32)
    return truth, data.valid[:, STACK - 1 :]


@torch.no_grad()
def _read(model, data: SplitData, device, batch: int = 512, transform=None, rng=None):
    """The raw output for every window of ``data``, shape (episodes, windows, 4), on the CPU."""
    per_episode = data.n_frames - STACK + 1
    episodes = np.repeat(np.arange(data.n_episodes), per_episode)
    starts = np.tile(np.arange(per_episode), data.n_episodes)
    rng = rng if rng is not None else np.random.default_rng(0)
    out = []
    for i in range(0, episodes.size, batch):
        images = data.windows(episodes[i : i + batch], starts[i : i + batch], STACK).images
        if transform is not None:
            images = transform(images, rng)
        out.append(model(torch.from_numpy(np.ascontiguousarray(images)).to(device)).float().cpu())
    return torch.cat(out).reshape(data.n_episodes, per_episode, 4)


def _values(model, z: torch.Tensor) -> np.ndarray:
    values = model.to_values(z.to(model.target_mean.device))
    names = (*QUANTITIES, "off_road")
    return torch.stack([values[name] for name in names], dim=-1).cpu().double().numpy()


def predict(
    model, data: SplitData, device, batch: int = 512, transform=None, rng=None
) -> np.ndarray:
    """Readings of every window of ``data`` that ends at frame ``STACK - 1`` or later.

    Shape (episodes, windows, 4): offset, heading error, speed and the
    probability of "beside the road", window ``k`` ending at frame
    ``k + STACK - 1``. ``transform(images, rng)`` changes the frames first.
    """
    return _values(model, _read(model, data, device, batch, transform, rng))


def _line(error: np.ndarray, base: np.ndarray, kinds: np.ndarray, mask: np.ndarray) -> dict:
    error, base, kinds = error[mask], base[mask], kinds[mask]
    if error.size == 0:
        return {"n": 0, "mae": None, "rmse": None, "baseline_mae": None, "baseline_rmse": None,
                "by_kind": {}}
    return {
        "n": int(error.size),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "baseline_mae": float(np.abs(base).mean()),
        "baseline_rmse": float(np.sqrt((base**2).mean())),
        "by_kind": {
            str(kind): float(np.abs(error[kinds == kind]).mean()) for kind in sorted(set(kinds))
        },
    }


def errors(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray, stats: TargetStats,
           kinds) -> dict:
    """Errors of the readings ``pred`` against ``truth``, both (episodes, windows, 4)."""
    kind = np.broadcast_to(np.asarray(kinds, dtype=object)[:, None], valid.shape)
    everywhere = np.ones_like(valid, dtype=bool)
    out = {}
    for i, name in enumerate(QUANTITIES):
        error, base = pred[..., i] - truth[..., i], stats.mean[i] - truth[..., i]
        if name == "heading_error":
            error, base = _wrap(error), _wrap(base)
        out[name] = _line(error, base, kind, valid if name != "speed" else everywhere)
    p, y = pred[..., 3], truth[..., 3] > 0.5
    share = stats.off_road_share
    out["off_road"] = {
        "n": int(y.size),
        "brier": float(((p - y) ** 2).mean()),
        "baseline_brier": float(((share - y) ** 2).mean()),
        "accuracy": float(((p >= 0.5) == y).mean()),
        "baseline_accuracy": float(((share >= 0.5) == y).mean()),
        "detected": float((p[y] >= 0.5).mean()) if y.any() else None,
        "false_alarms": float((p[~y] >= 0.5).mean()) if (~y).any() else None,
    }
    return out


def along_track(reading: np.ndarray, speed: np.ndarray, along: np.ndarray, valid: np.ndarray,
                stats: TargetStats, horizons=HORIZONS, start_every: int = START_EVERY) -> dict:
    """Errors of the position along the track summed from speed, per horizon in frames.

    ``reading`` holds the read speed of the frames ``STACK - 1`` to the last,
    ``speed``, ``along`` and ``valid`` hold the truth of every frame. A
    horizon that no stretch of an episode covers is left out.
    """
    last = speed.shape[1] - 1
    out = {}
    for h in horizons:
        starts = range(STACK - 1, last - h + 1, start_every)
        if not starts:
            continue
        found = {"reader": [], "true_speed": [], "reader_vs_true_speed": [], "baseline": []}
        for e in range(speed.shape[0]):
            for t in starts:
                if not valid[e, t : t + h + 1].all():
                    continue
                truth = along[e, t + h] - along[e, t]
                k = t - (STACK - 1)
                for name, values in (("reader", reading[e, k : k + h + 1]),
                                     ("true_speed", speed[e, t : t + h + 1])):
                    summed = FRAME_SECONDS * (values.sum() - (values[0] + values[-1]) / 2)
                    found[name].append(abs(summed - truth))
                found["baseline"].append(abs(h * FRAME_SECONDS * stats.mean[2] - truth))
                gap = reading[e, k : k + h + 1] - speed[e, t : t + h + 1]
                found["reader_vs_true_speed"].append(
                    FRAME_SECONDS * abs(gap.sum() - (gap[0] + gap[-1]) / 2)
                )
        n = len(found["reader"])
        out[str(h)] = {
            "seconds": h * FRAME_SECONDS,
            "n": n,
            **{f"{name}_mae": float(np.mean(v)) if n else None for name, v in found.items()},
        }
    return out


def static_stack(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The last frame of each window, ``STACK`` times."""
    return np.repeat(images[:, -1:], images.shape[1], axis=1)


_ORDERS = np.array([p for p in itertools.permutations(range(STACK)) if p != tuple(range(STACK))])


def shuffled_stack(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The frames of each window in a random order other than the true one."""
    order = _ORDERS[rng.integers(0, len(_ORDERS), size=images.shape[0])]
    return np.take_along_axis(images, order.reshape(order.shape + (1,) * (images.ndim - 2)), axis=1)


def probe_passed(speed_mae: float, baseline_mae: float) -> bool:
    return speed_mae >= baseline_mae


def information_passed(kept: float) -> bool:
    return kept <= KEPT_LIMIT


def probe_rng(seed: int) -> np.random.Generator:
    """The random stream of the shuffled probe of a run with seed ``seed``."""
    return np.random.default_rng([int(seed), 0, PURPOSE_PROBE])


def kept_information(reading: np.ndarray, truth: np.ndarray, groups: np.ndarray) -> dict:
    """How much a reading still knows about the truth, whatever its offset and scale.

    ``reading`` and ``truth`` are (episodes, windows), ``groups`` names the
    track of each episode. A line ``a + b * reading`` and a constant are fitted
    by least squares on the episodes of one half of the tracks and scored by
    their mean absolute error on the other half, then the other way round.
    ``kept`` is ``1 - error of the line / error of the constant``: 1 for a
    reading that is the truth up to offset and scale, about 0 for one that
    knows nothing.
    """
    tracks = np.unique(groups)
    first = np.isin(groups, tracks[: max(len(tracks) // 2, 1)])
    if first.all():  # one track only: the halves are halves of its episodes
        first = np.arange(len(groups)) < max(len(groups) // 2, 1)
    line, constant = [], []
    for fit, score in ((first, ~first), (~first, first)):
        x, y = reading[fit].ravel(), truth[fit].ravel()
        design = np.stack([np.ones_like(x), x], axis=1)
        (a, b), *_ = np.linalg.lstsq(design, y, rcond=None)
        line.append(np.abs(a + b * reading[score] - truth[score]).ravel())
        constant.append(np.abs(y.mean() - truth[score]).ravel())
    line_mae = float(np.concatenate(line).mean())
    constant_mae = float(np.concatenate(constant).mean())
    return {
        "line_mae": line_mae,
        "constant_mae": constant_mae,
        "kept": 1.0 - line_mae / constant_mae if constant_mae > 0 else 0.0,
    }


def measure(model: StateReader, val: SplitData, device, seed: int) -> dict:
    """Everything the module lists under "Measuring", as plain values."""
    model.eval()
    stats = model.stats()
    truth, valid = window_truth(val)
    pred = predict(model, val, device)
    out = {"n_windows": int(valid.size), **errors(pred, truth, valid, stats, val.driver_kind)}
    out["along_track"] = along_track(
        pred[..., 2], val.states[..., 3], val.states[..., S_COLUMN], val.valid, stats
    )
    baseline = out["speed"]["baseline_mae"]
    normal = kept_information(pred[..., 2], truth[..., 2], val.track_seed)
    out["probes"] = {"rule": PROBE_RULE, "information_rule": INFORMATION_RULE}
    for name, transform in (("still", static_stack), ("shuffled", shuffled_stack)):
        probed = predict(model, val, device, transform=transform, rng=probe_rng(seed))[..., 2]
        mae = float(np.abs(probed - truth[..., 2]).mean())
        kept = kept_information(probed, truth[..., 2], val.track_seed)
        out["probes"][name] = {
            "speed_mae": mae,
            "speed_mean": float(probed.mean()),
            "normal_speed_mae": out["speed"]["mae"],
            "baseline_speed_mae": baseline,
            "passed": probe_passed(mae, baseline),
            "kept_information": kept["kept"],
            "line_mae": kept["line_mae"],
            "constant_mae": kept["constant_mae"],
            "normal_kept_information": normal["kept"],
            "passed_information": information_passed(kept["kept"]),
        }
    return out


def load_reader(run_dir: Path) -> tuple[StateReader, dict]:
    """The reader of the checkpoint in ``run_dir``, with the checkpoint itself."""
    saved = torch.load(Path(run_dir) / CHECKPOINT, map_location="cpu", weights_only=True)
    described = json.loads(saved["task"])
    placeholder = TargetStats(np.zeros(3), np.ones(3), 0.0)  # the checkpoint holds the norms
    model = StateReader(ReaderConfig(**described["reader"]), placeholder)
    model.load_state_dict(saved["model"])
    return model, saved


def _device(args, parser) -> tuple[torch.device, float | None]:
    device = torch.device(args.device)
    if device.type == "cuda" and args.until is None:
        parser.error("a run on the GPU needs --until")
    return device, None if args.until is None else args.until.timestamp()


class _NoClaim:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _claim(device: torch.device, deadline: float | None):
    """Holds the GPU for a run on it; see ``dwm.learn.gpu``."""
    return gpu.claim(deadline) if device.type == "cuda" else _NoClaim()


def _train(args, parser) -> int:
    device, deadline = _device(args, parser)
    config = ReaderConfig(width=args.width, hidden=args.hidden, batch=args.batch)
    loop = LoopConfig(
        steps=args.steps,
        lr=LR,
        warmup_steps=min(WARMUP_STEPS, args.steps // 10),
        weight_decay=WEIGHT_DECAY,
        checkpoint_every=CHECKPOINT_EVERY,
        log_every=LOG_EVERY,
        eval_every=EVAL_EVERY,
        seed=args.seed,
        precision="bf16" if device.type == "cuda" else "fp32",
    )
    started = time.perf_counter()
    task = ReaderTask(
        load_split(args.data, "train", args.summary), load_split(args.data, "val", args.summary),
        config,
    )
    print(f"data loaded in {time.perf_counter() - started:.0f} s")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    run_dir = args.runs / f"state-reader-seed{args.seed}"
    with _claim(device, deadline):
        result = train(task, loop, run_dir, args.records, device=device, deadline=deadline)
    print(f"{result.status} at step {result.step}, record {result.record}")
    return 0 if result.status == "finished" else 1 if result.status == "diverged" else 2


def _measure(args, parser) -> int:
    device, deadline = _device(args, parser)
    started = time.time()
    path = args.run / CHECKPOINT
    model, saved = load_reader(args.run)
    described, loop = json.loads(saved["task"]), json.loads(saved["loop"])
    val = load_split(args.data, "val", args.summary)
    if described["val_manifest_sha256"] != val.manifest_sha256:
        raise ValueError(
            f"the val of {args.data} is not the val the reader in {args.run} was chosen on"
        )
    with _claim(device, deadline):
        metrics = measure(model.to(device), val, device, loop["seed"])
    metrics.update(
        checkpoint=shown_path(path),
        checkpoint_sha256=file_sha256(path),
        checkpoint_step=int(saved["step"]),
        steps=loop["steps"],
    )
    record = write_run_record(
        args.records, "measure-state-reader",
        {"run_dir": shown_path(args.run), "device": str(device), "reader": described["reader"]},
        loop["seed"], metrics, val.manifest_sha256, started,
    )
    probes = metrics["probes"]
    print(
        f"speed MAE {metrics['speed']['mae']:.3f}"
        f" (baseline {metrics['speed']['baseline_mae']:.3f}),"
        f" still probe {'passed' if probes['still']['passed'] else 'FAILED'},"
        f" shuffled probe {'passed' if probes['shuffled']['passed'] else 'FAILED'}; record {record}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and measure the state reader.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "measure"):
        sub = commands.add_parser(name)
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--summary", type=Path, required=True, help="summary of the guard")
        sub.add_argument("--records", type=Path, required=True, help="folder of run records")
        sub.add_argument("--device", default="cpu")
        sub.add_argument("--until", type=gpu.aware_time, help="deadline, ISO time with zone")
    trainer = commands.choices["train"]
    trainer.add_argument("--seed", type=int, required=True)
    trainer.add_argument("--runs", type=Path, required=True, help="folder of the run folders")
    trainer.add_argument("--steps", type=int, default=STEPS)
    trainer.add_argument("--batch", type=int, default=ReaderConfig.batch)
    trainer.add_argument("--width", type=int, default=ReaderConfig.width)
    trainer.add_argument("--hidden", type=int, default=ReaderConfig.hidden)
    commands.choices["measure"].add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    sub = commands.choices[args.command]
    return _train(args, sub) if args.command == "train" else _measure(args, sub)


if __name__ == "__main__":
    sys.exit(main())
