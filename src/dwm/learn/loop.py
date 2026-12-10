"""The training loop that every network of this project is trained with.

    result = train(task, LoopConfig(steps=20_000, lr=1e-3, ...), run_dir, record_dir,
                   device="cuda", deadline=deadline)

A task (see ``Task``) brings the network, the batches and the loss. The loop
brings everything else: AdamW without weight decay on biases and norms,
warmup followed by a cosine or a warmup-stable-decay schedule, optional
bfloat16 autocast, clipping of the gradient norm, a checkpoint every
``checkpoint_every`` steps, and a run record when the session ends, for
whatever reason it ends.

Continuing. A run lives in ``run_dir``. If a checkpoint is there, the run
continues from it, but only with the same loop configuration and the same
task description; anything else is refused. The batch of step ``n`` comes
from ``batch_rng(seed, n)``, and the random state of torch is set from the
seed and ``n`` before every step, so dropout and any noise the task draws do
not depend on where a run was stopped. On the CPU a run that is stopped and
continued ends with the same weights, bit for bit, as one that is not; on a
GPU some kernels add in varying order and the two agree only closely.

How a session ends, as ``status`` of the result and the run record:

    finished   all steps are done; the task's evaluation ran at the end
    paused     the next step would come too close to ``deadline``
    stopped    a stop was asked for: ``stop`` was set, or SIGINT or SIGTERM
               arrived (a second signal ends the process at once)
    diverged   a loss was not finite; the last checkpoint is the last good one
    failed     an exception, which is raised again after the record is written

A finished, paused or stopped session saves a checkpoint first. Checkpoints
hold tensors, numbers and text only, so ``torch.load(..., weights_only=True)``
reads them.
"""

from __future__ import annotations

import json
import math
import os
import platform
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from dwm.data.build import file_sha256
from dwm.learn.data import batch_rng
from dwm.runs import write_run_record

CHECKPOINT = "checkpoint.pt"
FORMAT = 1
SCHEDULES = ("cosine", "wsd", "constant")
PRECISIONS = ("fp32", "bf16")
# Purpose numbers of the random streams of the loop (see dwm.data.splits for the scheme).
PURPOSE_STEP = 4  # random state of torch before a step
PURPOSE_INIT = 5  # random state of torch before the network is built


class ResumeMismatchError(RuntimeError):
    """The checkpoint in the run folder belongs to another configuration."""


@dataclass(frozen=True)
class LoopConfig:
    steps: int
    lr: float
    warmup_steps: int = 0
    schedule: str = "cosine"
    decay_fraction: float = 0.2  # wsd: the last share of the steps, in which the rate falls
    final_lr_fraction: float = 0.1  # the rate at the end, as a share of ``lr``
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float | None = 1.0  # largest norm of the gradient, None for no clipping
    checkpoint_every: int = 500
    log_every: int = 50
    eval_every: int = 0  # 0 evaluates only at the end
    seed: int = 0
    precision: str = "bf16"

    def __post_init__(self) -> None:
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {self.schedule!r}")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {self.precision!r}")
        if self.steps < 1 or not 0 <= self.warmup_steps <= self.steps:
            raise ValueError("steps must be at least 1 and warmup_steps lie in 0..steps")
        if self.checkpoint_every < 1 or self.log_every < 1 or self.eval_every < 0:
            raise ValueError("checkpoint_every and log_every must be at least 1")
        if not 0.0 < self.decay_fraction <= 1.0:
            raise ValueError("decay_fraction must lie in (0, 1]")


class Task(Protocol):
    """What a network brings to the loop."""

    kind: str  # kind of the run record, such as "train-state-reader"
    data_manifest_sha256: str | None

    def describe(self) -> dict:
        """Everything that decides the network and its data, as plain values."""

    def build_model(self) -> torch.nn.Module: ...

    def batch(self, rng: np.random.Generator, device: torch.device) -> Any:
        """The batch of one step, drawn from ``rng`` alone."""

    def loss(self, model: torch.nn.Module, batch: Any, step: int) -> dict[str, torch.Tensor]:
        """Scalar tensors: ``loss`` is minimised, the others are logged next to it."""

    def evaluate(self, model: torch.nn.Module, device: torch.device) -> dict:
        """Numbers measured on held-out data. The loop calls it in eval mode."""


@dataclass(frozen=True)
class RunResult:
    status: str
    step: int  # the step of the checkpoint the session leaves behind
    checkpoint: Path | None
    record: Path


def learning_rate(config: LoopConfig, step: int) -> float:
    """The rate of step ``step`` (counted from 0)."""
    if step < config.warmup_steps:
        return config.lr * (step + 1) / config.warmup_steps
    final = config.lr * config.final_lr_fraction
    if config.schedule == "constant":
        return config.lr
    if config.schedule == "cosine":
        span = config.steps - config.warmup_steps
        progress = (step - config.warmup_steps) / span if span else 0.0
        return final + (config.lr - final) * 0.5 * (1.0 + math.cos(math.pi * progress))
    decay_steps = max(1, round(config.decay_fraction * config.steps))
    decay_start = config.steps - decay_steps
    if step < decay_start:
        return config.lr
    return final + (config.lr - final) * (1.0 - (step - decay_start) / decay_steps)


def parameter_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Weights of two or more dimensions decay; biases and norm scales do not."""
    params = [p for p in model.parameters() if p.requires_grad]
    return [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]


def _seed(seed: int, step: int, purpose: int) -> int:
    return int(np.random.SeedSequence([int(seed), int(step), purpose]).generate_state(1)[0])


def _differences(saved: dict, now: dict, prefix: str) -> list[str]:
    keys = sorted(set(saved) | set(now))
    return [f"{prefix}.{key}" for key in keys if saved.get(key) != now.get(key)]


class _Signals:
    """SIGINT and SIGTERM ask for a stop at the next step; a second one ends the process."""

    def __init__(self, event: threading.Event) -> None:
        self.event = event
        self.previous: dict[int, Any] = {}

    def _handle(self, signum, frame) -> None:
        if self.event.is_set():
            raise KeyboardInterrupt(f"signal {signum} arrived a second time")
        self.event.set()

    def __enter__(self) -> _Signals:
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                self.previous[signum] = signal.signal(signum, self._handle)
        return self

    def __exit__(self, *exc) -> None:
        for signum, handler in self.previous.items():
            signal.signal(signum, handler)


def _environment(device: torch.device) -> dict:
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
    else:
        name = platform.processor() or platform.machine()
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device_name": name,
        "threads": torch.get_num_threads(),
    }


def _save(path: Path, state: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def train(
    task: Task,
    config: LoopConfig,
    run_dir: Path,
    record_dir: Path,
    *,
    device: str | torch.device = "cpu",
    deadline: float | None = None,
    stop: threading.Event | None = None,
    clock: Callable[[], float] = time.time,
    deadline_margin_s: float = 120.0,
) -> RunResult:
    """Trains ``task`` until the run is done or the session has to end; see the module.

    ``deadline`` is a time as given by ``clock`` (seconds since the epoch). A
    step starts only if it, a checkpoint and ``deadline_margin_s`` fit before.
    """
    started = time.time()
    device = torch.device(device)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / CHECKPOINT
    loop_values = json.loads(json.dumps(asdict(config)))
    task_values = json.loads(json.dumps(task.describe()))

    torch.manual_seed(_seed(config.seed, 0, PURPOSE_INIT))
    model = task.build_model().to(device)
    optimizer = torch.optim.AdamW(
        parameter_groups(model, config.weight_decay),
        lr=config.lr,
        betas=config.betas,
        fused=True if device.type == "cuda" else None,
    )
    progress = {"history": [], "evaluations": [], "train_seconds": 0.0, "session": 0}
    step = 0
    saved_step: int | None = None
    if path.exists():
        saved = torch.load(path, map_location=device, weights_only=True)
        differing = _differences(json.loads(saved["loop"]), loop_values, "loop")
        differing += _differences(json.loads(saved["task"]), task_values, "task")
        if differing:
            raise ResumeMismatchError(
                f"{path} belongs to another run; it differs in {', '.join(differing)}"
            )
        if saved["step"] >= config.steps:
            raise ValueError(f"the run in {run_dir} is finished ({saved['step']} steps)")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        progress = json.loads(saved["progress"])
        step = saved_step = int(saved["step"])
    start_step = step
    progress["session"] += 1
    earlier_seconds = progress["train_seconds"]  # of the sessions before this one
    session_seconds = 0.0

    def checkpoint() -> None:
        nonlocal saved_step
        state = {
            "format": FORMAT,
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "loop": json.dumps(loop_values, sort_keys=True),
            "task": json.dumps(task_values, sort_keys=True),
            "progress": json.dumps(
                {**progress, "train_seconds": earlier_seconds + session_seconds}, allow_nan=False
            ),
        }
        _save(path, state)
        saved_step = step

    def evaluate() -> None:
        model.eval()
        try:
            values = task.evaluate(model, device)
        finally:
            model.train()
        progress["evaluations"].append({"step": step, **values})

    sums: dict[str, torch.Tensor] = {}
    counted = 0
    status = "finished"
    error = None
    stop_asked = threading.Event()
    bf16 = config.precision == "bf16"
    clip = config.grad_clip if config.grad_clip is not None else math.inf
    model.train()
    try:
        with _Signals(stop_asked):
            while step < config.steps:
                if stop_asked.is_set() or (stop is not None and stop.is_set()):
                    status = "stopped"
                    break
                done = step - start_step
                per_step = session_seconds / done if done else 0.0
                if deadline is not None and clock() + deadline_margin_s + 2 * per_step > deadline:
                    status = "paused"
                    break
                began = time.perf_counter()
                lr = learning_rate(config, step)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                torch.manual_seed(_seed(config.seed, step, PURPOSE_STEP))
                batch = task.batch(batch_rng(config.seed, step), device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                    parts = task.loss(model, batch, step)
                optimizer.zero_grad(set_to_none=True)
                parts["loss"].backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
                step += 1
                parts = {name: value.detach().float() for name, value in parts.items()}
                parts["grad_norm"] = norm.detach().float()
                for name, value in parts.items():
                    sums[name] = sums[name] + value if name in sums else value
                counted += 1

                at_end = step == config.steps
                if step % config.log_every == 0 or at_end or step % config.checkpoint_every == 0:
                    means = {name: float(total) / counted for name, total in sums.items()}
                    if not all(math.isfinite(v) for v in means.values()):
                        status = "diverged"
                        break
                    if step % config.log_every == 0 or at_end:
                        loss = means.pop("loss")
                        progress["history"].append({"step": step, "lr": lr, "loss": loss, **means})
                        sums, counted = {}, 0
                session_seconds += time.perf_counter() - began
                if (config.eval_every and step % config.eval_every == 0) or at_end:
                    evaluate()
                if step % config.checkpoint_every == 0 or at_end:
                    checkpoint()
        if status in ("stopped", "paused") and saved_step != step:
            checkpoint()
    except BaseException as caught:
        status = "aborted" if isinstance(caught, KeyboardInterrupt) else "failed"
        error = f"{type(caught).__name__}: {caught}"
        _record(task, config, device, deadline, run_dir, record_dir, started, status, saved_step,
                start_step, progress, session_seconds, path, error)
        raise
    return RunResult(
        status=status,
        step=saved_step if saved_step is not None else 0,
        checkpoint=path if saved_step is not None else None,
        record=_record(task, config, device, deadline, run_dir, record_dir, started, status,
                       saved_step, start_step, progress, session_seconds, path, error),
    )


def _record(task, config, device, deadline, run_dir, record_dir, started, status, saved_step,
            start_step, progress, session_seconds, path, error) -> Path:
    step = saved_step if saved_step is not None else 0
    done = step - start_step
    metrics = {
        "status": status,
        "step": step,
        "steps": config.steps,
        "started_at_step": start_step,
        "session": progress["session"],
        "train_seconds": progress["train_seconds"] + session_seconds,  # before this session
        "steps_per_second": done / session_seconds if done > 0 and session_seconds > 0 else None,
        "history": progress["history"],
        "evaluations": progress["evaluations"],
        "checkpoint": str(path) if saved_step is not None else None,
        "checkpoint_sha256": file_sha256(path) if saved_step is not None else None,
    }
    if error is not None:
        metrics["error"] = error
    when = None
    if deadline is not None:
        when = datetime.fromtimestamp(deadline, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_config = {
        "loop": asdict(config),
        "task": task.describe(),
        "device": str(device),
        "deadline_utc": when,
        "run_dir": str(run_dir),
    }
    return write_run_record(
        record_dir, task.kind, run_config, config.seed, metrics, task.data_manifest_sha256,
        started, environment=_environment(device),
    )
