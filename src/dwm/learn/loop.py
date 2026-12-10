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
continues from it, but only with the same loop configuration, the same task
description and the same data; anything else is refused. The state of the
task, if it has one, is kept with the weights (see ``Task``). The batch of step ``n`` comes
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

A checkpoint is written only after the losses since the last one were found
finite, so the checkpoint in the folder is always a good one. A paused or
stopped session writes one before it ends. The checkpoint at the end is
written before the final evaluation; if that evaluation fails, the next call
only evaluates. Checkpoints hold tensors, numbers and text only, so
``torch.load(..., weights_only=True)`` reads them, and they are synced to
disk before they take the place of the old one.

History. Every entry of ``history`` holds the means over the ``n_steps``
steps since the entry before, also for a session that ends between two
regular entries, so every step is counted exactly once.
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
from dwm.runs import shown_path, write_run_record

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
    """What a network brings to the loop.

    ``data_manifest_sha256`` names the part the batches come from. Checksums
    of further parts, such as the one ``evaluate`` measures on, belong in
    ``describe``. A run continues only if both are unchanged.

    A task with a state of its own that has to survive a break, such as a
    moving average of the weights, also has ``state_dict()`` and
    ``load_state_dict(state)``. The state is kept in the checkpoint and has to
    consist of tensors, numbers and text.
    """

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
    """Writes a checkpoint so that a crash leaves either the old file or the new one."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    if hasattr(os, "O_DIRECTORY"):  # the new name itself, on POSIX systems
        folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)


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
    step starts only if it, the evaluation and the checkpoint that follow it
    (each as long as the last one took) and ``deadline_margin_s`` fit before
    the deadline. The margin also has to cover an evaluation whose length is
    not known yet, such as the first one.
    """
    started = time.time()
    device = torch.device(device)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / CHECKPOINT
    for stale in run_dir.glob(f"{CHECKPOINT}.*.tmp"):  # left by a crash while saving
        stale.unlink()
    identity = {
        "loop": json.loads(json.dumps(asdict(config))),
        "task": json.loads(json.dumps(task.describe())),
        "data": {"manifest_sha256": task.data_manifest_sha256},
    }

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
        differing = []
        for part, values in identity.items():
            differing += _differences(json.loads(saved[part]), values, part)
        if differing:
            raise ResumeMismatchError(
                f"{path} belongs to another run; it differs in {', '.join(differing)}"
            )
        progress = json.loads(saved["progress"])
        evaluated = [entry["step"] for entry in progress["evaluations"]]
        if saved["step"] >= config.steps and config.steps in evaluated:
            raise ValueError(f"the run in {run_dir} is finished ({saved['step']} steps)")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if hasattr(task, "load_state_dict"):
            task.load_state_dict(saved["task_state"])
        step = saved_step = int(saved["step"])
    start_step = step
    progress["session"] += 1
    earlier_seconds = progress["train_seconds"]  # of the sessions before this one
    session_seconds = 0.0
    took = {"step": 0.0, "evaluation": 0.0, "checkpoint": 0.0}  # in seconds of ``clock``

    def checkpoint() -> None:
        nonlocal saved_step
        began = clock()
        state = {
            "format": FORMAT,
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            **{part: json.dumps(values, sort_keys=True) for part, values in identity.items()},
            "progress": json.dumps(
                {**progress, "train_seconds": earlier_seconds + session_seconds}, allow_nan=False
            ),
        }
        if hasattr(task, "state_dict"):
            state["task_state"] = task.state_dict()
        _save(path, state)
        saved_step = step
        took["checkpoint"] = clock() - began

    def evaluate() -> None:
        began = clock()
        model.eval()
        try:
            values = task.evaluate(model, device)
        finally:
            model.train()
        progress["evaluations"].append({"step": step, **values})
        took["evaluation"] = clock() - began

    sums: dict[str, torch.Tensor] = {}
    counted = 0
    last_lr = learning_rate(config, max(step - 1, 0))

    def means() -> dict[str, float] | None:
        """Means of the logged values since the last entry; None if one is not finite."""
        values = {name: float(total) / counted for name, total in sums.items()}
        return values if all(math.isfinite(v) for v in values.values()) else None

    def flush() -> bool:
        """Adds the steps since the last entry to the history. False if a value is not finite."""
        nonlocal sums, counted
        if counted == 0:
            return True
        values = means()
        if values is None:
            return False
        loss = values.pop("loss")
        progress["history"].append(
            {"step": step, "n_steps": counted, "lr": last_lr, "loss": loss, **values}
        )
        sums, counted = {}, 0
        return True

    def due(after: int) -> tuple[bool, bool]:
        """Whether an evaluation and a checkpoint follow step number ``after``."""
        at_end = after == config.steps
        evaluation = bool(config.eval_every and after % config.eval_every == 0) or at_end
        return evaluation, after % config.checkpoint_every == 0 or at_end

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
                now = clock()
                if deadline is not None:
                    evaluation_due, _ = due(step + 1)
                    needed = deadline_margin_s + 2 * took["step"] + took["checkpoint"]
                    if evaluation_due:
                        needed += took["evaluation"]
                    if now + needed > deadline:
                        status = "paused"
                        break
                began = time.perf_counter()
                last_lr = learning_rate(config, step)
                for group in optimizer.param_groups:
                    group["lr"] = last_lr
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
                session_seconds += time.perf_counter() - began
                took["step"] = clock() - now

                evaluation_due, checkpoint_due = due(step)
                if step % config.log_every == 0 or step == config.steps:
                    if not flush():
                        status = "diverged"
                        break
                if checkpoint_due:
                    if counted and means() is None:
                        status = "diverged"
                        break
                    checkpoint()  # before the evaluation, so a failing one loses no steps
                if evaluation_due:
                    evaluate()
                    if checkpoint_due:
                        checkpoint()  # now holding the evaluation as well
            if status in ("stopped", "paused") and saved_step != step:
                if flush():
                    checkpoint()
                else:
                    status = "diverged"
            if status == "finished" and step not in [e["step"] for e in progress["evaluations"]]:
                evaluate()  # the final evaluation of an earlier session did not finish
                checkpoint()
    except BaseException as caught:
        status = "aborted" if isinstance(caught, KeyboardInterrupt) else "failed"
        error = f"{type(caught).__name__}: {caught}"
        _record(task, config, device, deadline, run_dir, record_dir, started, status, saved_step,
                start_step, progress, earlier_seconds + session_seconds, path, error)
        raise
    return RunResult(
        status=status,
        step=saved_step if saved_step is not None else 0,
        checkpoint=path if saved_step is not None else None,
        record=_record(task, config, device, deadline, run_dir, record_dir, started, status,
                       saved_step, start_step, progress, earlier_seconds + session_seconds, path,
                       error),
    )


def _record(task, config, device, deadline, run_dir, record_dir, started, status, saved_step,
            start_step, progress, train_seconds, path, error) -> Path:
    step = saved_step if saved_step is not None else 0
    done = step - start_step
    session_seconds = train_seconds - progress["train_seconds"]
    metrics = {
        "status": status,
        "step": step,
        "steps": config.steps,
        "started_at_step": start_step,
        "session": progress["session"],
        "train_seconds": train_seconds,
        "steps_per_second": done / session_seconds if done > 0 and session_seconds > 0 else None,
        "history": progress["history"],
        "evaluations": progress["evaluations"],
        "checkpoint": shown_path(path) if saved_step is not None else None,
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
        "run_dir": shown_path(run_dir),
    }
    return write_run_record(
        record_dir, task.kind, run_config, config.seed, metrics, task.data_manifest_sha256,
        started, environment=_environment(device),
    )
