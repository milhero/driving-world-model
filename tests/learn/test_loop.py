import json
import math
import signal
import sys
import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dwm.learn import loop  # noqa: E402
from dwm.learn.loop import LoopConfig, ResumeMismatchError, learning_rate, train  # noqa: E402
from dwm.runs import read_run_record, shown_path  # noqa: E402


class Toy:
    """A small regression with dropout, so that the loop's own randomness matters."""

    kind = "train-toy"
    data_manifest_sha256 = "ab" * 32

    def __init__(self, hidden=8, on_batch=None, nan_at=None):
        self.hidden = hidden
        self.on_batch = on_batch  # called with the number of the step, before it runs
        self.nan_at = nan_at
        self.step = 0
        self.evaluated = []
        self.w = torch.tensor([[1.0], [-2.0], [0.5], [3.0]])

    def describe(self):
        return {"name": "toy", "hidden": self.hidden}

    def build_model(self):
        return torch.nn.Sequential(
            torch.nn.Linear(4, self.hidden),
            torch.nn.LayerNorm(self.hidden),
            torch.nn.GELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(self.hidden, 1),
        )

    def batch(self, rng, device):
        x = torch.from_numpy(rng.standard_normal((16, 4)).astype(np.float32))
        return x.to(device), (x @ self.w).to(device)

    def loss(self, model, batch, step):
        if self.on_batch is not None:
            self.on_batch(step)
        x, y = batch
        mse = torch.nn.functional.mse_loss(model(x).float(), y)
        if self.nan_at is not None and step >= self.nan_at:
            mse = mse * float("nan")
        return {"loss": mse, "mse": mse.detach()}

    def evaluate(self, model, device):
        self.evaluated.append(True)
        x = torch.ones(2, 4, device=device)
        with torch.no_grad():
            return {"value": float(model(x).float().mean())}


def config(**changes):
    base = dict(
        steps=12, lr=3e-3, warmup_steps=3, schedule="cosine", final_lr_fraction=0.1,
        weight_decay=0.1, grad_clip=1.0, checkpoint_every=4, log_every=2, eval_every=0,
        seed=11, precision="fp32",
    )
    base.update(changes)
    return LoopConfig(**base)


def weights(path):
    state = torch.load(path, weights_only=True)
    return state["model"], state["optimizer"]


def assert_same_state(a, b):
    model_a, opt_a = weights(a)
    model_b, opt_b = weights(b)
    assert model_a.keys() == model_b.keys()
    for name in model_a:
        assert torch.equal(model_a[name], model_b[name]), name
    for key, state in opt_a["state"].items():
        for name, value in state.items():
            other = opt_b["state"][key][name]
            assert torch.equal(value, other) if torch.is_tensor(value) else value == other


def test_tests_see_no_gpu():
    assert not torch.cuda.is_available()


def test_learning_rate_warms_up_then_follows_a_cosine():
    c = config(steps=103, warmup_steps=3, lr=1.0, final_lr_fraction=0.1, schedule="cosine")
    assert learning_rate(c, 0) == pytest.approx(1 / 3)
    assert learning_rate(c, 2) == pytest.approx(1.0)
    assert learning_rate(c, 3) == pytest.approx(1.0)
    assert learning_rate(c, 53) == pytest.approx(0.1 + 0.9 * 0.5)
    assert learning_rate(c, 102) == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 0.99)))


def test_learning_rate_of_wsd_holds_then_falls_linearly():
    c = config(steps=100, warmup_steps=10, lr=1.0, final_lr_fraction=0.0, schedule="wsd",
               decay_fraction=0.2)
    assert learning_rate(c, 10) == 1.0 and learning_rate(c, 80) == 1.0
    assert learning_rate(c, 90) == pytest.approx(0.5)
    assert learning_rate(c, 99) == pytest.approx(0.05)


def test_unknown_schedule_or_precision_is_refused():
    with pytest.raises(ValueError):
        config(schedule="step")
    with pytest.raises(ValueError):
        config(precision="fp16")
    with pytest.raises(ValueError):
        config(warmup_steps=13)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_a_continued_run_ends_with_the_same_weights_as_one_without_a_break(tmp_path, precision):
    whole = train(Toy(), config(precision=precision), tmp_path / "a", tmp_path / "rec")
    assert whole.status == "finished" and whole.step == 12

    stop = threading.Event()
    task = Toy(on_batch=lambda step: stop.set() if step == 5 else None)
    first = train(task, config(precision=precision), tmp_path / "b", tmp_path / "rec", stop=stop)
    assert first.status == "stopped" and first.step == 6
    rest = train(Toy(), config(precision=precision), tmp_path / "b", tmp_path / "rec")
    assert rest.status == "finished" and rest.step == 12
    assert_same_state(whole.checkpoint, rest.checkpoint)


def test_another_configuration_does_not_continue_a_run(tmp_path):
    stop = threading.Event()
    task = Toy(on_batch=lambda step: stop.set() if step == 1 else None)
    train(task, config(), tmp_path / "run", tmp_path / "rec", stop=stop)
    with pytest.raises(ResumeMismatchError, match="lr"):
        train(Toy(), config(lr=1e-3), tmp_path / "run", tmp_path / "rec")
    with pytest.raises(ResumeMismatchError, match="hidden"):
        train(Toy(hidden=16), config(), tmp_path / "run", tmp_path / "rec")


def test_a_finished_run_is_not_run_again(tmp_path):
    train(Toy(), config(), tmp_path / "run", tmp_path / "rec")
    with pytest.raises(ValueError, match="finished"):
        train(Toy(), config(), tmp_path / "run", tmp_path / "rec")


def test_a_record_does_not_name_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setattr("dwm.runs.Path.home", lambda: tmp_path)
    result = train(Toy(), config(), tmp_path / "run", tmp_path / "rec")
    record = read_run_record(result.record)
    assert record["config"]["run_dir"] == "~/run"
    assert record["metrics"]["checkpoint"] == "~/run/checkpoint.pt"


def test_the_run_record_holds_everything_to_trace_the_run(tmp_path):
    result = train(Toy(), config(eval_every=6), tmp_path / "run", tmp_path / "rec")
    record = read_run_record(result.record)
    assert record["kind"] == "train-toy" and record["seed"] == 11
    assert record["data_manifest_sha256"] == "ab" * 32
    assert record["config"]["loop"]["lr"] == 3e-3 and record["config"]["task"]["hidden"] == 8
    assert record["config"]["device"] == "cpu"
    assert record["environment"]["torch"] == torch.__version__
    metrics = record["metrics"]
    assert metrics["status"] == "finished" and metrics["step"] == 12 and metrics["steps"] == 12
    assert metrics["started_at_step"] == 0 and metrics["session"] == 1
    assert metrics["train_seconds"] > 0 and metrics["steps_per_second"] > 0
    assert [h["step"] for h in metrics["history"]] == [2, 4, 6, 8, 10, 12]
    assert set(metrics["history"][0]) == {"step", "n_steps", "lr", "loss", "mse", "grad_norm"}
    assert [h["n_steps"] for h in metrics["history"]] == [2] * 6
    assert [e["step"] for e in metrics["evaluations"]] == [6, 12]
    assert "value" in metrics["evaluations"][-1]
    from dwm.data.build import file_sha256

    assert metrics["checkpoint"] == shown_path(result.checkpoint)
    assert metrics["checkpoint_sha256"] == file_sha256(result.checkpoint)


def test_a_stop_keeps_a_checkpoint_and_a_record(tmp_path):
    stop = threading.Event()
    task = Toy(on_batch=lambda step: stop.set() if step == 2 else None)
    result = train(task, config(), tmp_path / "run", tmp_path / "rec", stop=stop)
    assert result.status == "stopped" and result.step == 3
    assert torch.load(result.checkpoint, weights_only=True)["step"] == 3
    metrics = read_run_record(result.record)["metrics"]
    assert metrics["status"] == "stopped" and metrics["step"] == 3
    # the step after the last log gets an entry of its own, no step goes unlogged
    assert [(h["step"], h["n_steps"]) for h in metrics["history"]] == [(2, 2), (3, 1)]

    later = train(Toy(), config(), tmp_path / "run", tmp_path / "rec")
    second = read_run_record(later.record)["metrics"]
    assert second["started_at_step"] == 3 and second["session"] == 2
    # the history of the first session is carried on
    assert [h["step"] for h in second["history"]] == [2, 3, 4, 6, 8, 10, 12]
    assert sum(h["n_steps"] for h in second["history"]) == 12


def test_the_run_pauses_before_its_deadline(tmp_path):
    now = [1000.0]

    def clock():
        now[0] += 1.0  # every look at the clock costs a second
        return now[0]

    result = train(
        Toy(), config(steps=100), tmp_path / "run", tmp_path / "rec",
        deadline=1060.0, deadline_margin_s=20.0, clock=clock,
    )
    assert result.status == "paused" and 0 < result.step < 100
    assert now[0] <= 1060.0
    assert torch.load(result.checkpoint, weights_only=True)["step"] == result.step
    assert read_run_record(result.record)["metrics"]["status"] == "paused"


def test_a_loss_that_is_not_finite_keeps_the_last_good_checkpoint(tmp_path):
    result = train(Toy(nan_at=6), config(), tmp_path / "run", tmp_path / "rec")
    assert result.status == "diverged"
    assert torch.load(result.checkpoint, weights_only=True)["step"] == 4
    metrics = read_run_record(result.record)["metrics"]
    assert metrics["status"] == "diverged" and metrics["step"] == 4


def test_gradients_are_clipped_to_the_configured_norm(tmp_path):
    c = config(steps=1, warmup_steps=0, grad_clip=1e-3, betas=(0.0, 0.95), weight_decay=0.0)
    result = train(Toy(), c, tmp_path / "run", tmp_path / "rec")
    _, optimizer = weights(result.checkpoint)
    # with beta1 = 0 the first moment is the clipped gradient itself
    norm = torch.sqrt(sum((s["exp_avg"] ** 2).sum() for s in optimizer["state"].values()))
    assert float(norm) == pytest.approx(1e-3, rel=1e-3)
    history = read_run_record(result.record)["metrics"]["history"]
    assert history[0]["grad_norm"] > 1e-2  # the norm before clipping


def test_no_weight_decay_on_biases_and_norms():
    model = Toy().build_model()
    groups = loop.parameter_groups(model, weight_decay=0.1)
    decayed = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    for p in model.parameters():
        assert (id(p) in decayed) == (p.ndim >= 2)


def test_the_checkpoint_loads_without_unpickling_code(tmp_path):
    result = train(Toy(), config(steps=2, warmup_steps=0), tmp_path / "run", tmp_path / "rec")
    state = torch.load(result.checkpoint, weights_only=True)
    assert state["format"] == 1 and state["step"] == 2
    assert json.loads(state["loop"])["seed"] == 11


def test_an_evaluation_without_interval_runs_once_at_the_end(tmp_path):
    task = Toy()
    result = train(task, config(eval_every=0), tmp_path / "run", tmp_path / "rec")
    assert len(task.evaluated) == 1
    assert [e["step"] for e in read_run_record(result.record)["metrics"]["evaluations"]] == [12]


def test_a_stop_after_a_loss_that_is_not_finite_keeps_the_good_checkpoint(tmp_path):
    stop = threading.Event()
    task = Toy(nan_at=5, on_batch=lambda step: stop.set() if step == 5 else None)
    c = config(log_every=4, checkpoint_every=4)
    result = train(task, c, tmp_path / "run", tmp_path / "rec", stop=stop)
    assert result.status == "diverged" and result.step == 4
    assert torch.load(result.checkpoint, weights_only=True)["step"] == 4


def test_a_checkpoint_between_two_log_entries_is_written_only_if_the_losses_are_finite(tmp_path):
    c = config(log_every=4, checkpoint_every=3)
    result = train(Toy(nan_at=4), c, tmp_path / "run", tmp_path / "rec")
    assert result.status == "diverged" and result.step == 3
    assert torch.load(result.checkpoint, weights_only=True)["step"] == 3


def test_the_deadline_counts_the_time_of_an_evaluation(tmp_path):
    now = [1000.0]

    def clock():
        now[0] += 1.0
        return now[0]

    class SlowEvaluation(Toy):
        def evaluate(self, model, device):
            now[0] += 30.0
            return super().evaluate(model, device)

    result = train(
        SlowEvaluation(), config(steps=100, eval_every=5), tmp_path / "run", tmp_path / "rec",
        deadline=1080.0, deadline_margin_s=5.0, clock=clock,
    )
    assert result.status == "paused" and now[0] <= 1080.0


def test_other_data_does_not_continue_a_run(tmp_path):
    stop = threading.Event()
    task = Toy(on_batch=lambda step: stop.set() if step == 1 else None)
    train(task, config(), tmp_path / "run", tmp_path / "rec", stop=stop)
    other = Toy()
    other.data_manifest_sha256 = "cd" * 32
    with pytest.raises(ResumeMismatchError, match="data"):
        train(other, config(), tmp_path / "run", tmp_path / "rec")


class Averaging(Toy):
    """A task with a state of its own: a running mean of the loss, as an EMA would be."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.mean = torch.zeros(())
        self.seen = 0

    def loss(self, model, batch, step):
        parts = super().loss(model, batch, step)
        self.mean = 0.9 * self.mean + 0.1 * parts["mse"]
        self.seen += 1
        return parts

    def state_dict(self):
        return {"mean": self.mean.clone(), "seen": self.seen}

    def load_state_dict(self, state):
        self.mean, self.seen = state["mean"].clone(), int(state["seen"])


def test_the_state_of_a_task_is_saved_and_restored(tmp_path):
    whole = Averaging()
    train(whole, config(), tmp_path / "a", tmp_path / "rec")
    stop = threading.Event()
    first = Averaging(on_batch=lambda step: stop.set() if step == 5 else None)
    train(first, config(), tmp_path / "b", tmp_path / "rec", stop=stop)
    rest = Averaging()
    train(rest, config(), tmp_path / "b", tmp_path / "rec")
    assert rest.seen == 12 and torch.equal(rest.mean, whole.mean)


def test_a_failing_final_evaluation_keeps_the_final_checkpoint(tmp_path):
    class Broken(Toy):
        def evaluate(self, model, device):
            raise RuntimeError("evaluation broke")

    with pytest.raises(RuntimeError, match="evaluation broke"):
        train(Broken(), config(), tmp_path / "run", tmp_path / "rec")
    assert torch.load(tmp_path / "run" / loop.CHECKPOINT, weights_only=True)["step"] == 12
    # the next call only evaluates, then the run is finished
    task = Toy()
    result = train(task, config(), tmp_path / "run", tmp_path / "rec")
    assert result.status == "finished" and len(task.evaluated) == 1
    metrics = read_run_record(result.record)["metrics"]
    assert [e["step"] for e in metrics["evaluations"]] == [12] and metrics["started_at_step"] == 12


def test_a_crash_leaves_a_record_and_the_last_checkpoint(tmp_path):
    def crash(step):
        if step == 5:
            raise RuntimeError("out of memory, say")

    with pytest.raises(RuntimeError, match="out of memory"):
        train(Toy(on_batch=crash), config(), tmp_path / "run", tmp_path / "rec")
    (path,) = (tmp_path / "rec").glob("train-toy-*.json")
    metrics = read_run_record(path)["metrics"]
    assert metrics["status"] == "failed" and metrics["step"] == 4
    assert "out of memory" in metrics["error"]
    assert torch.load(tmp_path / "run" / loop.CHECKPOINT, weights_only=True)["step"] == 4


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM ends a process on Windows")
def test_sigterm_asks_the_run_to_stop_at_the_next_step(tmp_path):
    task = Toy(on_batch=lambda step: signal.raise_signal(signal.SIGTERM) if step == 4 else None)
    result = train(task, config(), tmp_path / "run", tmp_path / "rec")
    assert result.status == "stopped" and result.step == 5
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL  # handler put back


def test_ctrl_c_asks_the_run_to_stop_at_the_next_step(tmp_path):
    previous = signal.getsignal(signal.SIGINT)
    task = Toy(on_batch=lambda step: signal.raise_signal(signal.SIGINT) if step == 4 else None)
    result = train(task, config(), tmp_path / "run", tmp_path / "rec")
    assert result.status == "stopped" and result.step == 5
    assert signal.getsignal(signal.SIGINT) is previous
