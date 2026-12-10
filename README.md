# driving-world-model

Working title. The project builds a small driving simulator, trains a world
model that learns to continue the driver's view from images and steering
commands, and trains a driver that never touches the simulator while learning.
The driver is then tested in the real simulator. The research question is when
the verdict of such a dream can be trusted: which cheap measurements predict
that a ranking of drivers obtained inside the world model agrees with the
ranking obtained in the simulator, whether the model's own uncertainty flags
its errors, and how both hold up on track properties never seen in training.

## Status

The work proceeds in stages. Built so far is stage 1: the simulator, its
TypeScript port, dataset v1 and two baselines that use no model. The port
agrees with the Python reference within the stated tolerance when both are
run by the test suites, the port under Node. Agreement in the engines of
actual browsers has not been tested yet. Dataset v1 has passed its guard. The
log entries `docs/log/0001-stage-1-world.md` and
`docs/log/0002-stage-1-review.md` have the details; the second corrects and
extends the first. Stage 2 has begun with the state reader, the instrument
of the test bench, trained and measured on real frames
(`docs/log/0003-stage-2-state-reader.md`). No world model yet.

## Where things are

- `HYPOTHESES.md`: hypotheses, to be registered before the first run that
  measures a world model, and what is known before that.
- `docs/log/`: dated experiment log.
- `docs/data-card.md`: where the data comes from and what it contains.
- `data_cards/`: the numbers of each built dataset, written by the guard.
- `results/`: run records, one file per measurement.
- `STYLE.md`: writing rules for everything in this repository.
- `src/dwm/sim/`: the simulator, the ground truth of the project.
- `src/dwm/data/`: data-collection drivers, splits, dataset builder and guard.
- `src/dwm/bench/`: metrics and baselines of the test bench.
- `src/dwm/learn/`: training data in memory, the shared training loop, the
  check before a run takes the GPU, and the state reader, the instrument that
  reads offset, heading, speed and "beside the road" from frames.
- `web/sim/`: the simulator in TypeScript, for the browser. Python is the
  reference; the port is tested against the rollouts in `tests/golden/`.

## Running the checks

Python 3.12 or newer.

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # Windows: .venv\Scripts\pip
pytest -q
ruff check .
```

Training needs PyTorch, which is the optional group `train`. Install the build
that fits the machine first: the CPU build for the checks, the CUDA build for
training on a GPU. Without PyTorch the tests of the training loop are skipped.
No test uses a GPU.

```
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu     # or /whl/cu130
.venv/bin/pip install -e ".[dev,train]"
```

The browser port needs Node 22.12 or newer.

```
cd web/sim
npm ci
npm run typecheck
npm test
```

The golden files both versions are tested against are written by
`python tools/export_golden.py`. They only change when the simulator changes
on purpose.

## Reproducing

One command reruns the data path in small: it builds a few episodes of every
split from their seeds, checks them with the guard, computes both baselines,
trains a small state reader on the CPU and compares the numbers with stored
ones. Without PyTorch the state reader is left out.

```
python tools/reproduce_small.py
```

The stored numbers were written on Linux. Another operating system gives
numbers that differ in the last digit, so the comparison allows a small
tolerance, named at the top of the tool. A training on another processor
ends a little apart, so the measures of the state reader may differ by a
share that is named there as well. The run has been checked on Linux and on
Windows 11, both x86-64. Other platforms have not been tried.

The full dataset is built with `python -m dwm.data.build`, checked with
`python -m dwm.data.guard` and measured with `python -m dwm.bench.baselines`.
The state reader is trained and measured with `python -m dwm.learn.state_reader`.
`docs/data-card.md` describes the data, and the log entries list the exact
commands.

## License

Code: MIT, see `LICENSE`. Documentation, reports and data: CC BY 4.0, see
`LICENSE-docs`.
