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

Stage 1 complete: the simulator and its browser port agree within the stated
tolerance, dataset v1 is built and has passed its guard, and the
copy-last-frame baseline is measured on it. The log entry
`docs/log/0001-stage-1-world.md` has the details. No model yet.

## Where things are

- `HYPOTHESES.md`: hypotheses, registered before the first measurement run.
- `docs/log/`: dated experiment log.
- `docs/data-card.md`: where the data comes from and what it contains.
- `data_cards/`: the numbers of each built dataset, written by the guard.
- `results/`: run records, one file per measurement.
- `STYLE.md`: writing rules for everything in this repository.
- `src/dwm/sim/`: the simulator, the ground truth of the project.
- `src/dwm/data/`: data-collection drivers, splits, dataset builder and guard.
- `src/dwm/bench/`: metrics and baselines of the test bench.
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

One command reruns the data path in small on any machine: it builds a few
episodes of every split from their seeds, checks them with the guard and
computes the copy-last-frame baseline.

```
python tools/reproduce_small.py
```

The full dataset is built with `python -m dwm.data.build`, checked with
`python -m dwm.data.guard` and measured with `python -m dwm.bench.baselines`.
`docs/data-card.md` describes the data, and the log entry of stage 1 lists
the exact commands.

## License

Code: MIT, see `LICENSE`. Documentation, reports and data: CC BY 4.0, see
`LICENSE-docs`.
