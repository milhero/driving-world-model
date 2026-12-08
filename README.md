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

Stage 1 in progress: the simulator, the dataset builder with its guard and
the copy-last-frame baseline exist. No model yet.

## Where things are

- `HYPOTHESES.md`: hypotheses, registered before the first measurement run.
- `docs/log/`: dated experiment log.
- `docs/data-card.md`: where the data comes from and what it contains.
- `STYLE.md`: writing rules for everything in this repository.
- `src/dwm/sim/`: the simulator, the ground truth of the project.
- `src/dwm/data/`: data-collection drivers, splits, dataset builder and guard.
- `src/dwm/bench/`: metrics and baselines of the test bench.

## Running the checks

Python 3.12 or newer.

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # Windows: .venv\Scripts\pip
pytest -q
ruff check .
```

## Reproducing

One command reruns the data path in small on any machine: it builds a few
episodes of every split from their seeds, checks them with the guard and
computes the copy-last-frame baseline.

```
python tools/reproduce_small.py
```

The full dataset is built with `python -m dwm.data.build`, see
`docs/data-card.md`.

## License

Code: MIT, see `LICENSE`. Documentation, reports and data: CC BY 4.0, see
`LICENSE-docs`.
