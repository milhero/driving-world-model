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

Stage 0: repository, tests, style check and the skeleton for hypotheses and
the experiment log. No model and no measurements yet.

## Where things are

- `HYPOTHESES.md`: hypotheses, registered before the first measurement run.
- `docs/log/`: dated experiment log.
- `STYLE.md`: writing rules for everything in this repository.
- `src/dwm/`: the Python package.

## Running the checks

Python 3.12 or newer.

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # Windows: .venv\Scripts\pip
pytest -q
ruff check .
```

## License

Code: MIT, see `LICENSE`. Documentation, reports and data: CC BY 4.0, see
`LICENSE-docs`.
