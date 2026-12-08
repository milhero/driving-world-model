# Hypotheses

Status: Not registered yet. Registration happens before the first run that
measures a world model for one of the three questions below.

This file is the pre-registration of the project. Before that run it
receives, with a date, the hypotheses, the measured quantities, the
thresholds and the rule that decides when a result counts as confirmation or
refutation. After that date the registered text is not changed. Later remarks
are added below it with their own date.

## Research question

When can the verdict of a dream be trusted?

A world model is used as a test bench for drivers. Whether that is admissible
is hard to check on real roads, because the ground truth is missing. In a
simulator whose rules are programmed, not learned, the ground truth is known.
Three questions follow.

## Q1: Verdict

Do cheap measurements of a world model (image error, drift, obedience to
steering commands) predict whether the ranking of several drivers inside the
world model agrees with their ranking in the simulator?

## Q2: Self-assessment

Does the spread of several dreams of the same situation indicate where the
dream departs from the ground truth?

## Q3: Unseen territory

How fast does that trust decay on tracks whose properties never occurred in
training?

## Registered hypotheses

None yet.

## Known before registration

The registration is written with the following already known. It is listed
here so that a reader can judge what the hypotheses could have been fitted
to.

- The dataset and its numbers: `data_cards/v1.summary.json`.
- Two baselines that use no model, measured on `val`, `test_known` and
  `test_novel`: the run records under `results/baselines/`, read in
  `docs/log/0001-stage-1-world.md` and `docs/log/0002-stage-1-review.md`.

No world model has been trained, and none has been evaluated on any split.
This list is extended with a date whenever something further becomes known
before the registration.
