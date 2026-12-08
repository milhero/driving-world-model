# Experiment log

One file per entry, in the order the work happened. File name:
`NNNN-<slug>.md` with a four-digit running number, for example
`0001-stage-1-world.md`.

Entries are not rewritten after the fact. If a later run changes the picture,
a new entry says so and links back. Failed attempts are logged like any other
result.

## Entry format

```
# NNNN Title

Date: YYYY-MM-DD

## Question
What the run was meant to find out.

## Setup
Code version, data, configuration and anything else needed to repeat it.

## Result
The measured values, each with the path of the run record or summary file it
comes from, and the baseline next to it.

## Assessment
What the result means, what it does not show, and what follows.
```

Run records are written by `dwm.runs.write_run_record` and stored under
`results/`. Evaluations on a test split are always logged here.
