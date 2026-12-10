# 0003 Stage 2: the state reader

Date: 2026-12-10

## Question

The test bench measures dreams with an instrument: a state reader that
reads the lateral offset, the heading error, the speed and "beside the road"
from frames. Before it reads a single dream, three things have to be known.
How large is its own error on real frames that it was not trained on? Does
it read speed from motion, or from something a single frame shows? And how
far is the position along the track off when it is summed from the read
speed?

## Setup

Code: commit `f1fe268` for the training, commit `6fb9631` for the measures
reported here. Network and measures are described at the top of
`src/dwm/learn/state_reader.py`. The training loop is `src/dwm/learn/loop.py`.

Network: five convolutions and two linear layers, 513,000 parameters. Input
four consecutive frames of 96 × 64 pixels. Output for the last frame: offset,
heading error and speed, each normed with the mean and spread of `train`,
and the logit of "beside the road". Loss: Huber with its bend at one spread on
the three quantities, the heading error the short way round, offset and
heading only on valid frames, plus binary cross entropy, all with equal
weight.

Training: `python -m dwm.learn.state_reader train --data <dir> --summary
data_cards/v1.summary.json --seed <n> --runs <dir> --records
results/state-reader --device cuda --until <time>` on `train` of dataset v1,
20,000 steps of 256 windows, AdamW with learning rate 2e-3, 500 steps of
warmup, cosine decay to a tenth, weight decay 0.05 on weights of two or more
dimensions, bf16, on one RTX 3060 under WSL 2. Seeds 0, 1 and 2. A pilot of
3,000 steps with seed 100 came first; it measured the speed of training and
left the recipe as it was set before.

Selection: set before the first run, the reader with the lowest loss on
`val` at the end of training becomes the instrument of the test bench.

Measures: `python -m dwm.learn.state_reader measure --data <dir> --summary
data_cards/v1.summary.json --run <dir> --records results/state-reader` on all
19,800 windows of `val` that end at frame 3 or later. Baseline: the mean of
`train` for every frame, and the share of frames beside the road in `train`
as a probability.

Probes: `still` shows the last frame four times, `shuffled` shows the four
frames in a random order other than the true one. Two rules are reported.
The first was set before the first run: a probe is passed when the speed
error under it is at least that of the baseline. A review of the code then
showed that this rule also passes a reading that is merely shifted or scaled
and still knows the speed. The second rule was added after that review,
after the pilot had been measured and before the results of the three main
runs were looked at: the read speed is mapped onto the true speed by a
straight line fitted on half of the 20 tracks of `val` and scored on the
other half, both ways; `kept` is the share of the error of a constant,
fitted alike, that the line removes. A probe is passed when `kept` is at
most 0.2.

Records: run records name paths below the home folder as `~/...`. The
records of this entry were written before the code did so and were changed
in this one respect afterwards.

## Result

Training. All three runs finished. Loss on `val` at the end: 0.0542 for seed
0 (`results/state-reader/train-state-reader-20261210T161401Z-f1fe268.json`),
0.0569 for seed 1 (`results/state-reader/train-state-reader-20261210T162219Z-f1fe268.json`)
and 0.0548 for seed 2 (`results/state-reader/train-state-reader-20261210T163048Z-f1fe268.json`).
Each run took under 8 minutes. The loss on `val`, taken every 2,000 steps,
fell to step 18,000 with one small rise at step 16,000 and was level from
there to the end. Seed 0 is the instrument.

Measures on `val` (seed 0:
`results/state-reader/measure-state-reader-20261210T163147Z-6fb9631.json`;
seed 1: `results/state-reader/measure-state-reader-20261210T163206Z-6fb9631.json`;
seed 2: `results/state-reader/measure-state-reader-20261210T163225Z-6fb9631.json`).
Mean absolute error, the range over the three seeds in brackets.

| Quantity | Seed 0 | Three seeds | Baseline |
|---|---|---|---|
| offset, m | 0.084 | 0.079 to 0.088 | 1.176 |
| heading error, rad | 0.0122 | 0.0118 to 0.0122 | 0.0803 |
| speed, m/s | 0.164 | 0.164 to 0.169 | 2.537 |

The error of the offset comes almost entirely from the `random` driver,
whose episodes leave the road and end far out on the grass: seed 0 has 0.018
m for `pursuit`, 0.026 m for `recovery` and 0.444 m for `random`. The root
mean square error of the offset is 0.564 m against 2.872 m for the baseline.

Beside the road, seed 0: Brier score 0.0019 against 0.0775 for the baseline,
99.8 % of the frames right against 91.5 %, 99.5 % of the frames beside the
road found, false alarms on 0.18 % of the others.

Position along the track, seed 0, mean absolute error in metres after the
horizon, over the stretches whose frames are all valid:

| Horizon | Stretches | Read speed | True speed | Read against true speed | Baseline |
|---|---|---|---|---|---|
| 1 s | 1898 | 0.30 | 0.24 | 0.11 | 2.64 |
| 2 s | 1797 | 0.58 | 0.48 | 0.19 | 5.14 |
| 5 s | 1495 | 1.29 | 1.12 | 0.37 | 12.08 |
| 10 s | 995 | 2.44 | 2.21 | 0.62 | 22.88 |

The sum over the true speed is already off, because speed is not the whole
progress along the centre line: a heading error and an offset in a bend
change it. The reader adds less to the error than the summing itself.

Probes, seed 0, speed error in m/s and information kept:

| Probe | Error | Mean read speed | Rule 1 | Kept | Rule 2 |
|---|---|---|---|---|---|
| none | 0.164 | | | 0.936 | |
| still | 10.86 | 0.87 | passed | 0.040 | passed |
| shuffled | 3.17 | 11.84 | passed | 0.104 | passed |

Both probes pass both rules for all three seeds; the information kept lies
between 0.034 and 0.057 for `still` and between 0.088 and 0.107 for
`shuffled`. The baseline error of the speed is 2.537.

Pilot: seed 100, 3,000 steps, speed error 0.253 m/s, both probes passed
(`results/state-reader/train-state-reader-20261210T160456Z-f1fe268.json`,
`results/state-reader/measure-state-reader-20261210T163131Z-6fb9631.json`).
Two earlier starts of the pilot left no record: the first was ended by WSL
before it wrote anything, the second was refused by the command because its
deadline had arrived empty. The records of `f1fe268` that measure the same
checkpoints without the second rule are kept beside the others.

Small run: `tools/reproduce_small.py` now also trains a reader with 8
channels for 300 steps on the CPU and compares its measures with the stored
ones. That reader is too small and too briefly trained to learn motion: it
reads speed mostly from single frames, and both probes fail there
(`tools/reproduce_small.expected.json`). The small run checks the path, not
the quality of the reader. Linux and Windows agree within its tolerances.

## Assessment

The reader reads all four quantities from real frames far better than the
baseline, and the three seeds differ little. With a still picture it reads
almost no speed and keeps almost none of the information, so it takes the
speed from motion. The small run shows that the shortcut through a single
frame exists and can be learned; the probes catch it there.

Limits. The instrument was chosen on `val` and measured on the same `val`, so
its own error is slightly flattering. `val` holds 100 episodes on 20 tracks,
and the stretches along the track overlap, so their number overstates how
independent they are. The offset is hard to read far from the road, where
the camera sees grass only. The position along the track summed from speed
drifts by about 2 m in 10 s even with the true speed; a dream measured that
way inherits this drift, and the report on dreams has to show it as its own
line. The reader was trained on real frames; how it reads dreamed frames,
whose errors mix with its own, is not known yet. No test split was read.

What follows. The tokenizer is trained next, and its gate is defined through
this reader: a reconstructed frame has to keep what the reader needs.
