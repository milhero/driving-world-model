# 0001 Stage 1: world, dataset v1 and the baseline

Date: 2026-12-08

## Question

Three things had to be settled before any model is trained. Does the browser
port of the simulator agree with the Python reference within the stated
tolerance? Is dataset v1 what its plan describes? And what does the simplest
possible predictor score, so that later results have a line next to them?

## Setup

Code: commit `ec7a027` for the dataset and the guard, commit `33ee41c` for
the baseline, commit `1616759` for the comparison of builds. Every run
record and every shard names its commit.

Simulator parity: `tests/test_golden.py` and `web/sim/test/parity.test.ts`
replay the rollouts and probes in `tests/golden/` and hold both versions to
the same tolerances: every recorded number of the state within 1e-9 at every
step, at most 6 pixels per image with a channel difference above 1, and at
most 1 % of the pixels of an image different at all. The golden tracks come
from seeds that no split uses.

Dataset: `python -m dwm.data.build --split <name> --out <dir> --workers 6`
for `train`, `val`, `test_known` and `test_novel`, on Linux (WSL 2), Python
3.12.3, numpy 2.5.5, from a clean checkout. The constants are in
`src/dwm/data/splits.py`.

Guard: `python -m dwm.data.guard --data <dir> --summary
data_cards/v1.summary.json`. It drives all 2500 episodes again from their
plan and compares them with the stored ones.

Baseline: `python -m dwm.bench.baselines --data <dir> --split <name>
--summary data_cards/v1.summary.json --out results/baselines` for `val`,
`test_known` and `test_novel`, horizons 1, 2, 5, 10, 20 and 50 steps of 0.1 s.

Rebuilds: `val` was built a second time on the same machine, and `val` and
`test_known` were built on Windows 11 with the same Python and numpy
versions. `python tools/compare_builds.py` compared each rebuild with the
dataset.

Viewing: 21 episodes of `train`, seven per kind of driver, drawn at random
from four shards, every 25th frame, looked at by eye together with the
takeover and off-road flags of each frame.

## Result

Parity. Both test suites pass in CI at commit `33ee41c`, so the two versions
agree within the tolerances above.

Dataset. The guard passed without a finding and without a note. All numbers
of the dataset are in `data_cards/v1.summary.json`: 2000, 100, 100 and 300
episodes of 201 frames, the driver mix exactly as planned in every split, no
frame of the novel range outside of `test_novel`, and 10.2 % of the valid
frames of `test_novel` in the novel range, spread over 199 of its 300
episodes.

Rebuilds. The second build on the same machine is equal to the first bit
for bit
(`results/checks/build-comparison-20261208T194518Z-1616759.json`). The
builds on Windows are not
(`results/checks/build-comparison-20261208T194522Z-1616759.json` for `val`,
`results/checks/build-comparison-20261208T194527Z-1616759.json` for
`test_known`). All flags, track seeds and kinds of drivers are equal.
Commands differ by at most 6e-8, states by at most 2.4e-4 (one step of a
32-bit number at a distance of some thousand metres along the track),
curvature by at most 2e-9. Of the 20100 images of a split, 12 and 18 differ,
each in one pixel by one step of one channel.

Baseline. PSNR in dB of the copy-last-frame prediction, mean over the pairs
whose two frames differ (`psnr_mean_changed`). There is no model yet, so
this table is the line itself.

| Split | h=1 | h=2 | h=5 | h=10 | h=20 | h=50 |
|---|---|---|---|---|---|---|
| `val` | 30.17 | 26.46 | 23.54 | 22.98 | 22.15 | 21.84 |
| `test_known` | 29.97 | 26.30 | 23.53 | 22.96 | 22.12 | 21.78 |
| `test_novel` | 30.60 | 26.82 | 23.63 | 23.04 | 22.08 | 21.72 |
| `test_novel`, frames of the known range | 30.56 | 26.79 | 23.63 | 23.08 | 22.11 | 21.77 |
| `test_novel`, frames of the novel range | 30.90 | 27.08 | 23.56 | 22.61 | 21.82 | 21.35 |

Sources, in the order of the first three rows:

- `results/baselines/baseline-copy-last-frame-20261208T193232Z-33ee41c.json`
- `results/baselines/baseline-copy-last-frame-20261208T193239Z-33ee41c.json`
- `results/baselines/baseline-copy-last-frame-20261208T193249Z-33ee41c.json`

The last two rows are `by_range` in the third record. The rows of the novel
range rest on 4626 (h=50) to 6124 (h=1) pairs. The records also hold the
mean over all pairs, the share of pairs of equal frames (at most 0.6 % at
any horizon in any split) and the line per kind of driver.

Viewing. In the seven `pursuit` episodes the vehicle stays in its lane, the
road ahead is straight or bends, and the centre dashes move from frame to
frame. In the seven `random` episodes the vehicle leaves the road in every
one, and between 21 % and 88 % of the steps are takeover steps. In the seven
`recovery` episodes the first frame shows the road at an angle or from the
grass, and the vehicle is back in its lane by the second frame shown,
2.5 s later. No frame looks broken, and the flags match what the frames show.

## Assessment

The stage is complete in the sense of its gate: both versions of the
simulator agree within the tolerance, the data card and the summary exist,
the guard has no finding, and the baseline is measured.

What the baseline says. Copying the last frame scores about 30 dB one step
ahead and falls to about 23 dB within one second. After that it hardly
drops further: at 5 s it is still near 22 dB. In this sparse scene a frame
from somewhere else on the road already matches sky and grass, so about
22 dB is what a prediction without any knowledge of the motion scores. A
world model that predicts motion has to score above these lines: about 30 dB
at one step and about 23 dB at one second and beyond. The thresholds of the
later gates are set separately.

What it does not show. The three splits differ by less than 0.7 dB at any
horizon. For this baseline `test_novel` as a whole is not harder than
`test_known`. Within `test_novel`, the frames of the novel range score up to
0.5 dB lower from one second on and 0.3 dB higher at one step. Why is not
examined here. None of this says anything about how a learned model behaves
on the novel range.

The kinds of drivers differ more than the splits: pairs from `random`
episodes score up to 3.6 dB higher at half a second than pairs from
`pursuit` episodes. A comparison with a model therefore uses the line of the same
split, the same range and, where it matters, the same kind of driver.

Limits.

- PSNR in this scene is dominated by large uniform areas. It is a line to
  beat, not a measure of whether lane markings are in the right place.
- The `random` episodes are the only ones in which the command does not
  follow from the view, and a large part of their steps is driven by the
  takeover. The share of freely chosen commands in the whole dataset is
  small. Whether this is enough for a model to learn the effect of a command
  is a question for stage 4.
- The guard renders only the first and the last image of every episode
  again. The images in between are covered by checksums.
- The dataset is exactly reproducible on Linux. On Windows it is
  reproducible up to the last digit, as measured above. Results of this
  project refer to the Linux build, identified by the checksums in
  `data_cards/v1.summary.json`. Other platforms were not tried.

What follows. The next stage trains the tokenizer on `train` and `val`. The
test splits stay untouched until a model exists.
