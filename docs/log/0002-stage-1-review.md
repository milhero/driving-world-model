# 0002 Stage 1 after review: corrections and additions to 0001

Date: 2026-12-08

## Question

Entry 0001 was reviewed after it was written. Five questions came out of the
review. Can a wrong port pass the parity tests? Is copy-last-frame the right
baseline to hold a model to? Do the published checksums identify the data?
Does the dataset reproduce beyond the one split that had been rebuilt? And
which statements of 0001 go further than their evidence?

Entry 0001 stays as it was written. Where this entry and 0001 disagree, this
entry holds.

## Setup

Code: commit `edb2e42` for the golden files and the tests of the port,
`e44e426` for the second baseline, the summary and the small run, `9b6b248`
for the parity record. Every run record names its commit.

Port. `tests/golden/rollout-manoeuvre.json` is a third golden rollout. It
starts at a negative distance, in the other lane, facing against the track
and above the top speed. It holds the top speed, brakes to a standstill and
keeps braking, turns around across the left edge of the road and returns to
its lane. The probes now include points on the last segment of the centre
line, which leads back to the first point, and a distance just below zero.
The tests of the port compare speed and steering as the observation reports
them, and they cover the speed limits of a start, the folded heading error
where the track is unknown, a restart and rendering into a given buffer.
`tests/test_golden.py::test_manoeuvre_covers_what_the_other_rollouts_leave_out`
asserts that the rollout contains each of these cases. One limit was added to
the image comparison: of all golden images together, at most 2 may differ
from the reference at all. `python tools/record_port_parity.py --out
results/checks` runs the tests of the port and stores the differences they
measure.

Baselines. `python -m dwm.bench.baselines --baseline mean-frame` scores one
fixed image as the prediction for every frame: the mean of all frames of
`train`, rounded to whole colour values. It is scored on the same pairs of
frames as copy-last-frame. Both baselines were run for `val`, `test_known`
and `test_novel` on Linux at commit `e44e426`, with the commands of 0001.

Rebuilds. The whole dataset was built a second time on the Linux machine of
0001 and once on Windows 11 with Python 3.12.10 and numpy 2.5.5. All builds
carry the same version hash of the simulator. `python tools/compare_builds.py`
compared every split of both rebuilds with the dataset, and the guard was run
on the Windows rebuild.

Guard. `python -m dwm.data.guard` was run again on the dataset at commit
`e44e426`. Its summary now holds a checksum of the stored arrays of each
split, the range of the track seeds, the takeover share per kind of driver
and, under `checked`, the commit, the platform and the time of the guard run.

Small run. `python tools/reproduce_small.py` compares its numbers with
`tools/reproduce_small.expected.json`, written on Linux. The tolerances are
0.01 dB for a baseline, 0.002 for a share and 0.01 m/s for a mean speed.

## Result

Port. Record `results/checks/port-parity-20261208T205359Z-9b6b248.json`, Node
24.14.1 on Windows, x64. The largest difference of any recorded number is
4.4e-16 in each of the three rollouts and in the probes, against a tolerance
of 1e-9. None of the 31 golden images differs in any pixel, against a limit of
2 images. The same tests pass in CI under Node 22 on Linux. No record of the
differences exists for that runtime.

Baselines. PSNR in dB, mean over the pairs whose two frames differ
(`psnr_mean_changed`), horizons in steps of 0.1 s.

| Split | Baseline | h=1 | h=2 | h=5 | h=10 | h=20 | h=50 |
|---|---|---|---|---|---|---|---|
| `val` | copy last frame | 30.17 | 26.46 | 23.54 | 22.98 | 22.15 | 21.84 |
| `val` | mean frame | 24.26 | 24.26 | 24.26 | 24.27 | 24.28 | 24.28 |
| `test_known` | copy last frame | 29.97 | 26.30 | 23.53 | 22.96 | 22.12 | 21.78 |
| `test_known` | mean frame | 24.26 | 24.26 | 24.27 | 24.27 | 24.27 | 24.26 |
| `test_novel` | copy last frame | 30.60 | 26.82 | 23.63 | 23.04 | 22.08 | 21.72 |
| `test_novel` | mean frame | 24.21 | 24.21 | 24.21 | 24.21 | 24.21 | 24.20 |
| `test_novel`, novel range | copy last frame | 30.90 | 27.08 | 23.56 | 22.61 | 21.82 | 21.35 |
| `test_novel`, novel range | mean frame | 23.88 | 23.88 | 23.88 | 23.88 | 23.87 | 23.88 |

Sources, in the order `val`, `test_known`, `test_novel`. The rows of the
novel range are `by_range` in the records of `test_novel`.

- `results/baselines/baseline-copy-last-frame-20261208T205938Z-e44e426.json`
- `results/baselines/baseline-copy-last-frame-20261208T205942Z-e44e426.json`
- `results/baselines/baseline-copy-last-frame-20261208T205956Z-e44e426.json`
- `results/baselines/baseline-mean-frame-20261208T210015Z-e44e426.json`
- `results/baselines/baseline-mean-frame-20261208T210036Z-e44e426.json`
- `results/baselines/baseline-mean-frame-20261208T210114Z-e44e426.json`

The copy-last-frame rows equal those of 0001. The mean frame is higher than
copy-last-frame from h=5 on in every row. Per kind of driver the crossing
lies elsewhere: in the `random` episodes of `val`, copy-last-frame is still
higher at h=10 (24.79 against 23.59) and lower at h=20 (23.22 against 23.61).

Rebuilds. The second build on Linux equals the dataset bit for bit in every
field of all four splits
(`results/checks/build-comparison-20261208T204950Z-e44e426.json`,
`...204954Z...`, `...205000Z...`, `...205011Z...`). The build on Windows
equals it in all flags, track seeds and kinds of drivers of all 2500 episodes
and differs in numbers and in single pixels:

| Split | Commands, largest difference | States | Curvature | Images that differ | Most pixels in one image | Largest step of a channel |
|---|---|---|---|---|---|---|
| `train` | 1.2e-7 | 2.4e-4 | 1.9e-9 | 225 of 402000 | 2 | 3 |
| `val` | 6.0e-8 | 2.4e-4 | 1.9e-9 | 12 of 20100 | 1 | 1 |
| `test_known` | 6.0e-8 | 1.2e-4 | 1.9e-9 | 18 of 20100 | 1 | 1 |
| `test_novel` | 6.0e-8 | 6.1e-5 | 3.7e-9 | 26 of 60300 | 2 | 1 |

Sources, in the order of the rows:
`results/checks/build-comparison-20261208T205136Z-e44e426.json`,
`...205144Z...`, `...205148Z...`, `...205200Z...`. The guard passes on the
Windows rebuild without a finding
(`data_cards/v1.rebuild-windows.summary.json`). Every number of that summary
equals the one of the dataset. Only the checksums and the origin of the build
differ.

Summary. `data_cards/v1.summary.json` now names `content_sha256` for every
split. The takeover share per kind of driver is 0 for `pursuit` and
`recovery` in every split and between 0.46 and 0.50 for `random`.

Small run. It agrees with the expected values on the Linux machine that
wrote them, on Windows 11 and on the Linux runner of the CI at commit
`e44e426`, which is a third machine.

## Assessment

Corrections to 0001.

1. The reading of the baseline was wrong. 0001 said that about 22 dB is what
   a prediction without any knowledge of the motion scores, and that a model
   has to score above about 23 dB at one second and beyond. A fixed image that
   ignores its input scores about 24.2 dB at every horizon on every split, and
   23.9 dB on the frames of the novel range. Copy-last-frame
   also falls further than 0001 said, to about 22 dB at two and five seconds.
   A world model is held to the higher of the two baselines at each horizon:
   copy-last-frame at one and two steps, the mean frame from five steps on.
   Beating copy-last-frame alone shows nothing about motion from half a
   second on.
2. Parity is shown under Node, not in a browser. 0001 and the README said
   that the browser port agrees with the reference. The tests run under Node
   on Windows and on Linux, both with the V8 engine. No test has run in the
   engine of a browser, and none on another processor architecture. Mathematical
   functions can differ between engines, which is the reason for the
   tolerance. The comparison in browsers belongs to the stage that builds the
   browser demonstration.
3. The parity tests could pass a wrong port. Several paths of the port were
   run by no golden file: the speed limits, the folding of the heading error,
   negative distances, the left side of the road and the fields of the
   observation. This was found by putting deliberate faults into a copy of
   the port. That check was done by hand and is not part of this repository.
   What it exposed is now asserted by the tests named in the setup.
4. The image tolerance was loose. Two faults in the formulas of the camera
   stayed below the limit of 6 pixels per image. Both now fail the limit on
   the number of images that differ at all.
5. Where the tolerances come from. The limits 1e-9 and 6 pixels were set
   before the port was written. The public history cannot show this: they
   first appear in the commit that adds the port (`361a62a`). The limit of
   1 % of the pixels was added while the port was written, and the limit of
   2 images after the review. Both were added with the measured differences
   known, and both make the test stricter.
6. Reproducibility was stated for more than had been rebuilt. 0001 rested on
   one split rebuilt on Linux and two on Windows. All four splits are now
   rebuilt on both. On Windows single images differ in up to 2 pixels and by
   up to 3 steps of a channel, not in one pixel by one step as 0001 said for
   the two splits it had.
7. The Windows builds of 0001 did not use the same Python version. They ran
   on Python 3.12.10, the dataset was built on 3.12.3. The numpy version is
   the same.
8. The checksums of 0001 did not identify the data. A manifest names the
   platform and the commit of its build, so its checksum differs between two
   builds with identical content. `content_sha256` in the summary is the
   checksum to compare a rebuild with. The three baseline records of 0001
   name the checksum of the summary file as it was at commit `a1f1c46`.
9. The viewing in 0001 is no evidence. It was an informal look at 21
   episodes. The tool and the selection are not in this repository, and the
   shares of takeover steps quoted there have no record. The takeover share
   per kind of driver is now in the summary.
10. 0001 called the stage complete "in the sense of its gate". The checks
    meant are these: both versions of the simulator agree within the stated
    tolerance, the guard passes on the dataset, the data card and the summary
    exist, and the baselines are measured. Whether the stage is closed is
    decided after this review.

Evaluations on test splits so far. Three runs on `test_known` and three on
`test_novel` exist, all of baselines that use no model: on each split the
copy-last-frame record of 0001 and the copy-last-frame and mean-frame
records listed above. `HYPOTHESES.md` lists them as known before
registration.

Not settled by a trial.

- The image size of 96 by 64 pixels and the 2000 training episodes are first
  choices. No trial has shown that they are enough. That trial needs a model
  and is the first step of the next stage. If either value changes, the
  dataset is built again as a new version.
- Three earlier attempts left no record. A first build of `test_novel` with
  100 episodes on 20 tracks had too few frames in the novel range, and the
  split was enlarged before dataset v1 was built (commit `ec7a027`). The
  first golden rollouts used random commands only and spent most of their
  steps beside the road. The first golden track of the novel range contained
  no point without a foot point, so the port was not tested there.

Open points.

- The cause of the differences between Windows and Linux is not shown. The
  data card names the mathematical functions of the operating system. Whether
  the result also depends on the processor is not tested: each platform was
  run on one processor, and the CI runner only repeated the small run within
  its tolerance.
- A frame counts as novel by the curvature of the track under the vehicle.
  The camera looks ahead, so a frame before a tight bend counts as known
  while it shows the bend, and a frame leaving it counts as novel. The
  vehicle can also turn far tighter than any bend of the novel range: the
  constants in `src/dwm/sim/config.py` allow a turning radius of about 5 m,
  and the `random` driver steers freely in `train`. What is novel is the
  shape of the road, not necessarily the motion of the image. A measurement
  on the novel range has to take this into account.
- `psnr_mean_changed` leaves out the pairs in which copy-last-frame is
  perfect. A model is scored on the same pairs, so the comparison is fair in
  the pairs it uses, and slightly favours a model overall.
- The differences between splits in 0001 were given without uncertainty. No
  uncertainty has been computed. They are not claims about the splits.

What follows. The next stage begins with the trial of image size and data
amount. A result of a model is reported next to both baselines on the same
split, the same range and the same pairs.
