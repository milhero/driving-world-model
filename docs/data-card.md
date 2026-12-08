# Data card: driving dataset v1

## Origin

All data comes from the simulator in this repository (`src/dwm/sim`). There
are no recordings of real vehicles and no data from third parties.

## How it is made

`python -m dwm.data.build --split <name> --out <dir>` builds one split. An
episode is fully determined by three things: the code, identified by the
version hash in the manifest, the plan of the episode (`splits.episode_plan`:
track seed, kind of driver, seed of the random streams) and the constants in
`src/dwm/data/splits.py` and `src/dwm/sim/config.py`. A rebuild from the same
code on the same kind of machine gives the same data bit for bit. On another
operating system the numbers can differ in their last digit, see the known
limits.

One episode holds, per step, the driver view, the command that was applied,
the true state of the vehicle relative to the track and the curvature of the
centre line at its position. The fields and their shapes are listed at the
top of `src/dwm/data/build.py`.

An episode is reproduced exactly by driving its plan again. Commands are
stored as applied. The start is stored with 32-bit numbers, so replaying the
stored commands from the stored start gives the episode closely, not bit for
bit. A replay can only begin at the first step: `World.reset` sets the
steering angle to zero, so a state from the middle of an episode cannot be
restored through it.

The manifest names, for every shard, the commit of the code that built it,
whether the package had uncommitted changes, and the platform and Python
version of the build.

## Splits and their purpose

The splits are separated by track seed. No track appears in two splits.

| Split | Purpose | Tracks |
|---|---|---|
| `train` | Training. | Tightest curve radius in the known range. |
| `val` | Choosing settings. | Other seeds, known range. |
| `test_known` | Final measurements on new tracks with known properties. | Other seeds, known range. |
| `test_novel` | Final measurements on a property never seen in training. | Tightest curve radius below the known range. |

The test splits are never used to choose settings. Every evaluation on a test
split is written as a run record under `results/`.

### What is novel in `test_novel`

A track of the novel range is tight only in places. Most frames of
`test_novel` lie on stretches that could also occur on a track of the known
range. The field `curvature` says for every frame how tight the track is at
that point. A frame counts as lying in the novel range when the radius there
is below the lower bound of the known range (`KNOWN_RMIN` in
`src/dwm/data/splits.py`). The guard reports the share of such frames and the
number of episodes that contain any (`novel_range_frame_share`,
`episodes_in_novel_range`), and it rejects a dataset in which another split
contains such a frame. A statement about the novel property has to be
measured on these frames, not on the split as a whole. The baseline reports
its line for them separately (`by_range` in its run record). `test_novel` has
more episodes than `test_known` for this reason.

Tracks of the novel range also differ in two further ways: they are shorter
on average, and they are driven more slowly (`track_length_mean` and
`speed_mean` in the summary). A difference between the two test splits
measured over all frames mixes all of these effects.

## Kinds of drivers

The data-collection drivers read the true state of the simulator. They are
not the driver that is judged later.

- `pursuit`: a controller that holds the lane and picks its speed from the
  curvature ahead. Each such driver has its own top speed and its own limit
  for curves, and slowly wandering noise on steering, pace and lane position.
- `random`: commands drawn independently of the state and held for a short
  while. This is the part of the data in which the command does not follow
  from what the camera sees.
- `recovery`: a start beside the lane or at an angle to it, then the pursuit
  driver.

Every split holds the kinds in the shares of `DRIVER_MIX`
(`src/dwm/data/splits.py`), exactly as far as whole numbers allow. The order
of the kinds within a split is random and fixed.

Takeover: when a driver takes the vehicle far beyond the road edge, a pursuit
driver without noise drives it back to the lane. Where the vehicle is so far
away that the track is unknown, the takeover first heads at a low speed for
the lane centre at the last known position along the track. These steps are
marked in the field `takeover`. No episode contains a jump of the vehicle.

## Checks

`python -m dwm.data.guard --data <dir>` checks a built dataset. It drives
every episode again from its plan, without the camera, and compares commands,
states, flags and curvature with the stored ones. It renders the first and
the last image of every episode again. It also checks the separation of the
splits by track seed, the radius range of every track, the kinds of drivers
against the plan, checksums of files and of their content, completeness,
value ranges, shapes, types and the constants in the manifest, and that every
shard was built from committed code. The checks are listed at the top of
`src/dwm/data/guard.py`.

What the guard does not do: it does not render the images between the first
and the last one of an episode again. These are covered by the checksums in
the manifest. Building a split a second time on the same kind of machine
and comparing the content checksums checks all of them. `python
tools/compare_builds.py` makes this comparison field by field and writes a
run record of kind `build-comparison`; the comparisons that were made are
under `results/checks/`.

A dataset is used only after the guard has passed. The baseline command
refuses data whose manifest is not named in the summary of a guard run that
passed.

The summary identifies a split in two ways. `manifest_sha256` is the checksum
of its manifest file, which also names where and from which commit the split
was built. `content_sha256` covers the stored arrays only and is the same for
every build with the same content. Under `checked` the summary names the
commit, the platform and the time of the guard run.

## Numbers

This card carries no numbers by hand. Episodes, frames, the share of each
kind of driver, the share of frames beside the road, the share of takeover
steps overall and per kind of driver, the share of frames in the novel range,
the range of the tightest radius, the lengths of the tracks, the range of the
track seeds, the checksums of the manifests and of the content and the
commits, platforms and versions of the build are in
`data_cards/v1.summary.json`, which the guard writes for the built dataset.

The dataset that results refer to was built on Linux. A rebuild on Windows
has other checksums, see the known limits. The guard summary of that rebuild
is `data_cards/v1.rebuild-windows.summary.json`, for readers who rebuild on
Windows and want to compare.

## Known limits

- The scene is sparse: sky, grass, road and lane markings. There is no
  traffic, there are no objects beside the road and no changes of light.
- The vehicle is a kinematic model. It does not slide, and nothing happens to
  it when it leaves the road.
- Where the vehicle is so far from the road that the track is unknown, the
  fields `s`, `d` and `heading_error` hold their last known values, and
  `curvature` belongs to that last known position. The field `valid` marks
  these frames.
- The lateral offset `d` is the distance to the centre line within 14 m of
  it. Farther out, where two parts of the track are about equally near, `d`
  can exceed the shortest distance by up to one cell of the lookup grid
  (`index_cell` in `src/dwm/sim/config.py`).
- A vehicle that stands produces pairs of equal frames. The baselines report
  their share and a mean without them.
- The image size and the number of episodes are first choices. Whether they
  are enough is tried when the first model is trained. A change of either
  gives a new dataset version, not a change of this one.
- Takeover steps come from a controller without noise and are a large part
  of the `random` episodes.
- Checksums hold per platform. The manifest carries one checksum of each
  file and one of its uncompressed content, and it names the platform of
  every shard and the numpy version of the build. Mathematical functions of
  different operating systems differ in the last bit of some results. A
  build on Windows therefore differs from a build on Linux in the last digit
  of some stored numbers and in single pixels of a few images, while all
  flags, track seeds and kinds of drivers are the same. The guard compares
  with tolerances for this reason. The measured differences are in the run
  records under `results/checks/` and are read in the log entries
  `docs/log/0001-stage-1-world.md` and `docs/log/0002-stage-1-review.md`.

## License

CC BY 4.0, see `LICENSE-docs`.
