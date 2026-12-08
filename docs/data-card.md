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
code gives the same data.

One episode holds, per step, the driver view, the command that was applied
and the true state of the vehicle relative to the track. The fields and their
shapes are listed at the top of `src/dwm/data/build.py`. Commands are stored
as applied, so replaying them in the simulator from the same start gives the
same episode.

## Splits and their purpose

The splits are separated by track seed. No track appears in two splits.

| Split | Purpose | Tracks |
|---|---|---|
| `train` | Training. | Tightest curve radius in the known range. |
| `val` | Choosing settings. | Other seeds, known range. |
| `test_known` | Final measurements on new tracks with known properties. | Other seeds, known range. |
| `test_novel` | Final measurements on a property never seen in training. | Tightest curve radius below the known range. |

The test splits are never used to choose settings. Every evaluation on a test
split is logged.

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

Takeover: when a driver takes the vehicle far beyond the road edge, a pursuit
driver without noise drives it back to the lane. These steps are marked in
the field `takeover`. No episode contains a jump of the vehicle.

## Checks

`python -m dwm.data.guard --data <dir>` checks a built dataset: separation of
the splits by track seed, the radius range of every track, checksums,
completeness, value ranges, shapes and types. The checks are listed at the
top of `src/dwm/data/guard.py`. A dataset is used only after the guard has
passed.

## Numbers

This card carries no numbers by hand. Episodes, frames, the share of each
kind of driver, the share of frames beside the road, the share of takeover
steps, the range of the tightest radius and the checksums of the manifests
are in `data_cards/v1.summary.json`, which the guard writes for the built
dataset.

## Known limits

- The scene is sparse: sky, grass, road and lane markings. There is no
  traffic, there are no objects beside the road and no changes of light.
- The vehicle is a kinematic model. It does not slide, and nothing happens to
  it when it leaves the road.
- Where the vehicle is so far from the road that the track is unknown, the
  fields `s`, `d` and `heading_error` hold their last known values. The field
  `valid` marks these frames.
- Takeover steps come from a controller without noise and are a large part
  of the `random` episodes.
- File checksums hold per platform. They depend on the compression library
  and on the last bit of floating point results. The manifest also carries a
  checksum over the uncompressed content of each shard, and it names the
  platform and the numpy version of the build.

## License

CC BY 4.0, see `LICENSE-docs`.
