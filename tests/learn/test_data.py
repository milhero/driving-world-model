import json
import shutil

import numpy as np
import pytest

from dwm.data import build
from dwm.learn import data
from dwm.learn.data import ClosedSplitError, load_split


def _shard_arrays(folder, split):
    """All arrays of a part, shard after shard, read without the loader."""
    _, manifest = build.open_split(folder, split)
    parts = []
    for entry in manifest["shards"]:
        with np.load(folder / split / entry["name"]) as z:
            parts.append({name: z[name] for name in z.files})
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}


def test_only_train_and_val_are_open():
    # Stages 2 and 3 measure on train and val. The test parts open only after the
    # hypotheses are registered, and then through a logged path of their own.
    assert data.OPEN_SPLITS == ("train", "val")


@pytest.mark.parametrize("split", ["test_known", "test_novel"])
def test_a_test_part_is_refused_before_any_file_is_touched(
    split, tiny_dataset, guard_summary, monkeypatch
):
    touched = []
    monkeypatch.setattr(build, "open_split", lambda *a, **k: touched.append(a))
    monkeypatch.setattr(np, "load", lambda *a, **k: touched.append(a))
    with pytest.raises(ClosedSplitError):
        load_split(tiny_dataset, split, guard_summary)
    assert touched == []


def test_an_unknown_part_is_refused(tiny_dataset, guard_summary):
    with pytest.raises(ClosedSplitError):
        load_split(tiny_dataset, "everything", guard_summary)


def test_the_test_parts_are_never_read(tiny_dataset, guard_summary):
    # With the test parts gone, train and val load as before.
    for split in ("test_known", "test_novel"):
        shutil.rmtree(tiny_dataset / split)
    for split in data.OPEN_SPLITS:
        assert load_split(tiny_dataset, split, guard_summary).n_episodes == 4


def test_a_part_holds_every_episode_with_all_fields(tiny_dataset, guard_summary):
    part = load_split(tiny_dataset, "train", guard_summary)
    raw = _shard_arrays(tiny_dataset, "train")
    assert part.split == "train" and part.n_episodes == 4 and part.n_frames == 13
    for name in ("images", "actions", "states", "valid", "takeover", "curvature"):
        assert np.array_equal(getattr(part, name), raw[name]), name
    assert part.images.dtype == np.uint8 and part.images.shape == (4, 13, 64, 96, 3)
    assert list(part.driver_kind) == [str(k) for k in raw["driver_kind"]]
    manifest = tiny_dataset / "train" / build.MANIFEST
    assert part.manifest_sha256 == build.file_sha256(manifest)


def test_a_prefix_of_episodes_reads_only_its_shards(tiny_dataset, guard_summary, monkeypatch):
    opened = []
    real_load = np.load

    def spy(path, *args, **kwargs):
        opened.append(str(path))
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", spy)
    part = load_split(tiny_dataset, "val", guard_summary, episodes=2)
    assert part.n_episodes == 2 and len(opened) == 1  # two episodes per shard
    raw = _shard_arrays(tiny_dataset, "val")
    assert np.array_equal(part.images, raw["images"][:2])
    # a prefix that ends inside a shard takes only the episodes it needs from there
    three = load_split(tiny_dataset, "val", guard_summary, episodes=3)
    assert three.n_episodes == 3 and len(three.driver_kind) == 3 and len(three.track_seed) == 3
    for name in ("images", "actions", "states", "valid"):
        assert np.array_equal(getattr(three, name), raw[name][:3]), name
    with pytest.raises(ValueError):
        load_split(tiny_dataset, "val", guard_summary, episodes=5)


def test_data_the_guard_has_not_passed_is_refused(tiny_dataset, guard_summary):
    failed = json.loads(guard_summary.read_text())
    failed["ok"] = False
    guard_summary.write_text(json.dumps(failed))
    with pytest.raises(build.DatasetError, match="guard"):
        load_split(tiny_dataset, "train", guard_summary)


def test_data_other_than_the_summary_describes_is_refused(tiny_dataset, guard_summary):
    other = json.loads(guard_summary.read_text())
    other["splits"]["val"]["manifest_sha256"] = "0" * 64
    guard_summary.write_text(json.dumps(other))
    with pytest.raises(build.DatasetError, match="describes"):
        load_split(tiny_dataset, "val", guard_summary)


def test_a_changed_shard_is_refused(tiny_dataset, guard_summary):
    shard = tiny_dataset / "train" / "shard-00001.npz"
    shard.write_bytes(shard.read_bytes()[:-10] + b"0123456789")
    with pytest.raises(build.DatasetError):
        load_split(tiny_dataset, "train", guard_summary)


@pytest.fixture
def train_part(tiny_dataset, guard_summary):
    return load_split(tiny_dataset, "train", guard_summary)


def test_a_window_never_crosses_the_end_of_an_episode(train_part):
    length = 5
    for step in range(40):
        clip = train_part.sample(data.batch_rng(7, step), batch=6, length=length)
        assert clip.images.shape == (6, length, 64, 96, 3)
        assert clip.actions.shape == (6, length - 1, 2)
        assert clip.states.shape == (6, length, 6) and clip.valid.shape == (6, length)
        for i, (episode, start) in enumerate(zip(clip.episode, clip.start, strict=True)):
            assert 0 <= start and start + length <= train_part.n_frames
            frames = slice(start, start + length)
            assert np.array_equal(clip.images[i], train_part.images[episode, frames])
            assert np.array_equal(clip.states[i], train_part.states[episode, frames])
            assert np.array_equal(clip.valid[i], train_part.valid[episode, frames])
            # actions[i, k] is the command that leads from frame k to frame k + 1
            commands = slice(start, start + length - 1)
            assert np.array_equal(clip.actions[i], train_part.actions[episode, commands])


def test_windows_reach_both_ends_of_an_episode(train_part):
    length = 5
    starts = np.concatenate(
        [train_part.sample(data.batch_rng(1, s), batch=8, length=length).start for s in range(60)]
    )
    episodes = np.concatenate(
        [train_part.sample(data.batch_rng(1, s), batch=8, length=length).episode for s in range(60)]
    )
    assert starts.min() == 0 and starts.max() == train_part.n_frames - length
    assert set(episodes.tolist()) == set(range(train_part.n_episodes))


def test_a_window_may_span_a_whole_episode(train_part):
    clip = train_part.sample(data.batch_rng(0, 0), batch=3, length=train_part.n_frames)
    assert (clip.start == 0).all()
    assert clip.actions.shape == (3, train_part.n_frames - 1, 2)


@pytest.mark.parametrize("length", [0, 1, 14])
def test_a_window_needs_two_frames_within_one_episode(train_part, length):
    with pytest.raises(ValueError):
        train_part.sample(data.batch_rng(0, 0), batch=2, length=length)


def test_the_batch_of_a_step_depends_only_on_seed_and_step(train_part):
    a = train_part.sample(data.batch_rng(3, 10), batch=4, length=4)
    b = train_part.sample(data.batch_rng(3, 10), batch=4, length=4)
    c = train_part.sample(data.batch_rng(3, 11), batch=4, length=4)
    d = train_part.sample(data.batch_rng(4, 10), batch=4, length=4)
    assert np.array_equal(a.episode, b.episode) and np.array_equal(a.start, b.start)
    assert np.array_equal(a.images, b.images)
    pairs = [(x.episode.tolist(), x.start.tolist()) for x in (a, c, d)]
    assert len({str(p) for p in pairs}) == 3


def test_the_batch_stream_has_a_purpose_of_its_own():
    # Every random stream of the project is default_rng([seed, n, purpose]); the
    # purposes 0 to 2 belong to the dataset (dwm.data.splits).
    assert data.PURPOSE_BATCH not in (0, 1, 2)
    expected = np.random.default_rng([5, 9, data.PURPOSE_BATCH]).integers(0, 1 << 30, 4)
    assert np.array_equal(data.batch_rng(5, 9).integers(0, 1 << 30, 4), expected)
