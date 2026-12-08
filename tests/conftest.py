import shutil

import pytest

from dwm.data import build, splits


def shrink_dataset(patch: pytest.MonkeyPatch) -> None:
    """Makes every part of the dataset tiny: 2 tracks, 4 episodes of 12 steps, 2 per shard."""
    patch.setattr(splits, "SHARD_EPISODES", 2)
    patch.setattr(splits, "EPISODE_STEPS", 12)
    for name in list(splits.SPLITS):
        patch.setitem(splits.SPLITS, name, splits.SPLITS[name]._replace(n_tracks=2, n_episodes=4))


@pytest.fixture(scope="session")
def _tiny_dataset_master(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny-dataset")
    with pytest.MonkeyPatch.context() as patch:
        shrink_dataset(patch)
        for name in splits.SPLITS:
            build.build_split(name, out)
    return out


@pytest.fixture
def shrunk_constants(monkeypatch):
    """The dataset constants made tiny for one test."""
    shrink_dataset(monkeypatch)


@pytest.fixture
def tiny_dataset(_tiny_dataset_master, tmp_path, shrunk_constants):
    """A complete tiny dataset in a folder of its own, with the constants shrunk to match."""
    out = tmp_path / "data"
    shutil.copytree(_tiny_dataset_master, out)
    return out
