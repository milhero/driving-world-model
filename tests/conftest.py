import json
import os
import shutil

# Tests never touch a GPU, not even through a test that starts a real training. Set
# before anything can import torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dwm.data import build, splits  # noqa: E402


def shrink_dataset(patch: pytest.MonkeyPatch) -> None:
    """Makes every part of the dataset tiny: 2 tracks, 4 episodes of 12 steps, 2 per shard.

    A build then also claims to come from a clean commit, whatever state the
    working tree of the person running the tests is in.
    """
    patch.setattr(build, "source_state", lambda: {"commit": "c" * 40, "dirty": False})
    patch.setattr(splits, "SHARD_EPISODES", 2)
    patch.setattr(splits, "EPISODE_STEPS", 12)
    for name in list(splits.SPLITS):
        patch.setitem(splits.SPLITS, name, splits.SPLITS[name]._replace(n_tracks=2, n_episodes=4))


def rewrite_shard(data, split, shard, change) -> None:
    """Changes the arrays of one shard and keeps the manifest consistent with the new file."""
    path = data / split / shard
    with np.load(path) as z:
        arrays = {name: z[name] for name in z.files}
    change(arrays)
    build._write_npz(path, arrays)
    manifest_path = data / split / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["shards"]:
        if entry["name"] == shard:
            entry["sha256"] = build.file_sha256(path)
            entry["content_sha256"] = build.content_sha256(arrays)
    manifest_path.write_text(json.dumps(manifest))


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
