import pytest

from dwm.data import guard


@pytest.fixture
def guard_summary(tiny_dataset, tmp_path):
    """The summary of a guard run that passed on the tiny dataset."""
    path = tmp_path / "cards" / "summary.json"
    assert guard.main(["--data", str(tiny_dataset), "--summary", str(path)]) == 0
    return path
