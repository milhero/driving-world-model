from dwm.data import build
from tools import reproduce_small


def test_small_run_goes_through(shrunk_constants, tmp_path, capsys):
    assert reproduce_small.main(["--episodes", "2", "--out", str(tmp_path / "data")]) == 0
    out = capsys.readouterr().out
    assert "guard passed" in out and "val h=1: PSNR" in out and "val h=10: PSNR" in out
    assert "changed pairs" in out
    assert (tmp_path / "data" / "test_novel" / "manifest.json").exists()


def test_small_run_goes_through_on_uncommitted_code(shrunk_constants, monkeypatch, capsys):
    monkeypatch.setattr(build, "source_state", lambda: {"commit": "c" * 40, "dirty": True})
    assert reproduce_small.main(["--episodes", "2"]) == 0
    out = capsys.readouterr().out
    assert "note: G10" in out and "clean commit" in out and "guard passed" in out


def test_small_run_fails_when_the_guard_finds_something(shrunk_constants, monkeypatch, capsys):
    real = reproduce_small.run_guard

    def spoiled(data_dir, **allowed):
        (data_dir / "val" / "shard-00000.npz").unlink()
        return real(data_dir, **allowed)

    monkeypatch.setattr(reproduce_small, "run_guard", spoiled)
    assert reproduce_small.main(["--episodes", "2"]) == 1
    assert "G4" in capsys.readouterr().out
