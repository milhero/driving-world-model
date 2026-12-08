from tools import reproduce_small


def test_small_run_goes_through(shrunk_constants, tmp_path, capsys):
    assert reproduce_small.main(["--episodes", "2", "--out", str(tmp_path / "data")]) == 0
    out = capsys.readouterr().out
    assert "guard passed" in out and "val h=1: PSNR" in out and "val h=10: PSNR" in out
    assert (tmp_path / "data" / "test_novel" / "manifest.json").exists()


def test_small_run_fails_when_the_guard_finds_something(shrunk_constants, monkeypatch, capsys):
    real = reproduce_small.run_guard

    def spoiled(data_dir, allow_partial=False):
        (data_dir / "val" / "shard-00000.npz").unlink()
        return real(data_dir, allow_partial=allow_partial)

    monkeypatch.setattr(reproduce_small, "run_guard", spoiled)
    assert reproduce_small.main(["--episodes", "2"]) == 1
    assert "G4" in capsys.readouterr().out
