import re
import time

import pytest

from dwm.learn import gpu
from dwm.learn.gpu import GpuBusyError, GpuReading

NOW = 1_000_000.0
IDLE = GpuReading(memory_used_mib=153.0, utilization_pct=0.0, processes=())


def reasons(reading=IDLE, processes=(), patterns=(), deadline=NOW + 3600, **kw):
    listed = None if processes is None else list(processes)
    return gpu.reasons_not_to_start(
        reading, listed, list(patterns), own_pid=42, deadline=deadline, now=NOW, **kw
    )


def test_reading_of_nvidia_smi():
    reading = gpu.parse_nvidia_smi("276, 12288, 3\n", "10568, /usr/bin/python3, [N/A]\n")
    assert reading == GpuReading(276.0, 3.0, ((10568, "/usr/bin/python3"),))
    assert gpu.parse_nvidia_smi("153, 12288, 0\n", "") == IDLE


def test_an_idle_gpu_may_be_used():
    assert reasons() == []


def test_another_process_on_the_gpu_blocks_the_start():
    busy = GpuReading(276.0, 0.0, ((10568, "python3"),))
    (why,) = reasons(busy)
    assert "10568" in why


def test_the_own_process_on_the_gpu_does_not_block():
    assert reasons(GpuReading(276.0, 0.0, ((42, "python3"),))) == []


def test_memory_in_use_blocks_the_start_even_without_a_listed_process():
    (why,) = reasons(GpuReading(9000.0, 0.0, ()))
    assert "9000" in why
    assert reasons(GpuReading(9000.0, 0.0, ()), idle_memory_mib=10_000) == []


def test_a_busy_gpu_blocks_the_start():
    (why,) = reasons(GpuReading(200.0, 85.0, ()))
    assert "85" in why


def test_a_gpu_that_cannot_be_read_blocks_the_start():
    (why,) = reasons(None)
    assert "nvidia-smi" in why


def test_a_process_named_in_the_local_list_blocks_the_start():
    processes = [(7, "python other_project/train_big.py --x"), (42, "python train_big.py")]
    patterns = [re.compile(r"train_big\.py")]
    (why,) = reasons(processes=processes, patterns=patterns)
    assert "7" in why and "train_big.py" in why


@pytest.mark.parametrize("left", [0, 599, -10])
def test_a_deadline_too_close_blocks_the_start(left):
    (why,) = reasons(deadline=NOW + left, min_seconds=600)
    assert "deadline" in why


def test_all_reasons_are_named_together():
    busy = GpuReading(9000.0, 90.0, ((5, "x"),))
    assert len(reasons(busy, deadline=NOW)) == 4


def test_a_process_list_that_cannot_be_read_blocks_when_patterns_are_set():
    (why,) = reasons(processes=None, patterns=[re.compile("train_big")])
    assert "process list" in why
    assert reasons(processes=None, patterns=[]) == []


def test_the_threshold_of_an_idle_card_can_be_set_on_the_machine(tmp_path, monkeypatch):
    monkeypatch.setenv("DWM_GPU_IDLE_MEMORY_MIB", "400")
    with pytest.raises(GpuBusyError, match="500"):
        with fake_claim(tmp_path, reading=GpuReading(500.0, 0.0, ())):
            pass
    monkeypatch.delenv("DWM_GPU_IDLE_MEMORY_MIB")
    with fake_claim(tmp_path, reading=GpuReading(500.0, 0.0, ())):
        pass


def test_the_local_list_of_patterns(tmp_path):
    path = tmp_path / "gpu-blockers"
    assert gpu.read_patterns(path) == []  # no file, no patterns
    path.write_text("# other trainings on this machine\n\ntrain_big\\.py\n  lab_run  \n")
    assert [p.pattern for p in gpu.read_patterns(path)] == [r"train_big\.py", "lab_run"]
    path.write_text("train_(\n")
    with pytest.raises(ValueError, match="gpu-blockers"):
        gpu.read_patterns(path)


def test_process_list_parsing():
    text = "    1 /sbin/init\n  415 python  x.py --a b\n\n"
    assert gpu.parse_process_list(text) == [(1, "/sbin/init"), (415, "python  x.py --a b")]


def fake_claim(tmp_path, reading=IDLE, deadline=NOW + 3600):
    return gpu.claim(
        deadline,
        lock_path=tmp_path / "gpu.lock",
        patterns_path=tmp_path / "none",
        reader=lambda: reading,
        lister=lambda: [],
        now=lambda: NOW,
    )


def test_two_trainings_of_this_project_never_share_the_gpu(tmp_path):
    with fake_claim(tmp_path):
        with pytest.raises(GpuBusyError, match="lock"):
            with fake_claim(tmp_path):
                pass
    with fake_claim(tmp_path):  # free again
        pass


def test_a_refused_claim_names_its_reasons_and_holds_nothing(tmp_path):
    with pytest.raises(GpuBusyError, match="9000"):
        with fake_claim(tmp_path, reading=GpuReading(9000.0, 0.0, ())):
            pass
    with fake_claim(tmp_path):
        pass


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gpu, "read_nvidia_smi", lambda: IDLE)
    monkeypatch.setattr(gpu, "process_list", lambda: [])
    monkeypatch.setattr(gpu, "DEFAULT_LOCK", tmp_path / "gpu.lock")
    monkeypatch.setattr(gpu, "DEFAULT_PATTERNS", tmp_path / "none")
    later = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(time.time() + 7200))
    assert gpu.main(["--until", later]) == 0
    assert "free" in capsys.readouterr().out
    monkeypatch.setattr(gpu, "read_nvidia_smi", lambda: GpuReading(9000.0, 0.0, ()))
    assert gpu.main(["--until", later]) == 1
    assert "9000" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        gpu.main(["--until", "2026-12-10T23:00"])  # a time without a zone is ambiguous
