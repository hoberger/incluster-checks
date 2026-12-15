"""Tests for process_limits.py - GOMAXPROCS for oc and worker sizing from the cgroup PID limit."""

import logging
import os
import subprocess

import pytest

from in_cluster_checks.core import process_limits
from in_cluster_checks.core.process_limits import limit_go_threads, workers_for_pid_limit


@pytest.fixture
def cgroup(tmp_path, monkeypatch):
    """Fake cgroup v2 directory on an 80-CPU host: returns a function that writes pids.max/pids.current."""
    monkeypatch.setattr(process_limits, "CGROUP_DIR", tmp_path)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(80)))
    monkeypatch.delenv("GOMAXPROCS", raising=False)

    def write(pids_max, pids_current):
        (tmp_path / "pids.max").write_text(f"{pids_max}\n")
        (tmp_path / "pids.current").write_text(f"{pids_current}\n")

    return write


class TestLimitGoThreads:
    def test_sets_4_and_removes_it(self, cgroup):
        with limit_go_threads():
            assert os.environ["GOMAXPROCS"] == "4"
        assert "GOMAXPROCS" not in os.environ

    def test_never_more_than_the_cpus(self, cgroup, monkeypatch):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1})
        with limit_go_threads():
            assert os.environ["GOMAXPROCS"] == "2"

    def test_without_sched_getaffinity(self, cgroup, monkeypatch):
        monkeypatch.delattr(os, "sched_getaffinity")
        monkeypatch.setattr(os, "cpu_count", lambda: 1)
        with limit_go_threads():
            assert os.environ["GOMAXPROCS"] == "1"

    def test_removes_it_on_error(self, cgroup):
        with pytest.raises(KeyboardInterrupt):
            with limit_go_threads():
                raise KeyboardInterrupt
        assert "GOMAXPROCS" not in os.environ

    def test_keeps_value_set_by_caller(self, cgroup, monkeypatch):
        monkeypatch.setenv("GOMAXPROCS", "16")
        with limit_go_threads():
            assert os.environ["GOMAXPROCS"] == "16"
        assert os.environ["GOMAXPROCS"] == "16"

    def test_value_reaches_child_processes(self, cgroup):
        with limit_go_threads():
            out = subprocess.run(["sh", "-c", "echo $GOMAXPROCS"], capture_output=True, text=True, check=True)
        assert out.stdout.strip() == "4"


class TestWorkersForPidLimit:
    @pytest.fixture(autouse=True)
    def gomaxprocs_4(self, cgroup, monkeypatch):
        monkeypatch.setenv("GOMAXPROCS", "4")  # as inside limit_go_threads(); 4 + 7 = 11 PIDs per worker

    def test_no_pid_files_keeps_max_workers(self):
        assert workers_for_pid_limit(50) == 50

    def test_no_limit_keeps_max_workers(self, cgroup):
        cgroup("max", 10)
        assert workers_for_pid_limit(50) == 50

    def test_enough_pids_keeps_max_workers(self, cgroup):
        cgroup(2048, 48)  # int(2000 * 0.8) // 11 = 145
        assert workers_for_pid_limit(50) == 50

    def test_lowers_workers_to_fit(self, cgroup, caplog):
        cgroup(400, 100)  # int(300 * 0.8) // 11 = 21
        with caplog.at_level(logging.WARNING):
            assert workers_for_pid_limit(50) == 21
        assert "Running 21 parallel workers instead of 50" in caplog.text

    def test_uses_gomaxprocs_from_environment(self, cgroup, monkeypatch):
        monkeypatch.setenv("GOMAXPROCS", "16")
        cgroup(400, 100)  # 240 // (16 + 7) = 10
        assert workers_for_pid_limit(50) == 10

    @pytest.mark.parametrize("value", ["off", "0", "-1", ""])
    def test_invalid_gomaxprocs_counts_all_cpus(self, cgroup, monkeypatch, value):
        monkeypatch.setenv("GOMAXPROCS", value)
        cgroup(400, 100)  # Go ignores the value and uses 80 CPUs: 240 // 87 = 2
        assert workers_for_pid_limit(50) == 2

    def test_exactly_one_worker(self, cgroup):
        cgroup(100, 86)  # int(14 * 0.8) // 11 = 1
        assert workers_for_pid_limit(50) == 1

    @pytest.mark.parametrize("pids_max, pids_current, free", [(100, 90, 10), (1, 1, 0), (100, 120, 0)])
    def test_raises_when_no_worker_fits(self, cgroup, pids_max, pids_current, free):
        cgroup(pids_max, pids_current)
        with pytest.raises(RuntimeError) as error:
            workers_for_pid_limit(50)
        assert str(error.value) == (
            f"Not enough free processes to run: {free} of {pids_max} are free (cgroup pids.max), "
            "and one worker needs about 11."
        )

    def test_max_workers_below_one_is_one(self, cgroup):
        cgroup(2048, 48)
        assert workers_for_pid_limit(0) == 1
