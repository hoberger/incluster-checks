"""Tests for ParallelRunner."""

import threading
import time
from unittest.mock import Mock, patch

import pytest

from in_cluster_checks import global_config
from in_cluster_checks.core.parallel_runner import ParallelRunner


class TestParallelRunner:
    """Test ParallelRunner functionality."""

    def test_run_in_parallel(self):
        """Test running validators in parallel."""
        # Create mock validators with actual name attribute
        results = []

        def mock_target_func(validator, results_list):
            """Mock function that records execution."""
            time.sleep(0.01)  # Simulate work
            results_list.append(validator.validator_name)

        validators = []
        for i in range(3):
            v = Mock()
            v.validator_name = f"validator{i}"
            validators.append(v)

        ParallelRunner.run_in_parallel(
            validators,
            mock_target_func,
            results
        )

        # All validators should have run
        assert len(results) == 3
        assert "validator0" in results
        assert "validator1" in results
        assert "validator2" in results

    def test_run_in_parallel_with_kwargs(self):
        """Test running validators with keyword arguments."""
        results = {}

        def mock_target_func(validator, results_dict, extra_param=None):
            """Mock function with kwargs."""
            results_dict[validator.validator_name] = extra_param

        validators = []
        for i in range(2):
            v = Mock()
            v.validator_name = f"validator{i}"
            validators.append(v)

        ParallelRunner.run_in_parallel(
            validators,
            mock_target_func,
            results,
            extra_param="test_value"
        )

        assert len(results) == 2
        assert results["validator0"] == "test_value"
        assert results["validator1"] == "test_value"

    def test_run_in_parallel_empty_list(self):
        """Test running with empty validator list."""
        results = []

        def mock_target_func(validator, results_list):
            results_list.append(validator.name)

        # Should not raise exception
        ParallelRunner.run_in_parallel([], mock_target_func, results)

        assert len(results) == 0

    def test_run_data_collectors_in_parallel(self):
        """Test running data collectors in parallel."""
        # Create mock collectors
        collectors = []
        for i in range(3):
            collector = Mock()
            collector.get_host_name.return_value = f"host{i}"
            collector.collect_data.return_value = {"data": f"value{i}"}
            collector.get_bash_cmd_lines.return_value = [f"cmd{i}"]
            collector.get_rule_log.return_value = [f"log{i}"]
            collectors.append(collector)

        results_dict = {}

        ParallelRunner.run_data_collectors_in_parallel(
            collectors,
            results_dict
        )

        # All collectors should have run
        assert len(results_dict) == 3
        assert results_dict["host0"]["data"] == {"data": "value0"}
        assert results_dict["host0"]["bash_cmd_lines"] == ["cmd0"]
        assert results_dict["host0"]["rule_log"] == ["log0"]
        assert results_dict["host0"]["exception"] is None

    def test_run_data_collectors_with_exception(self):
        """Test data collector exception handling."""
        # Create collector that raises exception
        collector = Mock()
        collector.get_host_name.return_value = "host1"
        collector.collect_data.side_effect = Exception("Collection failed")
        collector.get_bash_cmd_lines.return_value = []
        collector.get_rule_log.return_value = []
        collector.format_exception_for_logging.return_value = "Exception: Collection failed"

        results_dict = {}

        ParallelRunner.run_data_collectors_in_parallel(
            [collector],
            results_dict
        )

        # Should record exception
        assert "host1" in results_dict
        assert results_dict["host1"]["data"] is None
        assert results_dict["host1"]["exception"] == "Exception: Collection failed"


class TestRunBounded:
    """Tests for the thread limit and fallback in ParallelRunner.run_bounded."""

    @staticmethod
    def _tracking_target():
        """Return (state, target) where target records how many calls run at the same time."""
        lock = threading.Lock()
        state = {"running": 0, "peak": 0, "done": []}

        def target(item, *args):
            with lock:
                state["running"] += 1
                state["peak"] = max(state["peak"], state["running"])
            time.sleep(0.02)
            with lock:
                state["running"] -= 1
                state["done"].append(item)

        return state, target

    def test_run_bounded_never_exceeds_max_workers(self, monkeypatch):
        monkeypatch.setattr(global_config, "max_workers", 3)
        state, target = self._tracking_target()

        ParallelRunner.run_bounded(list(range(20)), target)

        assert sorted(state["done"]) == list(range(20))
        assert state["peak"] <= 3

    def test_run_target_in_parallel_respects_max_workers(self, monkeypatch):
        monkeypatch.setattr(global_config, "max_workers", 4)
        state, target = self._tracking_target()

        ParallelRunner.run_target_in_parallel(list(range(25)), target, Mock())

        assert sorted(state["done"]) == list(range(25))
        assert state["peak"] <= 4

    def test_run_in_parallel_respects_max_workers(self, monkeypatch):
        monkeypatch.setattr(global_config, "max_workers", 2)
        state, target = self._tracking_target()

        ParallelRunner.run_in_parallel(list(range(10)), target)

        assert sorted(state["done"]) == list(range(10))
        assert state["peak"] <= 2

    def test_nested_calls_complete(self, monkeypatch):
        """A thread that starts its own bounded run (rule -> data collectors) must not wait forever."""
        monkeypatch.setattr(global_config, "max_workers", 2)
        done = []

        def inner(item):
            done.append(item)

        def outer(item):
            ParallelRunner.run_bounded([(item, i) for i in range(3)], inner)

        worker = threading.Thread(target=ParallelRunner.run_bounded, args=([0, 1, 2], outer), daemon=True)
        worker.start()
        worker.join(timeout=10)

        assert not worker.is_alive()
        assert len(done) == 9

    def test_runs_remaining_items_in_current_thread_when_thread_cannot_start(self, monkeypatch):
        original_start = threading.Thread.start
        started = {"count": 0}

        def start_twice_then_fail(thread):
            if started["count"] >= 2:
                raise RuntimeError("can't start new thread")
            started["count"] += 1
            original_start(thread)

        monkeypatch.setattr(threading.Thread, "start", start_twice_then_fail)
        done = []

        ParallelRunner.run_bounded(list(range(5)), done.append)

        assert sorted(done) == list(range(5))
        assert started["count"] == 2

    def test_error_in_current_thread_does_not_stop_remaining_items(self, monkeypatch):
        def never_start(thread):
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(threading.Thread, "start", never_start)
        done = []

        def target(item):
            if item == 0:
                raise ValueError("boom")
            done.append(item)

        ParallelRunner.run_bounded([0, 1, 2], target)

        assert done == [1, 2]
