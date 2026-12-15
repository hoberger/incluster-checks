"""Tests for runner.py - InClusterCheckRunner class."""

import os
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from in_cluster_checks import global_config
from in_cluster_checks.runner import InClusterCheckRunner


class TestInClusterCheckRunner:
    """Test InClusterCheckRunner class."""

    def test_init_default_config(self):
        """Test runner initialization with default parameters."""
        runner = InClusterCheckRunner()

        # Verify global config was set with defaults
        assert global_config.debug_rule_flag is False
        assert global_config.debug_rule_name == ""
        assert global_config.max_workers == 50
        assert global_config.namespace.startswith("incluster-checks-")

    def test_init_custom_config(self):
        """Test runner initialization with custom parameters."""
        runner = InClusterCheckRunner(
            debug_rule_flag=True,
            debug_rule_name="TestRule",
            max_workers=75,
        )

        # Verify global config was set with custom values
        assert global_config.debug_rule_flag is True
        assert global_config.debug_rule_name == "TestRule"
        assert global_config.max_workers == 75

    def test_init_with_namespace(self):
        """Test runner initialization with custom namespace."""
        runner = InClusterCheckRunner(namespace="openshift-debug")

        # Verify global config was set with custom namespace
        assert global_config.namespace == "openshift-debug"

    def test_init_namespace_auto_generated(self):
        """Test runner initialization generates unique namespace."""
        runner1 = InClusterCheckRunner()
        ns1 = global_config.namespace
        runner2 = InClusterCheckRunner()
        ns2 = global_config.namespace

        assert ns1.startswith("incluster-checks-")
        assert ns2.startswith("incluster-checks-")
        assert ns1 != ns2

    @patch('in_cluster_checks.runner.NodeExecutorFactory')
    def test_run_success(self, mock_executor_factory):
        """Test successful run."""
        # Mock executor factory
        mock_factory_instance = Mock()
        mock_factory_instance.build_host_executors.return_value = []
        mock_factory_instance.connect_all.return_value = None
        mock_factory_instance.disconnect_all.return_value = None
        mock_executor_factory.return_value = mock_factory_instance

        runner = InClusterCheckRunner()
        output_path = Path("/tmp/test-results.json")

        # Mock the discover_domains to return an empty dict to avoid actual domain loading
        with patch.object(runner, 'discover_domains', return_value={}):
            # Mock StructedPrinter methods
            with patch('in_cluster_checks.runner.StructedPrinter.format_results', return_value=[]):
                with patch('in_cluster_checks.runner.StructedPrinter.print_to_json') as mock_print:
                    result = runner.run(output_path=output_path)

                    assert result == str(output_path)
                    mock_print.assert_called_once_with([], str(output_path))

    @patch('in_cluster_checks.runner.NodeExecutorFactory')
    def test_run_debug_mode_no_json(self, mock_executor_factory):
        """Test run in debug mode skips JSON output."""
        # Mock executor factory
        mock_factory_instance = Mock()
        mock_factory_instance.build_host_executors.return_value = []
        mock_factory_instance.connect_all.return_value = None
        mock_factory_instance.disconnect_all.return_value = None
        mock_executor_factory.return_value = mock_factory_instance

        # Create runner in debug mode
        runner = InClusterCheckRunner(
            debug_rule_flag=True,
            debug_rule_name="TestRule"
        )
        output_path = Path("/tmp/test-results.json")

        # Mock the discover_domains to return an empty dict
        with patch.object(runner, 'discover_domains', return_value={}):
            # Mock StructedPrinter methods
            with patch('in_cluster_checks.runner.StructedPrinter.format_results', return_value=[]):
                with patch('in_cluster_checks.runner.StructedPrinter.print_to_json') as mock_print:
                    result = runner.run(output_path=output_path)

                    # In debug mode, JSON output should NOT be called
                    mock_print.assert_not_called()
                    assert result == str(output_path)

    @patch('in_cluster_checks.runner.NodeExecutorFactory')
    def test_run_calls_print_to_json(self, mock_executor_factory):
        """Test that run() calls print_to_json."""
        mock_factory_instance = Mock()
        mock_factory_instance.build_host_executors.return_value = []
        mock_factory_instance.connect_all.return_value = None
        mock_factory_instance.disconnect_all.return_value = None
        mock_executor_factory.return_value = mock_factory_instance

        runner = InClusterCheckRunner()
        output_path = Path("/tmp/test-results.json")

        with patch.object(runner, 'discover_domains', return_value={}):
            with patch('in_cluster_checks.runner.StructedPrinter.format_results', return_value=[]):
                with patch('in_cluster_checks.runner.StructedPrinter.print_to_json') as mock_json:
                    runner.run(output_path=output_path)

                    mock_json.assert_called_once()

    @patch('in_cluster_checks.runner.NodeExecutorFactory')
    def test_run_deletes_namespace_when_disconnect_fails(self, mock_executor_factory):
        """Test that the namespace is still deleted when disconnect_all raises."""
        mock_factory_instance = Mock()
        mock_factory_instance.build_host_executors.return_value = []
        mock_factory_instance.disconnect_all.side_effect = RuntimeError("can't start new thread")
        mock_executor_factory.return_value = mock_factory_instance

        runner = InClusterCheckRunner()
        output_path = Path("/tmp/test-results.json")

        with patch.object(runner, 'discover_domains', return_value={}):
            with patch('in_cluster_checks.runner.StructedPrinter.format_results', return_value=[]):
                with patch('in_cluster_checks.runner.StructedPrinter.print_to_json'):
                    result = runner.run(output_path=output_path)

        assert result == str(output_path)
        mock_factory_instance.delete_namespace.assert_called_once()

    @patch('in_cluster_checks.runner.NodeExecutorFactory')
    def test_run_keeps_original_error_when_cleanup_fails(self, mock_executor_factory):
        """Test that a cleanup error does not replace the error from the domains."""
        mock_factory_instance = Mock()
        mock_factory_instance.build_host_executors.return_value = []
        mock_factory_instance.disconnect_all.side_effect = RuntimeError("cleanup failed")
        mock_executor_factory.return_value = mock_factory_instance

        failing_domain = Mock()
        failing_domain.return_value.verify.side_effect = RuntimeError("can't start new thread")

        runner = InClusterCheckRunner()

        with patch.object(runner, 'discover_domains', return_value={"etcd": failing_domain}):
            with patch.object(runner, 'build_component_map', return_value={}):
                with pytest.raises(RuntimeError, match="can't start new thread"):
                    runner.run(output_path=Path("/tmp/test-results.json"))

        mock_factory_instance.delete_namespace.assert_called_once()

    @patch('in_cluster_checks.runner.DataCollectorRunner')
    @patch('in_cluster_checks.runner.NodeExecutorFactory')
    def test_run_clears_collector_cache_when_it_fails(self, mock_executor_factory, mock_collector_runner):
        """Test that the data collector cache is cleared even when the run fails partway through."""
        mock_factory_instance = Mock()
        mock_factory_instance.build_host_executors.return_value = []
        mock_executor_factory.return_value = mock_factory_instance

        failing_domain = Mock()
        failing_domain.return_value.verify.side_effect = RuntimeError("domain failed")

        runner = InClusterCheckRunner()

        with patch.object(runner, 'discover_domains', return_value={"etcd": failing_domain}):
            with patch.object(runner, 'build_component_map', return_value={}):
                with pytest.raises(RuntimeError, match="domain failed"):
                    runner.run(output_path=Path("/tmp/test-results.json"))

        mock_collector_runner.clear_data_collector_cache.assert_called_once()
        mock_factory_instance.disconnect_all.assert_called_once()
        mock_factory_instance.delete_namespace.assert_called_once()

    @patch('in_cluster_checks.runner.NodeExecutorFactory')
    def test_run_logs_namespace_deletion_failure(self, mock_executor_factory, caplog):
        """Test that a delete_namespace error is logged and does not fail the run."""
        mock_factory_instance = Mock()
        mock_factory_instance.build_host_executors.return_value = []
        mock_factory_instance.delete_namespace.side_effect = RuntimeError("delete failed")
        mock_executor_factory.return_value = mock_factory_instance

        runner = InClusterCheckRunner()
        output_path = Path("/tmp/test-results.json")

        with patch.object(runner, 'discover_domains', return_value={}):
            with patch('in_cluster_checks.runner.StructedPrinter.format_results', return_value=[]):
                with patch('in_cluster_checks.runner.StructedPrinter.print_to_json'):
                    result = runner.run(output_path=output_path)

        assert result == str(output_path)
        assert "Failed to delete namespace: delete failed" in caplog.text

    @patch('in_cluster_checks.runner.workers_for_pid_limit', return_value=7)
    @patch('in_cluster_checks.runner.NodeExecutorFactory')
    def test_run_limits_oc_threads_and_workers_while_running(self, mock_executor_factory, mock_workers, monkeypatch):
        """Test that GOMAXPROCS and the worker count apply during the run and are restored after."""
        monkeypatch.delenv("GOMAXPROCS", raising=False)
        seen = {}

        def connect_all():
            seen["gomaxprocs"] = os.environ.get("GOMAXPROCS")
            seen["max_workers"] = global_config.max_workers

        mock_factory_instance = Mock()
        mock_factory_instance.build_host_executors.return_value = {f"node{i}": Mock() for i in range(80)}
        mock_factory_instance.connect_all.side_effect = connect_all
        mock_executor_factory.return_value = mock_factory_instance

        runner = InClusterCheckRunner(max_workers=50)

        with patch.object(runner, 'discover_domains', return_value={}):
            with patch('in_cluster_checks.runner.StructedPrinter.format_results', return_value=[]):
                with patch('in_cluster_checks.runner.StructedPrinter.print_to_json'):
                    runner.run(output_path=Path("/tmp/test-results.json"))

        mock_workers.assert_called_once_with(50)
        assert seen["max_workers"] == 7
        assert seen["gomaxprocs"] is not None and int(seen["gomaxprocs"]) >= 1
        assert global_config.max_workers == 50
        assert "GOMAXPROCS" not in os.environ

    @patch('in_cluster_checks.runner.NodeExecutorFactory')
    def test_run_restores_settings_when_it_fails(self, mock_executor_factory, monkeypatch):
        """Test that GOMAXPROCS and max_workers are restored when the run raises."""
        monkeypatch.delenv("GOMAXPROCS", raising=False)
        mock_factory_instance = Mock()
        mock_factory_instance.build_host_executors.return_value = []
        mock_factory_instance.connect_all.side_effect = KeyboardInterrupt
        mock_executor_factory.return_value = mock_factory_instance

        runner = InClusterCheckRunner(max_workers=50)
        with patch('in_cluster_checks.runner.workers_for_pid_limit', return_value=3):
            with pytest.raises(KeyboardInterrupt):
                runner.run(output_path=Path("/tmp/test-results.json"))

        assert global_config.max_workers == 50
        assert "GOMAXPROCS" not in os.environ
        mock_factory_instance.delete_namespace.assert_called_once()

    @pytest.mark.parametrize("nodes, needed", [(3, 4), (0, 1), (49, 50), (50, 50), (93, 50)])
    @patch('in_cluster_checks.runner.NodeExecutorFactory')
    def test_run_sizes_workers_for_at_most_the_node_count(self, mock_executor_factory, nodes, needed):
        """Test that the PID check asks for one worker per node plus the orchestrator (at most max_workers)."""
        mock_factory_instance = Mock()
        mock_factory_instance.build_host_executors.return_value = {f"node{i}": Mock() for i in range(nodes)}
        mock_executor_factory.return_value = mock_factory_instance

        runner = InClusterCheckRunner(max_workers=50)
        with patch('in_cluster_checks.runner.workers_for_pid_limit', side_effect=lambda n: n) as mock_workers:
            with patch.object(runner, 'discover_domains', return_value={}):
                with patch('in_cluster_checks.runner.StructedPrinter.format_results', return_value=[]):
                    with patch('in_cluster_checks.runner.StructedPrinter.print_to_json'):
                        runner.run(output_path=Path("/tmp/test-results.json"))

        mock_workers.assert_called_once_with(needed)
        assert global_config.max_workers == 50

    @patch('in_cluster_checks.runner.NodeExecutorFactory')
    def test_run_stops_before_any_cluster_change_when_pid_limit_is_too_low(self, mock_executor_factory):
        """Test that a too-low PID limit fails the run before the namespace or pods are created."""
        mock_factory_instance = Mock()
        mock_factory_instance.build_host_executors.return_value = {"node1": Mock()}
        mock_executor_factory.return_value = mock_factory_instance

        runner = InClusterCheckRunner(max_workers=50)
        with patch(
            'in_cluster_checks.runner.workers_for_pid_limit',
            side_effect=RuntimeError("Not enough free processes to run"),
        ):
            with pytest.raises(RuntimeError, match="Not enough free processes"):
                runner.run(output_path=Path("/tmp/test-results.json"))

        mock_factory_instance.ensure_namespace.assert_not_called()
        mock_factory_instance.connect_all.assert_not_called()
        mock_factory_instance.disconnect_all.assert_not_called()
        mock_factory_instance.delete_namespace.assert_not_called()
        assert global_config.max_workers == 50
