"""Keep a run within the container PID limit.

Each node action runs an ``oc`` process, and Go starts about one thread per visible CPU (80+ on
large hosts). ``limit_go_threads()`` sets GOMAXPROCS for ``oc`` during the run, and
``workers_for_pid_limit()`` lowers the number of parallel workers to fit the PID limit of the
process's own cgroup (v2), so no ``oc`` fails to start. Limits outside it (parent cgroups,
cgroup v1, ``ulimit -u``) are not checked.
"""

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

# oc mostly waits on the API server, so more threads do not make it faster
OC_GOMAXPROCS = 4
# PIDs per worker besides GOMAXPROCS: other Go threads of oc (measured 4-5) and the worker thread
EXTRA_PIDS_PER_WORKER = 7
# Use only this part of the free PIDs, so other processes in the container can still start
PID_USAGE_RATIO = 0.8

CGROUP_DIR = Path("/sys/fs/cgroup")

logger = logging.getLogger(__name__)


def _visible_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS, Windows
        return os.cpu_count() or 1


@contextmanager
def limit_go_threads() -> Iterator[None]:
    """Set GOMAXPROCS in os.environ (process-wide) inside the block, unless already set; remove it after."""
    if "GOMAXPROCS" in os.environ:
        yield
        return
    value = str(min(OC_GOMAXPROCS, _visible_cpus()))
    os.environ["GOMAXPROCS"] = value
    try:
        yield
    finally:
        if os.environ.get("GOMAXPROCS") == value:
            del os.environ["GOMAXPROCS"]


def workers_for_pid_limit(max_workers: int) -> int:
    """Return how many parallel workers fit in the cgroup PID limit, at most max_workers.

    Call it inside limit_go_threads(). Assumes about one oc per worker: rules run one after
    another, and nested parallel calls only happen for a rule on one node type.

    Raises:
        RuntimeError: If not even one worker fits.
    """
    try:
        limit = int((CGROUP_DIR / "pids.max").read_text())
        free = max(0, limit - int((CGROUP_DIR / "pids.current").read_text()))
    except (OSError, ValueError):  # no limit ("max") or no cgroup v2 PID files
        return max_workers
    try:
        gomaxprocs = int(os.environ.get("GOMAXPROCS", ""))
    except ValueError:
        gomaxprocs = 0
    if gomaxprocs <= 0:  # Go ignores an invalid value and uses all visible CPUs
        gomaxprocs = _visible_cpus()
    per_worker = gomaxprocs + EXTRA_PIDS_PER_WORKER
    workers = int(free * PID_USAGE_RATIO) // per_worker
    if workers < 1:
        raise RuntimeError(
            f"Not enough free processes to run: {free} of {limit} are free (cgroup pids.max), "
            f"and one worker needs about {per_worker}."
        )
    if workers < max_workers:
        logger.warning(f"Running {workers} parallel workers instead of {max_workers}: {free} of {limit} PIDs are free")
    return max(1, min(workers, max_workers))
