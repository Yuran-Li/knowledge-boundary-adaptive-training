"""Backup readiness endpoints for a separately approved authenticated relay.

No daemon, shell command, remote write or relay is installed here.
"""

import os
import shutil
import time
from pathlib import Path

from . import journal, puller, runtime_policy as policy
from .runtime_policy import require
from src.kbat.common import digest


def observe(config):
    """Lab side. Read through the existing pinned transfer, without advancing HEAD."""
    c, vault = puller.settings(config)
    require(c["mode"] == "sftp", "live pinned SFTP required")
    start = time.time()
    identity = journal.parse(puller.meta(c, vault, "IDENTITY"))
    expected = identity["identity"]
    require(
        identity["expected"] == digest(expected) == c["identity"]
        and all(expected[k] == c[k] for k in ("instance", "generation", "run")),
        "wrong remote export",
    )
    daemon = journal.get(vault / "daemon.json")
    require(
        daemon["state"] in ("RUNNING", "TRANSFER")
        and 0 <= time.time() - daemon["at"] <= 45
        and journal.get(vault / "control") == "unpause"
        and type(daemon["pid"]) is int
        and daemon["pid"] > 1
        and shutil.disk_usage(vault).free >= 30 * policy.GIB,
        "backup service unavailable",
    )
    os.kill(daemon["pid"], 0)
    if (vault / "status").exists():
        status = journal.get(vault / "status")
        require(status["identity"] == c["identity"], "wrong vault")
        # Before the first commit HEAD does not exist. The live IDENTITY
        # transfer above is the connectivity check during this interval.
        if status.get("head"):
            require(not puller.status(vault)["alerts"], "backup alerts")
    return dict(
        identity=c["identity"],
        export=c["source"],
        sent=start,
        connected=True,
        healthy=True,
    )


def receive(root, observation):
    """Target side. Caller must authenticate the Lab endpoint and protect this root."""
    require(policy.reviewed(root), "runtime policy required")
    now = policy.clock()
    require(
        0 <= now[0] - observation["sent"] <= 60
        and observation["healthy"] is True
        and observation["connected"] is True,
        "stale or unhealthy backup",
    )
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    policy.publish(
        root / "stage0c/runtime-backup.json", dict(observation, observed=now, boot=boot)
    )
