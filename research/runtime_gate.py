"""Reviewed Vast-only admission. Call from the existing locked, confirmed supervisor."""

import ctypes
import fcntl
import os
import re
import shutil
import socket
import subprocess as sp
import time
from contextlib import ExitStack
from pathlib import Path

from . import runtime_policy as policy
from .runtime_policy import require, digest, guarded, file_sha, clock, age
from .stage1.preflight import memory, check_memory


def runtime_files(root):
    """Include actual native binaries and Python probe dependencies, not just version labels."""
    prefix = root / "runtime/env"
    site = prefix / "lib/python3.12/site-packages"
    hashes = {"interpreter": file_sha(prefix / "bin/python")}
    for package in (
        "torch",
        "nvidia",
        "triton",
        "vllm",
        "xformers",
        "transformers",
        "peft",
    ):
        paths = sorted(
            p
            for p in (site / package).rglob("*")
            if p.is_file()
            and (".so" in p.name or p.suffix == ".py" or os.access(p, os.X_OK))
        )
        require(paths, "missing runtime component " + package)
        for p in paths:
            hashes[str(p.relative_to(site))] = file_sha(p)
    return dict(binaries=digest(hashes), ready=file_sha(root / "runtime/.ready"))


def cuda_version(root):
    site = root / "runtime/env/lib/python3.12/site-packages"
    lib = ctypes.CDLL(str(site / "nvidia/cuda_runtime/lib/libcudart.so.12"))
    version = ctypes.c_int()
    require(
        lib.cudaRuntimeGetVersion(ctypes.byref(version)) == 0
        and version.value == 12040,
        "unexpected CUDA runtime",
    )
    return version.value


def context(root, tools):
    proc = Path("/proc")
    boot = (proc / "sys/kernel/random/boot_id").read_text().strip()
    init = (proc / "1/stat").read_text().rsplit(")", 1)[1].split()[19]
    mounts = [
        s
        for s in (proc / "self/mountinfo").read_text().splitlines()
        if s.split()[4] == "/dev/shm"
    ]
    require(
        boot and len(mounts) == 1 and " - tmpfs " in mounts[0], "unknown host or IPC"
    )
    m = memory()
    check_memory(m)
    return dict(
        boot=boot,
        init=init,
        host=socket.gethostname(),
        kernel=os.uname().release,
        namespaces={
            k: os.readlink(proc / "self/ns" / k)
            for k in ("ipc", "mnt", "pid", "net", "uts")
        },
        mount=mounts[0],
        cgroup=(proc / "self/cgroup").read_text(),
        limits=[(v["path"], v["limit"]) for v in m["cgroup"]],
        cpus=sorted(os.sched_getaffinity(0)),
        quota=m["effective_cores"],
        runtime=runtime_files(root),
        cuda=cuda_version(root),
        loader=os.environ.get("LD_LIBRARY_PATH", ""),
        system_python=file_sha(Path("/usr/bin/python3")),
        tools={p: file_sha(tools / p) for p in policy.TOOLS},
    )


def check_used(cards):
    # Inventory already checks utilization, applications and free memory. Driver
    # reservations make total minus free an unreliable proxy for memory.used.
    text = sp.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    rows = [list(map(str.strip, line.split(","))) for line in text.splitlines()]
    require(
        len(rows) == 8
        and {v[0] for v in rows} == {v["uuid"] for v in cards.values()}
        and all(len(v) == 2 and v[1].isdigit() and int(v[1]) < 512 for v in rows),
        "unknown or busy framebuffer",
    )


def check_epoch(root):
    # A new legacy PENDING, failed or replaced check cannot be ignored even
    # if the application that owned the last capability ended cleanly.
    entries = {}
    for kind in policy.PROBES:
        path = root / "stage0c/checks" / (kind + ".json")
        if os.path.lexists(path):
            require(
                path.resolve() == path
                and path.is_file()
                and path.stat().st_size < 1 << 20,
                "unsafe legacy evidence",
            )
            entries[kind] = file_sha(path)
    return digest(entries)


def hardware_health(cards):
    """No kernel-log visibility or unsupported ECC means no cross-attempt reuse."""
    visible = True
    try:
        raw = sp.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,ecc.errors.corrected.volatile.total,"
                "ecc.errors.uncorrected.volatile.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        rows = [list(map(str.strip, line.split(","))) for line in raw.splitlines()]
        require(
            len(rows) == 8
            and {v[0] for v in rows} == {v["uuid"] for v in cards.values()},
            "health device mismatch",
        )
        for row in rows:
            require(len(row) == 3, "invalid ECC response")
            for count in row[1:]:
                if count.isdigit():
                    require(int(count) == 0, "ECC error: quarantine device")
                else:
                    visible = False
    except (OSError, sp.SubprocessError):
        visible = False
    try:
        lines = sp.check_output(
            ["dmesg", "--color=never"],
            stderr=sp.DEVNULL,
            text=True,
            errors="replace",
            timeout=10,
        )
        require(
            not re.search(r"NVRM:.*Xid|NVRM:.*fallen off", lines, re.I),
            "GPU Xid: quarantine",
        )
        # A truncated ring cannot establish absence of intervening errors.
        return visible and bool(re.match(r"\[\s*0\.0+\]", lines))
    except (OSError, sp.SubprocessError):
        return False


def backup_ready(root, opts):
    t = opts.get("continuity")
    if not t or not opts["formal"]:
        return
    export = Path(t["export"])
    require(
        export.resolve() == export and os.access(export, os.W_OK | os.X_OK),
        "unavailable backup export",
    )
    from . import journal

    require(
        journal.get(export / "IDENTITY")
        == dict(identity=t["identity"], expected=t["identity_sha"]),
        "backup identity",
    )
    # Only a separately trusted observer can attest a live Lab pull path.
    b = guarded(root / "stage0c/runtime-backup.json")
    require(
        t["identity"]["instance"] == policy.reviewed(root)["instance"],
        "backup instance mismatch",
    )
    require(
        b["boot"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        and b["identity"] == t["identity_sha"]
        and b["connected"] is True
        and b["healthy"] is True
        and b["export"] == str(export)
        and age(b["observed"], clock()) <= 60
        and 0 <= clock()[0] - b["sent"] <= 60,
        "missing current backup readiness",
    )


def space(opts, floor):
    """Remaining run and export may share the same filesystem."""
    output = Path(opts["output"])
    if not opts["formal"]:
        return max(30, floor)
    main = max(200, floor)
    if opts.get("continuity"):
        export = Path(opts["continuity"]["export"])
        # 64 states + adapters + diagnostics, rounded up to whole GiB.
        backup = max(floor, 160 if opts["method"].startswith("isdpo") else 128)
        if output.stat().st_dev == export.stat().st_dev:
            main += backup
        else:
            require(
                shutil.disk_usage(export).free >= backup * policy.GIB,
                "backup growth space",
            )
    return main


def smoke_start(root, output, tools, report):
    p = policy.reviewed(root)
    if p is not None:
        host = context(root, tools)
        policy.publish(
            output / "evidence/runtime-start.json",
            dict(
                key=policy.capability(report, host, p),
                start=clock(),
                observable=hardware_health(report["cards"]),
            ),
        )


def smoke_results(root, output, report, hw, key):
    before = guarded(output / "evidence/runtime-start.json")
    require(before["key"] == key, "machine changed during smoke")
    hw.need(root, report, policy.PROBES)
    results = {}
    for kind in policy.PROBES:
        record = guarded(root / "stage0c/checks" / (kind + ".json"))
        summary = guarded(output / "evidence" / kind / "result.json")
        path = Path(summary["attempt"])
        require(
            path.resolve() == path
            and path.is_relative_to(output / "runs")
            and summary["status"] == "SUCCEEDED"
            and summary["stage"] == kind
            and summary["released"] is True
            and summary["children_clean"] is True
            and summary["returncode"] == 0
            and before["start"][0] <= record["time"]
            and guarded(path / "capacity.json")["binding"] == report["binding"]
            and guarded(path / "gate.json") == record["detail"],
            "unverified smoke stage",
        )
        results[kind] = record["detail"]
    return before["start"], results


def requalify(root, tools, opts, hw, cards, stages):
    """Only called with explicit reviewed probe permission inside a formal target gate."""
    py = root / "runtime/env/bin/python"
    probe = tools / "vendor/gpu_probe.py"
    port = opts["port"]

    def verify_devices():
        actual = hw.inventory(opts["ids"])
        require(
            {i: c["uuid"] for i, c in actual.items()}
            == {i: c["uuid"] for i, c in cards.items()},
            "device replaced during probe",
        )

    t = time.monotonic()
    result = {"shm": hw.exchange(real=True, timeout=600)}
    stages["shm"] = time.monotonic() - t
    t = time.monotonic()
    verify_devices()
    sp.run([py, "-IB", probe, "inventory"], check=True, timeout=300)
    result["gpu"] = dict(devices=8, stack="cu124", ipc=True)
    stages["gpu"] = time.monotonic() - t
    t = time.monotonic()
    verify_devices()
    hw.port_free(port)
    sp.run(
        [
            py,
            "-IB",
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc-per-node=8",
            "--master-addr=127.0.0.1",
            "--master-port=" + str(port),
            "--max-restarts=0",
            probe,
            "rank",
        ],
        check=True,
        timeout=300,
    )
    stages["nccl"] = time.monotonic() - t
    result["nccl"] = dict(ranks=8, all_reduce=36)
    return result


def gate(root, attempt, opts, hw, dump):
    from . import source

    p = policy.reviewed(root)
    tools = Path(hw.__file__).resolve().parent
    require(
        p
        and opts["confirmed"]
        and opts["integrated"]
        and opts["platform"] == "vast"
        and opts["action"] in ("smoke", "formal")
        and opts["formal"] == (opts["action"] == "formal")
        and opts["ids"] == list("01234567")
        and opts["token"] == attempt.name
        and os.environ.get("KBAT_STAGE0C_JOB") == attempt.name
        and socket.gethostname().split(".")[0].lower() != "brandon",
        "target-only runtime gate",
    )
    kit = Path(opts["gate_kit"])
    require(
        kit / "portable" == tools and file_sha(kit / "SHA256SUMS") == source.ADA_KIT,
        "reviewed Stage 1 kit required",
    )
    # The pinned 3.12 job validated the installer/kit pair and CPU proof.
    # Independently pin the portable package in this system-Python process.
    require(
        file_sha(tools / "PACKAGE.sha256") == source.PROBE_TOOLS[source.ADA_TOOLS],
        "wrong probe package",
    )
    from src.kbat.common import digest as canonical

    cpu = guarded(attempt / "runtime-cpu.json")
    require(cpu["review"] == canonical(p), "review changed during admission")
    started = time.monotonic()
    output = Path(opts["output"])
    formal = opts["formal"]
    locks = Path(opts["assets"]) / "runs/locks"
    locks.mkdir(parents=True, exist_ok=True)
    require(locks.resolve() == locks, "linked lock namespace")
    with ExitStack() as stack:
        for name in ["gpu.lock"] + [f"gpu-{i}.lock" for i in opts["ids"]]:
            fd = os.open(locks / name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            stack.callback(os.close, fd)
            mode = fcntl.LOCK_SH if name == "gpu.lock" else fcntl.LOCK_EX
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        stages = {}
        report = {}

        def observe():
            if not report:
                report.update(
                    hw.preflight(root, attempt, opts["ids"], opts["port"], True, formal)
                )
                dump(attempt / "capacity.json", report)
                if not formal:
                    hw.need(root, report, policy.PROBES)
                stages["preflight"] = time.monotonic() - started
            t = time.monotonic()
            backup_ready(root, opts)
            host = context(root, tools)
            require(
                host["runtime"] == cpu["files"],
                "runtime changed, repeat CPU qualification",
            )
            check = hw.inventory(opts["ids"])
            for i, c in check.items():
                require(
                    all(c[k] == report["cards"][i][k] for k in c if k != "free"),
                    "live device changed",
                )
            m = memory()
            check_memory(m)
            current = dict(report, cards=check, memory=m)
            policy.live(
                current,
                m["effective_cores"],
                shutil.disk_usage(output).free,
                space(opts, p["growth_gib"]),
                formal,
            )
            key = policy.capability(current, host, p)
            check_used(check)
            observable = hardware_health(check)
            if not formal and opts.get("split") != "second":
                observable = (
                    observable
                    and guarded(output / "evidence/runtime-start.json")["observable"]
                )
            stages["identity_live"] = (
                stages.get("identity_live", 0) + time.monotonic() - t
            )
            return key, observable

        def full():
            require(formal, "smoke needs its own gate evidence")
            t = time.monotonic()
            result = requalify(root, tools, opts, hw, report["cards"], stages)
            stages["real_checks"] = time.monotonic() - t
            return result

        def seed(key):
            return smoke_results(root, output, report, hw, key)

        # Only the initial smoke cohort can supply a new qualification. Split
        # continuation must stay within its original ledger and original checks.
        if not formal and opts.get("split") == "second":
            directory = root / "stage0c/capabilities"
            with policy.exclusive(directory):
                policy.publish(directory / "capability.json", {"state": "SPLIT_ONLY"})
                key, _ = observe()
                decision = dict(decision="split-original-only", key=key, reusable=False)
        else:
            decision = policy.admit(
                root / "stage0c/capabilities",
                attempt,
                p,
                observe,
                full,
                seed=None if formal else seed,
                epoch=check_epoch(root),
            )
        require(policy.reviewed(root) == p, "review changed during probes")
        backup_ready(root, opts)
        report["runtime_admission"] = dict(
            decision, timings=stages, elapsed=time.monotonic() - started
        )
        dump(attempt / "capacity.json", report)
        return report
