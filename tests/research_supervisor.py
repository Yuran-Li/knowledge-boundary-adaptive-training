"""Exercise the integrated supervisor only with its CPU dummy entry."""

import fcntl, json, os, sys, time, secrets, signal
from pathlib import Path

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here))
from research.records import get, write, ident

sys.path.insert(0, str(here / "portable"))
from cli import launch, current, status, Blocked

assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
base = Path(sys.argv[1])
base.mkdir(exist_ok=False)


def submit(case, duration=0.2, timeout=15, name=None):
    key = name or ident("lab")
    job = base / "jobs" / key
    opts = dict(
        name=key,
        family=key,
        method="m1",
        root=str(base),
        action="simulate",
        operation="dummy",
        ids=[],
        token=secrets.token_hex(16),
        checkout=None,
        resume=False,
        timeout=timeout,
        grace=1,
        submitted=time.time(),
        test_case=case,
        duration=duration,
    )
    if not name:
        write(
            job / "experiment.json",
            dict(id=key, operation="dummy", method="m1", model="qwen3-4b"),
            True,
        )
        opts["checkout"] = str(job / "source")
    launch(base, job, opts, True)
    return current(job / "runs" / key)


def wait(a, pred):
    end = time.monotonic() + 30
    while time.monotonic() < end:
        if pred():
            return
        time.sleep(0.1)
    raise TimeoutError(str(a))


def final(a, label):
    wait(a, lambda: "ended" in status(a))
    v = status(a)
    assert v["status"] == label and v["children_clean"] and v["retries"] == 0, v
    events = [
        json.loads(line) for line in (a / "events.jsonl").read_text().splitlines()
    ]
    assert events and events[-1]["status"] == label
    rec = get(base, v["name"])
    assert rec["status"] == label and rec["logs"]["clean"] and rec["runtime"] > 0
    if (a / "child.json").exists():
        pid = json.loads((a / "child.json").read_text())["pid"]
        assert not Path("/proc", str(pid)).exists()
    # The terminal event precedes process exit. Check real lock release separately.
    def released():
        with (base / "stage0c/control.lock").open("rb") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    wait(a, released)
    print("CPU_PASS", label, flush=True)


def rejected(name=None):
    try:
        submit("ok", name=name)
    except Blocked:
        return
    raise AssertionError("accepted duplicate or concurrent run")


a = submit("ok", 3)
wait(a, lambda: status(a)["status"] == "RUNNING")
os.kill(status(a)["pid"], signal.SIGHUP)
rejected()
final(a, "SUCCEEDED")
assert "CPU DUMMY END" in (a / "console.log").read_text()
rejected(status(a)["name"])
final(submit("orphan"), "FAILED")
final(submit("descendants", 40, 3), "TIMED_OUT")
a = submit("descendants", 40)
wait(a, lambda: (a / "child.json").exists())
write(a / "STOP", {}, True)
final(a, "STOPPED")
final(submit("ok"), "SUCCEEDED")
