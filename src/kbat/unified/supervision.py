"""Run only in the standalone device CLI, before importing torch or creating threads."""

import ctypes, os, signal, sys, time
from pathlib import Path

if __name__ == "__main__":

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.kbat.common import ROOT, check


def start(seconds):
    # The pinned conda interpreter has no pidfd bindings. Use the system
    # interpreter solely for supervision, then exec the original environment.
    system = "/usr/bin/python3"
    os.execv(
        system, [system, "-IB", __file__, str(seconds), sys.executable, *sys.argv[1:]]
    )


def supervise(entry, seconds, ticket=None):
    # Reuse the portable supervisor's pidfd/descendant checks in this dedicated parent.
    original = sys.path[:]
    try:
        from portable import supervise as tree
        check(Path(tree.__file__).resolve()==ROOT/"portable/supervise.py","supervisor origin")
    finally:
        sys.path[:] = original
    check(
        seconds > 0
        and not tree.owned()
        and hasattr(os, "pidfd_open")
        and hasattr(signal, "pidfd_send_signal")
        and ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0,
        "standalone Linux subreaper required",
    )
    os.close(os.pidfd_open(os.getpid()))
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append("signal"))
    start = time.monotonic()
    pid = os.fork()
    if not pid:
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, signal.SIG_DFL)
        if ticket is not None:
            ticket = os.dup(ticket)
            os.set_inheritable(ticket, True)
            os.environ["KBAT_LOG_TICKET"] = str(ticket)
        os.setsid()
        entry()
        raise SystemExit(0)
    if ticket is not None:
        import threading
        from research import training_logs

        done = threading.Event()
        writer = threading.Thread(
            target=training_logs.observe, args=(ticket, done), daemon=True
        )
        writer.start()
    reason = None
    try:
        while True:
            child, status = os.waitpid(pid, os.WNOHANG)
            if child:
                code = os.waitstatus_to_exitcode(status)
                break
            now = time.monotonic()
            if not reason and (stop or now - start >= seconds):
                reason = "signal" if stop else "timeout"
                deadline = now + 10
                tree.signal_owned(signal.SIGTERM)
            if reason and now >= deadline:
                tree.signal_owned(signal.SIGKILL)
                check(now < deadline + 15, "child stuck during shutdown")
            time.sleep(0.1)
    finally:
        tree.drain()
        check(not tree.owned(), "unreaped device workers")
    print(
        dict(
            worker=pid,
            exit=code,
            reason=reason,
            children_clean=True,
            seconds=time.monotonic() - start,
            device_release="unverified",
        ),
        file=sys.stderr,
        flush=True,
    )
    if ticket is not None:
        done.set()
        writer.join()
        training_logs.flush(ticket, dict(exit=code, reason=reason, children_clean=True))
    return 124 if reason else (code if code >= 0 else 128 - code)


if __name__ == "__main__":

    def worker():
        # Retain the real CLI filename for multiprocessing spawn and engine bootstrap.
        code = (
            "import sys,__main__,runpy;sys.argv.pop(0);__main__.__file__=sys.argv[0];"
            "runpy.run_path(sys.argv[0],run_name='candidate_worker')['main']()"
        )
        exe = sys.argv[2]
        os.execv(
            exe,
            [exe, "-IB", "-c", code, str(ROOT / "scripts/candidate.py"), *sys.argv[3:]],
        )

    if sys.argv[3:4] == ["train"] and "--execute" in sys.argv[3:]:
        # Anonymous, inherited only by the actual train command. Never send
        # credentials or pass a mutable path through a public job registry.
        import tempfile

        with tempfile.TemporaryFile() as ticket:
            raise SystemExit(supervise(worker, int(sys.argv[1]), ticket.fileno()))
    raise SystemExit(supervise(worker, int(sys.argv[1])))
