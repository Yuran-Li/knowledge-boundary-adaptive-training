"""Private scorer subprocess. No stdin, no access to GPU runtime."""

import os, sys, signal, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.kbat.common import read, digest, js, check
from src.kbat.baseline.core import private, cfg, asset, integrity
from src.kbat.evaluation.score import distribution


def main():
    check(
        sys.flags.isolated
        and sys.flags.dont_write_bytecode
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and os.environ.get("KBAT_APPROVED_SCORER") == integrity(),
        "explicit execution only",
    )
    logging.disable(logging.CRITICAL)
    path = Path(sys.argv[1])
    kind = sys.argv[2]
    dep = distribution("mv080" if kind == "train" else "mv090", private())
    sys.path.insert(0, str(dep))
    if kind == "eval":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
        resource.setrlimit(resource.RLIMIT_CPU, (180, 190))
        from src.kbat.baseline.judge import alarm, safe

        signal.signal(signal.SIGALRM, alarm)
        for row in read(path):
            print(js(safe(row)), flush=True)
        return
    check(kind == "train", "scorer mode")
    from src.kbat.baseline import native as n
    from math_verify.errors import TimeoutException
    import inspect

    attempt = int(sys.argv[3])
    model = os.environ["KBAT_1024_MODEL"]
    identity = read(asset(model + "/reward_pin.json"))
    rule = digest(identity)
    pin = identity["config"]
    check(
        rule == cfg(model)["reward"]
        and pin["parse"] == n.P
        and pin["verify"] == n.Q
        and str(inspect.signature(n.mv.parse)) == pin["signature"]
        and str(inspect.signature(n.mv.verify)) == pin["verify_signature"],
        "Native-Minimal version",
    )
    for row in read(path):
        key, q, target, text, eos, held, ids, fail = row
        assert key == digest([rule, q, target, text, eos, held, ids])
        assert (
            q
            and target[0]
            and isinstance(target[1], list)
            and all(target[1])
            and isinstance(text, str)
        )
        assert not fail or path.parent.name == "synthetic"
        try:
            if fail and attempt < fail:
                raise TimeoutError("fixture")
            native = n.native(text, (target[0], *target[1]), False)
            y = n.tag(native)
            why = native["note"]
            if n.relevant(dict(q=q, target=target), native):
                y, why = n.adapt(q, target, y, n.surface(text, native))
            assert y in ("1", "0", "U")
        except (
            AssertionError,
            ImportError,
            FileNotFoundError,
            MemoryError,
            PermissionError,
        ):
            raise
        except (Exception, TimeoutException) as exc:
            y, why = "F", type(exc).__name__
        print(
            js(
                dict(
                    visible=key,
                    rule=rule,
                    reward=y,
                    note=why,
                    attempt=attempt,
                    pid=os.getpid(),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
