"""Execute the pinned historical synthetic test, redirect only its evidence folder."""

import sys, os, json, hashlib, importlib.util
from pathlib import Path


def main(tree, output):
    assert (
        __debug__
        and sys.flags.isolated
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    )
    (x,) = (tree / "runs/research").glob("*isdpo*")
    f = x / "integration.py"
    expected = "6edf105c506c8fba264441fb2ca13ce7244dbe46a8b674fffcb929ba58e3b6c3"
    lock = json.loads((tree / "inputs.lock").read_bytes())
    assert lock["files"][str(f.relative_to(tree))] == expected
    assert hashlib.sha256(f.read_bytes()).hexdigest() == expected
    output.mkdir(exist_ok=False)
    spec = importlib.util.spec_from_file_location("approved_fixtures", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.E = output
    m.test()
    v = json.loads((output / "receipt_test.json").read_bytes())
    assert (
        v["status"] == "PASS"
        and v["slots"] == v["cache_restart"] == 128
        and v["attempts"] == 131
    )
    assert (
        v["route_sha"]
        == hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "src/kbat/router_b.py").read_bytes()
        ).hexdigest()
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
