"""Deployment overlay applied inside the original make(), before the new inputs.lock."""

from pathlib import Path

BASE = Path(__file__).resolve().parents[2]


def bind(platform):
    import isd_adapt as a
    from foundation import load, dump, sha, require, checked
    from isd_assets import xdir, BASE as old

    origin = a.adapt
    lock = load(BASE / "configs/research/native-b-v1.json")

    def overlay(root, tree, m, p, revision, snap, translate, smoke):
        require(
            revision != old and not smoke and platform in ("lab", "vast"),
            "integrated fresh revision required",
        )
        origin(root, tree, m, p, revision, snap, translate, smoke)
        x = xdir(tree)
        checked(x / "reward_pin.json", lock["pin"])
        checked(
            x / "worktree/src/kbat/phase1_routing.py",
            lock["source"]["src/kbat/router_b.py"],
        )
        for path, h in lock["source"].items():
            checked(BASE / path, h)
        # Preserve the original key, pinned upstream inputs and worker sandbox.
        # Use exactly the baseline implementation, before entering Landlock.
        worker = x / "nm_worker_target.py"
        s = a.sub(
            worker.read_text(),
            "rule=digest(identity)",
            """rule=digest(identity)
shared=types.ModuleType('_kbat_shared')
shared.__path__=[str(Path(%r)/'src/kbat')]
sys.modules[shared.__name__]=shared
from _kbat_shared.baseline import native as n
assert n.P==identity['config']['parse'] and n.Q==identity['config']['verify']
assert sha(Path(n.__file__))==%r
""" % (str(BASE), lock["source"]["src/kbat/baseline/native.py"]),
        )
        worker.write_text(a.sub(s, "native=b.native(", "native=n.native("))
        p = load(x / "protocol.json")
        if platform == "lab":
            f = x / "common4.py"
            f.write_text(
                a.sub(f.read_text(), "'L40S' in name", "'RTX 6000 Ada' in name")
            )
            p["topology"]["eligible"] = "NVIDIA RTX 6000 Ada Generation"
            p["pins"]["common4.py"] = sha(f)
        p["pins"][worker.name] = sha(worker)
        dump(x / "protocol.json", p)
        for f in ("migration.json", "preflight.json"):
            r = load(x / f)
            r["protocol_sha"] = sha(x / "protocol.json")
            if f == "migration.json":
                r["target_topology"] = p["topology"]
            dump(x / f, r)

    a.adapt = overlay
