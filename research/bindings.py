"""Verify the v2 allowlist on top of the exact archived trust roots."""

import hashlib, json
from pathlib import Path

OPERATIONS = "33dd16b53ba8e310d786f9d96e8a8caf982fd2f5d05f08101d193cf5f44cc8ba"
RUNTIME = "312e9b21ad3e333d9354f8ab9e61510ea8ac3adab266d44fa847ba98fe4c7281"
CONTINUITY = "c689120bbebc0d60ebcb510dd70bdcee96f39b592a793f19d4bad9ff6f848adb"
PIN_LOCK = "ba07cdb27d566299357d4546386cdec0800782646bd9f05e838bb5698b9c2834"
PIN_COMPAT = "42d42daa6002ab9ad2b682f7c1efc4a30825b32c276cb67beba54a095ec9c1c5"
BINDING = "48f94d92e25105145ed247c7624e861de5888715a163b7ef1b42238c25d1ca32"


def check_files(root):
    def require(ok, detail):
        if not ok:
            raise ValueError("protocol drift: " + detail)

    def load(name, expected):
        path = root / name
        require(
            path.resolve() == path
            and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            name,
        )
        return json.loads(path.read_bytes())

    old = load("configs/research/pin-a266b78.lock.json", PIN_LOCK)
    prior = load("configs/research/pin-a266b78.compatibility.json", PIN_COMPAT)
    v = load("configs/research/grpo-v2.lock.json", BINDING)
    overlay = load("configs/research/continuity.lock.json", CONTINUITY)
    allowed = {
        "research/control.py",
        "research/job.py",
        "research/smoke.py",
        "research/stage1/stage1.py",
        "research/target.py",
        "portable/isd_run.py",
        "portable/isd_device.py",
    }
    require(set(overlay) & set(v) == allowed, "infrastructure overlay scope")
    runtime = load("configs/research/runtime.lock.json", RUNTIME)
    require(
        set(runtime)
        == {
            "research/" + k + ".py"
            for k in (
                "control",
                "job",
                "target",
                "stage1/stage1",
                "runtime_policy",
                "runtime_gate",
                "runtime_backup",
                "accept",
            )
        },
        "unexpected runtime review scope",
    )
    ops = load("configs/research/operations.lock.json", OPERATIONS)
    changed = {
        "kbatctl",
        "research/continuity.py",
        "research/bridge.py",
        "research/puller.py",
        "research/journal.py",
        "research/split.py",
    }
    added = {
        "research/monitor.py",
        "research/training_logs.py",
        "research/unified_archive.py",
        "research/views.py",
        "research/checkpoints.py",
        "research/layout.py",
    }
    compat = "configs/research/compatibility.json"
    # Only the isolated retention receipt uses the packaged Ed25519 library.
    raw = (root / compat).read_bytes()
    extra = b'    "cryptography",\n'
    require(
        raw.count(extra) == 1
        and hashlib.sha256(raw.replace(extra, b"")).hexdigest() == v[compat],
        "exact imports-only overlay",
    )
    require(
        ops["base"] == "ff9433546043470d8b26a3a7cc4ece721f361ffc"
        and ops["previous"]
        == {
            **{k: overlay[k] for k in changed},
            "research/control.py": runtime["research/control.py"],
            compat: v[compat],
        }
        and set(ops["files"]) == changed | added | {"research/control.py", compat}
        and (changed | added).isdisjoint(v.keys() | runtime.keys())
        and added.isdisjoint(overlay),
        "operations overlay scope",
    )
    # Keep the original v2 trust root. The only new overlay is the audited
    # source checker for the portable Zero module, never a scientific file.
    checker = "research/source.py"
    require(
        v[checker] == "47b93b62513b27574d44683806949090bd695ed2ff613a45ed5bf1e4987d90d3"
        and checker not in (overlay | runtime | ops["files"]),
        "Zero import review scope",
    )
    zero = {checker: "61fa0ea7a0f7e7bf8797cd8e596774fca2c7d47c764a1d1232f438085d8db887"}
    for name, h in (v | overlay | runtime | ops["files"] | zero).items():
        f = root / name
        require(
            f.is_file()
            and f.resolve() == f
            and hashlib.sha256(f.read_bytes()).hexdigest() == h,
            name,
        )
    locks = json.loads((root / "configs/kbat1024/locks.json").read_bytes())
    require(
        locks
        == old | {k: v[k] for k in ("src/kbat/grpo.py", "src/kbat/baseline/loss.py")},
        "baseline delta",
    )
    pins = json.loads((root / "configs/research/compatibility.json").read_bytes())[
        "pins"
    ]
    for name, h in prior["pins"].items():
        require(pins[name] == v.get(name, h), name)
