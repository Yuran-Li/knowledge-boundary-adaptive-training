"""Verify the v2 allowlist on top of the exact archived trust roots."""

import hashlib, json
from pathlib import Path

PIN_LOCK = "ba07cdb27d566299357d4546386cdec0800782646bd9f05e838bb5698b9c2834"
PIN_COMPAT = "42d42daa6002ab9ad2b682f7c1efc4a30825b32c276cb67beba54a095ec9c1c5"
BINDING = "7747eb11aa90cb8a608b15264af7d5e93b7d9cedd68a011b2bd3261086da5233"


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
    for name, h in v.items():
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
