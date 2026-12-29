"""CPU-only admission regression. No NVML, CUDA, network, or process queries."""

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

base = Path(__file__).resolve().parents[1]
tools = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else base / "portable"
early = (
    Path(sys.argv[2]).resolve()
    if len(sys.argv) > 2
    else base / "research/stage1/preflight.py"
)
sys.path[:0] = [str(base), str(tools)]
from research.job import validate_inventory
from src.kbat.devices import candidates
from hardware import inspect_cards
from vendor import gpu_probe
from memory_probe import capacity, validate

assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
assert Path(gpu_probe.__file__).resolve() == tools / "vendor/gpu_probe.py"
pre = runpy.run_path(str(early))
profiles = json.loads((base / "configs/research/platforms.json").read_bytes())
ada = "NVIDIA RTX 6000 Ada Generation"
l40 = "NVIDIA L40S"
ids = list("01234567")
assert profiles["vast"]["devices"] == [l40, ada]
assert profiles["vast"]["train"] == [0, 1, 2, 3]
assert profiles["vast"]["rollout"] == [4, 5, 6, 7]
assert pre["GPU_FAMILIES"] == gpu_probe.GPU_FAMILIES
assert set(gpu_probe.GPU_FAMILIES.values()) == {ada, l40}
checks = 0


def check_call(ok, fn, *args):
    global checks
    try:
        fn(*args)
    except (RuntimeError, ValueError):
        if ok:
            raise
    else:
        if not ok:
            raise AssertionError(("unexpected admission", fn.__name__))
    checks += 1


def cards(model):
    return [
        [i, "uuid-" + i, model, "49140", "48930", "210", "550.54.15", "8.9", "0"]
        for i in ids
    ]


def scenario(rows, ok, apps=(), env=None, use_runtime=True):
    env = env or {}
    check_call(ok, pre["check_cards"], rows, apps, env)
    if use_runtime:
        nvml = [r[:3] + ["pci-" + r[0]] + r[3:] for r in rows]
        check_call(ok, inspect_cards, nvml, apps, ids, env)


def inventory(rows, ok):
    data = [[r[0], r[2], r[1], r[6], r[7]] for r in rows]
    check_call(ok, validate_inventory, profiles["vast"], ids, data)


def vendor(names, ok):
    # Keep the vendor checks, substitute only device discovery and library access.
    with patch.object(sys, "argv", ["preflight.py", "/tmp", "--target"]):
        scope = runpy.run_path(str(tools / "vendor/preflight.py"))
    raw = "\n".join(
        f"{i},uuid{i},{name},49140,48930,550.54.15,8.9" for i, name in enumerate(names)
    )
    with patch.dict(
        scope["gpus"].__globals__,
        {"out": lambda *cmd: raw, "library": lambda lib: True},
    ), patch.object(Path, "is_dir", return_value=True), patch(
        "shutil.which", return_value="fixture"
    ), patch.dict(
        os.environ, {"CUDA_VISIBLE_DEVICES": ",".join(ids)}
    ), contextlib.redirect_stdout(
        io.StringIO()
    ):
        scope["gpus"]()
    assert (not scope["blocks"]) == ok
    assert gpu_probe.same_model(names) == ok


for name in [
    *gpu_probe.GPU_FAMILIES,
    "NVIDIA RTX A6000",
    "RTX 6000",
    "NVIDIA L40",
    "NVIDIA RTX PRO 6000 Blackwell",
    "NVIDIA RTX 6000 Ada Generation vGPU",
    "NVIDIA L40S fake",
    "NVIDIA GeForce RTX 4090",
    "unknown",
]:
    ok = name in gpu_probe.GPU_FAMILIES
    r = cards(name)
    scenario(r, ok)
    inventory(r, ok)
    vendor([name] * 8, ok)
    check_call(
        gpu_probe.GPU_FAMILIES.get(name) == ada,
        validate_inventory,
        profiles["lab"],
        ids,
        [[x[0], name, x[1], x[6], x[7]] for x in r],
    )

mix = cards(ada)
mix[-1][2] = l40
scenario(mix, False)
inventory(mix, False)
vendor([r[2] for r in mix], False)
for name in (ada, l40):
    r = cards(name)
    scenario(r[:-1], False)
    scenario(r, False, [("uuid-2", "123")])
    scenario(r, False, env={"NVIDIA_VISIBLE_DEVICES": "0,1,2,3"})
    for col, bad in [
        (0, "1"),
        (1, "uuid-1"),
        (3, "44999"),
        (4, "44000"),
        (5, "512"),
        (6, "550.54.14"),
        (7, "8.6"),
        (8, "1"),
    ]:
        rows = cards(name)
        rows[0][col] = bad
        scenario(rows, False, use_runtime=col != 5)
    r[0][6] = "600.0.0"
    scenario(r, True)

gib = 1 << 30
m = dict(
    cgroup=[{}],
    shm_inodes=100,
    shm_free=96 * gib,
    headroom=104 * gib,
    effective_cores=8,
)
check_call(True, pre["check_memory"], m)
check_call(True, validate, m, 72 * gib)
for field, low in (
    ("cgroup", []),
    ("shm_inodes", 32),
    ("shm_free", 96 * gib - 1),
    ("headroom", 104 * gib - 1),
    ("effective_cores", 7),
):
    bad = m | {field: low}
    check_call(False, pre["check_memory"], bad)
    if field != "effective_cores":
        check_call(False, validate, bad, 72 * gib)
assert [capacity(x * gib) for x in (95, 96, 127, 128)] == [
    "BLOCKED",
    "RECHECK",
    "RECHECK",
    "CAPACITY_ONLY",
]

# Optional CPU replay of the real generated I-SDPO free() with fake NVML rows.
for entry in sys.argv[3:]:
    path = Path(entry)
    (fn,) = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "free"
    ]
    for model, ok in [
        (ada, True),
        (l40, True),
        ("NVIDIA RTX A6000", False),
        ("mixed", False),
    ]:
        rows = cards(model) if model != "mixed" else mix
        answers = {
            "gpu=index,name": [[r[0], r[2]] for r in rows],
            "gpu=index,uuid,memory.used,memory.total,memory.free,utilization.gpu": [
                [r[i] for i in (0, 1, 5, 3, 4, 8)] for r in rows
            ],
            "compute-apps=gpu_uuid,pid": [],
        }

        def query(cmd, **kw):
            key = cmd[1].removeprefix("--query-")
            return "\n".join(",".join(r) for r in answers[key])

        import subprocess

        ctx = dict(os=os, sp=subprocess, candidates=candidates)
        exec(compile(ast.Module([fn], []), str(path), "exec"), ctx)
        with patch.dict(
            os.environ, {"CUDA_VISIBLE_DEVICES": ",".join(ids)}, clear=True
        ), patch.object(subprocess, "check_output", query):
            assert ctx["free"]() == (ids if ok else [])
            answers["compute-apps=gpu_uuid,pid"] = [["uuid-2", "3"]]
            assert "2" not in ctx["free"]()
print(
    json.dumps(
        dict(
            status="CPU_PASS",
            device_queries=0,
            calls=checks,
            tools=str(tools),
            isdpo_functions=len(sys.argv[3:]),
            gpu="GPU_RUNTIME_PENDING",
        )
    )
)
