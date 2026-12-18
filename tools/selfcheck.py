"""Offline CPU tests only. No rollout, grading of study records or model weights."""
from pathlib import Path
import ast
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/numina15_boundary_r2"
P = EXP / "guidance_learning_pilot"
FOLDERS = ("phase5a_kbat", "phase5b_no_sft", "phase6a_guidance_credit")
HISTORY = Path(os.environ["KBAT_HISTORY"]).resolve()
assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
assert not any(Path(p).resolve().is_relative_to(HISTORY) for p in sys.path)
sys.path.insert(0, str(ROOT))


def execute(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def check_tests(folder):
    suite = unittest.defaultTestLoader.discover(str(folder))
    assert suite.countTestCases() > 0
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)


def stage(name):
    d = P / name
    sys.path.insert(0, str(d))
    import data5 as data
    import routing
    import objectives
    import evaluation5
    import torch
    import trainer5
    import run5
    import dynamic_k8
    assert Path(run5.__file__).resolve() == d / "run5.py"
    assert Path(dynamic_k8.__file__).resolve() == EXP / "scripts/dynamic_k8.py"
    assert (d / "grade_numina5.py").is_file() and (d / "launch_eval.sh").is_file()
    seal = json.loads((data.R1_INPUTS / "freeze.json").read_text())
    assert data.base.digest(d / "config.yaml") == seal["config"]
    assert data.base.digest(data.R1_INPUTS / "cache/order.json") == seal["order"]
    assert data.base.digest(Path(os.environ["KBAT_DATA"])) == seal["manifest"]
    expected = {"routing": d, "objectives": d, "trainer5": d, "generate5": d,
                "checkpoint5": d, "evaluation5": d, "data5": d,
                "train": data.P2, "settings": data.P2, "common": P, "reward": EXP / "scripts",
                "prompt": EXP / "scripts", "evaluate4b": data.P4}
    for key, parent in expected.items():
        origin = Path(sys.modules[key].__file__).resolve()
        assert origin == parent / (key + ".py"), (key, origin)
    assert data.P2.resolve().is_relative_to(ROOT)
    assert data.ARCHIVE.resolve().is_relative_to(HISTORY)
    for path in (data.SHARED_R1, data.R1_INPUTS / 'freeze.json', data.ARCHIVE / 'phase2_learning_comparison_461/smoke_verified.json'):
        assert path.is_file()
    assert data.config()["G"] == 8 and data.config()["batch"] == 8
    assert data.config()["cap"] == 4096 and data.MODEL == os.environ["KBAT_MODEL"]
    assert data.SHARED_R1 == Path(os.environ["KBAT_SHARED_R1"])
    assert list(evaluation5.seeds("Zero")) == list(range(2042, 2050))
    assert list(evaluation5.seeds("Mixed")) == list(range(32000, 32004))
    assert list(evaluation5.seeds("Omni")) == list(range(31000, 31008))
    for n, action in ((0, "OPSD"), (1, "RLVR"), (8, "SKIP")):
        assert routing.action([1] * n + [0] * (8 - n), 0)[1] == action
    assert routing.action([0] * 8, 1)[1] == ("SFT" if name == FOLDERS[0] else "OPSD")
    print(name, "local modules, G8 and evaluation seeds OK", flush=True)
    if name == FOLDERS[0]:
        check_tests(d / "tests")
    if name == FOLDERS[1]:
        import compare
        assert Path(sys.modules["analysis5"].__file__).resolve() == P / FOLDERS[0] / "analysis5.py"
    if name == FOLDERS[2]:
        import check6
        from contextlib import redirect_stdout
        from unittest.mock import patch
        import io
        import training_audit
        import gpu_test
        for m in (training_audit, gpu_test, check6):
            assert Path(m.__file__).resolve().parent == d
        assert evaluation5.adapter("C2").joinpath("adapter_model.safetensors").is_file()
        assert evaluation5.adapter("D2").is_relative_to(d)
        queue = runpy.run_path(str(d / "tests/test_queue.py"))
        with tempfile.TemporaryDirectory() as tmp, patch.object(run5, "OUT", Path(tmp)), \
                patch.object(run5.time, "sleep"), redirect_stdout(io.StringIO()):
            queue["tests"](Path(tmp))
        print("D2 mock queue and contention checks OK")
        assert Path(check6.old.__file__).resolve() == P / FOLDERS[1] / "objectives.py"
        assert check6.d is objectives and check6.old is not objectives
        print("D2", check6.checks(), check6.tiny_test())
        runpy.run_path(str(d / "tests/test_analysis.py"), run_name="__main__")
    assert not torch.cuda.is_initialized()
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and Path(file).is_absolute():
            assert not Path(file).resolve().is_relative_to(HISTORY), file


def check_grader():
    folder = EXP / "scripts"
    # This is the historical synthetic unit fixture, including its known exception.
    code = "import sys, runpy; sys.path.insert(0,sys.argv[1]);runpy.run_path(sys.argv[2],run_name='__main__')"
    done = subprocess.run([sys.executable, "-IB", "-c", code, str(folder), str(folder / "grader_preflight.py")],
                          text=True, stdout=subprocess.PIPE)
    rows = json.loads(done.stdout)
    exceptions = [q["test"] for q in rows if not q["passed"]]
    assert len(rows) == 15 and exceptions == ["wrong_alternatives_unboxed"] and done.returncode == 1
    print("Numina synthetic verifier 14/15. Known mismatch:", exceptions, flush=True)
    from src.recovery_matrix import math_regrade as m
    assert Path(m.__file__).resolve().is_relative_to(ROOT)
    assert m.REFERENCE_FIXES and m.REVIEW["dataset_revision"] == m.DATASET_REVISION
    code = """import sys, pathlib
sys.path.insert(0,sys.argv[1])
import verify_worker, math_verify
assert pathlib.Path(verify_worker.__file__).resolve().parent == pathlib.Path(sys.argv[1])
assert pathlib.Path(math_verify.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[2]).resolve())
print("External pinned verifier origin OK")"""
    execute(os.environ["KBAT_VERIFY_PYTHON"], "-IB", "-c", code, str(folder), os.environ["KBAT_VERIFIER"])


def record_test():
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, KBAT_RUNS=tmp)
        argv = [sys.executable, "-IB", str(ROOT / "tools/record_run.py"), "--arm", "D2", "--cpu",
                "--run-id", "fixture", "--", "bash", "reproduce.sh", "private-argument"]
        execute(*argv, env=env, stdout=subprocess.DEVNULL)
        target = Path(tmp) / "fixture/run.json"
        body = target.read_text()
        receipt = json.loads(body)
        assert "private-argument" not in body and receipt["config"]["G"] == 8
        assert receipt["commit"] == subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        assert subprocess.run(argv, env=env, stderr=subprocess.DEVNULL).returncode != 0
        assert target.read_text() == body
        print("Run receipt, argument redaction and collision checks OK", flush=True)


def static():
    import yaml
    tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"]).decode().strip("\0").split("\0")
    for rel in tracked:
        path = ROOT / rel
        assert not path.is_symlink() and path.resolve().is_relative_to(ROOT)
        if path.suffix == ".py":
            tree = ast.parse(path.read_text(), filename=rel)
            compile(tree, rel, "exec")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("src."):
                    module = ROOT.joinpath(*node.module.split("."))
                    if (module / "__init__.py").is_file():
                        for alias in node.names:
                            assert (module / (alias.name + ".py")).is_file(), (rel, alias.name)
                    else:
                        assert module.with_suffix(".py").is_file(), (rel, node.module)
        if path.suffix == ".sh":
            execute("bash", "-n", str(path))
        if path.suffix == ".json":
            json.loads(path.read_text())
        if path.suffix == ".yaml":
            yaml.safe_load(path.read_text())
    for probe in ["configs/paths.local.env", "data/example.parquet", "runs/r/run.json",
                  "experiments/a/formal/arm/latest.pt", "examples/rollouts.jsonl", "models/m.safetensors"]:
        execute("git", "-C", str(ROOT), "check-ignore", "-q", "--no-index", probe)
    print("Static and ignore checks OK", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        assert sys.argv[1] in FOLDERS
        stage(sys.argv[1])
    else:
        static()
        execute(sys.executable, "-IB", str(ROOT / "tools/verify_distributions.py"))
        record_test()
        check_tests(ROOT / "tests")
        check_grader()
        execute(sys.executable, "-B", str(P / "phase6b_eaft/test_cpu.py"))
        execute(sys.executable, "-B", str(P / "phase7a_auxiliary/test_g2.py"))
        for name in FOLDERS:
            execute(sys.executable, "-IB", str(Path(__file__).resolve()), name)
        print("CPU checks complete. GPU and full runs untested.")
