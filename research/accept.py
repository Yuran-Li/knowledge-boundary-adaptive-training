"""Offline checks on the integrated tree and the installed I-SDPO revision."""

import os, sys, subprocess as sp, tempfile, json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base), str(base / "tests")]
from research import source, records
from src.kbat.common import check, sha, read, write, digest
from src.kbat.baseline import core


def kitcheck(kit):
    check(
        sha(kit / "SHA256SUMS") in (source.OLD_KIT, source.CLEAN_KIT, source.ADA_KIT),
        "wrong kit",
    )
    for row in (kit / "SHA256SUMS").read_text().splitlines():
        h, f = row.split(None, 1)
        if f.endswith((".py", ".sh", "kbatctl", "PACKAGE.sha256", "SHA256SUMS")):
            check(sha(kit / f) == h, "kit script drift: " + f)


def fixed_receipt(target):
    # A v1 installation keeps its original verified platform. Never relabel it v2.
    source.check_tools(target)
    proof = read(target / ".stage1-cpu.json")
    tools = sha(target / "tools/portable/PACKAGE.sha256")
    check(
        proof["root"] == str(target)
        and proof["scope"] == "fresh"
        and proof["status"] == "CPU_JOINT_PASS"
        and proof["tools"] == source.PROBE_TOOLS[tools]
        and proof["deployment"] == source.LAYER_PAIRS[tools]
        and len(proof["receipts"]) == 6,
        "deployment/CPU receipt mismatch",
    )
    for name, expected in proof["receipts"].items():
        path = target / name
        check(
            path.resolve() == path
            and path.is_relative_to(target)
            and sha(path) == expected,
            "receipt drift " + name,
        )
    return proof


PROFILES = {
    "AVX2": "6ddfbf334bbf499126118666cfe534e1c76675b52da5c84280fd35b49e1bfbc3",
    "AVX512": "72c226217d153a153e0c879ca0865d10b45505a2f9bbc17c50d7b73993de098a",
}


def capability():
    import torch

    cap = torch.backends.cpu.get_cpu_capability()
    flags = [set(row.split(":", 1)[1].split()) for row in
             Path("/proc/cpuinfo").read_text().splitlines() if row.startswith("flags") and ":" in row]
    check(cap in PROFILES and flags and all("avx2" in f and
          ("avx512f" in f) == (cap == "AVX512") for f in flags),
          "unknown or inconsistent ATen CPU profile")
    return cap


def check_profile(target, proof, cap):
    import hashlib

    report, = [target / k for k in proof["receipts"] if k.endswith("/portable.json")]
    result = read(report)
    scope = report.parent / "scope.json"
    check(scope.resolve() == scope and sha(scope) == result["checks"]["scope"]["sha"],
          "scope receipt drift")
    measured = hashlib.sha256(json.dumps(read(scope)["synthetic"], sort_keys=True).encode()).hexdigest()
    check(measured == PROFILES[cap], "frozen synthetic profile mismatch: " + cap)
    return dict(capability=cap, sha256=measured)


def validate(target, kit):
    os.environ.update(
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_OPTIONAL_LOCKS="0",
        HOME=str(target / "home"),
        TMPDIR=str(target / "tmp"),
    )
    kitcheck(kit)
    source.check_tools(target)
    check(
        Path(sys.prefix) == target / "runtime/env",
        "use restored interpreter KBAT_PYTHON",
    )
    print(source.compatible(target, kit), flush=True)
    cap = capability()
    if not (target / ".stage1-cpu.json").exists():
        sp.run(["bash", kit / "cpu.sh", target], check=True)
    profile = check_profile(target, fixed_receipt(target), cap)
    temp = Path(tempfile.mkdtemp(dir=target / "tmp", prefix="integrated-"))
    env = dict(
        os.environ,
        KBAT_DATA_ROOT=str(target / "stage0c/private"),
        TMPDIR=str(temp),
        HOME=str(temp),
        CUDA_VISIBLE_DEVICES="",
        NVIDIA_VISIBLE_DEVICES="void",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    result = sp.check_output(
        [
            "/usr/bin/python3",
            "-IB",
            base / "research/isdpo/build.py",
            target,
            temp / "build",
        ],
        env=env,
        text=True,
    )
    info = json.loads(result)
    matched = json.loads(
        sp.check_output(
            [
                "/usr/bin/python3",
                "-IB",
                base / "research/isdpo/build.py",
                target,
                temp / "matched",
                "vast",
                "isdpo-kbat",
            ],
            env=env,
            text=True,
        )
    )
    info["matched"] = matched
    print(info, flush=True)
    sp.run([sys.executable, "-IB", __file__, target, temp], env=env, check=True)
    evidence = dict(
        source=source.inspect(),
        cpu_reference=profile,
        revision=info,
        components=read(temp / "evidence.json"),
        gpu="GPU_RUNTIME_PENDING",
        status="CPU_PASS",
    )
    write(temp / "verified.json", evidence, True)
    proof = target / "v2-cpu" / (evidence["source"]["commit"] + ".json")
    write(
        proof,
        dict(path=str(temp / "verified.json"), sha256=sha(temp / "verified.json")),
    )
    return dict(
        evidence=str(temp / "verified.json"),
        sha256=sha(temp / "verified.json"),
        **evidence
    )


def isolated(t, temp):
    import research_components as tests
    from portable.cpu_isolate import restrict

    abi = restrict(t, base, temp, readonly=True)
    plans = {}
    for m in records.METHODS:
        c = records.config(core.Q, m, "level1", "vast")
        if m not in records.ISD_METHODS:
            p = core.plan(core.Q, m)
            check(
                (p["order_sha"], p["config"], p["online"])
                == (c["order"], c["recipe"], 8192),
                "plan mismatch",
            )
        plans[m] = digest(c["recipe"])
    sp.run(
        [
            sys.executable,
            "-IB",
            base / "tests/frozen_isdpo_fixture.py",
            temp / "build/integrated",
            temp / "frozen",
        ],
        check=True,
    )
    for key in ("build", "matched"):
        sp.run(
            [
                sys.executable,
                "-IB",
                base / "tests/v2_cache.py",
                temp / key / "integrated",
            ],
            check=True,
        )
    import v2_numeric

    numeric = v2_numeric.test(
        temp / "build/integrated", temp / "matched/integrated", temp / "matched/bounded"
    )
    result = dict(
        numerical=numeric,
        frozen_receipt=sha(temp / "frozen/receipt_test.json"),
        landlock=abi,
        plans=plans,
        history=tests.history(None),
        fixtures=tests.fixtures(t, temp / "build/integrated"),
        routes=tests.all_routes(),
        kernels=tests.kernels(),
    )
    write(temp / "evidence.json", result, True)


if __name__ == "__main__":
    isolated(*map(Path, sys.argv[1:]))
