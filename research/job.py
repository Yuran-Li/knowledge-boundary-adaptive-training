"""Internal ticket only. No global monkeypatches in the user's Python process."""

import sys, os, subprocess as sp, contextlib
from pathlib import Path

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here))
from src.kbat.common import read, write, check, sha, digest
from src.kbat.baseline import core, protocol_guard
from research import source, records


def validate_inventory(profile, ids, rows):
    from portable.vendor.gpu_probe import GPU_FAMILIES, same_model

    accepted = profile["devices"] if "devices" in profile else [profile["device"]]
    check(
        len(set(ids)) == len(rows) == len({r[2] for r in rows}) == 8
        and set(ids) == {r[0] for r in rows}
        and same_model(r[1] for r in rows)
        and all(GPU_FAMILIES[r[1]] in accepted and r[4] == "8.9" for r in rows),
        "platform mismatch",
    )


def inventory(profile, ids):
    import importlib.metadata as md

    raw = sp.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,driver_version,compute_cap",
            "--format=csv,noheader",
        ],
        text=True,
    )
    rows = [list(map(str.strip, x.split(","))) for x in raw.splitlines() if x.strip()]
    validate_inventory(profile, ids, rows)
    import torch, ctypes

    lib = ctypes.CDLL(
        str(
            Path(sys.prefix)
            / "lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12"
        )
    )
    runtime = ctypes.c_int()
    check(lib.cudaRuntimeGetVersion(ctypes.byref(runtime)) == 0, "CUDA runtime query")

    return dict(
        gpu=rows[0][1],
        count=len(rows),
        driver=rows[0][3],
        cuda=runtime.value,
        torch_cuda=torch.version.cuda,
        architecture=rows[0][4],
        topology=sp.check_output(["nvidia-smi", "topo", "-m"], text=True),
        versions={
            k: md.version(k)
            for k in ("torch", "vllm", "transformers", "peft", "tokenizers")
        },
        attention=os.environ.get("VLLM_ATTENTION_BACKEND", "UNKNOWN"),
        devices=ids,
    )


def main(attempt):
    o = read(attempt / "request.json")
    check(
        o["token"] == os.environ.get("KBAT_STAGE0C_JOB") == attempt.name
        and o["integrated"]
        and o["formal"] == (o["action"] == "formal")
        and o["confirmed"]
        and o["action"] in ("formal", "smoke"),
        "supervisor required",
    )
    site = o["platform"]
    root = Path(o["root"])
    ids = o["ids"]
    os.environ.update(
        KBAT_DATA_ROOT=o["assets"],
        KBAT_DEVICE_LOCKS=str(Path(o["assets"]) / "runs/locks"),
        PATH=str(Path(sys.executable).parent) + ":" + os.environ["PATH"],
    )
    check(
        source.inspect()["content"] == o["source"]
        and os.environ["CUDA_VISIBLE_DEVICES"] == ",".join(ids),
        "source or assignment drift",
    )
    c = records.config(o["model"], o["method"], o["suite"], site)
    check(digest(c) == o["plan_sha"], "science changed")
    isd = o["method"] in records.ISD_METHODS
    if isd:
        check(
            Path(sys.executable).is_file()
            and (root / "runtime/env/bin/python").is_file(),
            "missing I-SDPO closure",
        )
    if site == "vast" or isd:
        source.check_tools(root)
    if site == "vast":
        if o["action"] == "smoke":
            from research import accept

            accept.kitcheck(Path(o["gate_kit"]))
        sp.run(
            ["/usr/bin/python3", "-IB", here / "research/target.py", attempt, "gate"],
            check=True,
        )
    if o["action"] == "smoke":
        from research import smoke

        smoke.validate(o, c)
        if not isd:
            return smoke.bounded(attempt, o)
    env = inventory(c["platform"], ids)
    if isd:
        env["runtime"] = "Stage 0D restored"
        env["versions"] = __import__("json").loads(
            sp.check_output(
                [
                    root / "runtime/env/bin/python",
                    "-IB",
                    "-c",
                    "import json,importlib.metadata as m;print(json.dumps({k:m.version(k) for k in ('torch','vllm','transformers','peft','tokenizers')}))",
                ]
            )
        )
        env["runtime_sha"] = sha(root / "runtime/.ready")
    else:
        env["runtime"] = c["execution_runtime"]
    if c["model"] == core.G:
        env["attention"] = "FLASH_ATTN"
    write(attempt / "environment.json", env, True)
    if site == "lab":
        write(attempt / "gate.json", dict(platform=site, assigned=ids), True)
        write(attempt / "capacity.json", dict(binding=digest(env)), True)
    if isd:
        from src.kbat.devices import reserve

        with reserve(8) if site == "lab" else contextlib.nullcontext():
            return sp.call(
                [
                    "/usr/bin/python3",
                    "-IB",
                    here / "research/target.py",
                    attempt,
                    "isdpo",
                ]
            )
    cmd = [sys.executable, "-IB", here / "scripts/kbat.py"]
    if o["operation"] == "train":
        p = core.plan(c["model"], c["method"], o["name"])
        if o["resume"]:
            sys.path.insert(0, str(here / "portable"))
            from checkpoint import validate, verify_tensors

            d = Path(p["directory"])
            state = validate(d, p)
            verify_tensors(d, p, state)
        cmd += [
            "train",
            "--model",
            c["model"],
            "--method",
            c["method"],
            "--run-id",
            o["name"],
        ]
    else:
        check(sha(o["manifest"]) == o["manifest_sha"], "manifest changed")
        cmd += ["eval", "--model-manifest", o["manifest"], "--suite", o["suite"]]
    cmd += ["--resume" if o["resume"] else "--execute", "--approved-gpu"]
    write(attempt / "command.json", list(map(str, cmd)), True)
    check(not (attempt / "STOP").exists(), "stop requested")
    with (attempt / "result.json").open("x") as out:
        sp.run(cmd, cwd=here, stdout=out, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
