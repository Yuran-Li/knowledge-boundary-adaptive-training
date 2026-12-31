"""Offline only by default. No training CLI. Device diagnostics require an explicit target and authorization."""

import argparse, os, sys, platform, json, hashlib, socket, subprocess, time, tempfile, importlib.metadata as md
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from portable import require, checked, load, safe, dump, sha


def offline():
    os.umask(0o077)
    for k in (
        "HF_HUB_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_DATASETS_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "VLLM_NO_USAGE_STATS",
        "PYTHONDONTWRITEBYTECODE",
    ):
        os.environ[k] = "1"
    os.environ.update(
        WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    sys.dont_write_bytecode = True


def inspect_package(root, pin):
    require(
        __debug__ and root == HERE.parent and HERE == root / "code",
        "wrong package root",
    )
    file = HERE / "protocol.json"
    if pin:
        checked(file, pin)
    protocol = load(file)
    require(
        set(protocol["source"]) | {"protocol.json"} == {p.name for p in HERE.iterdir()},
        "source membership",
    )
    for n, h in protocol["source"].items():
        checked(HERE / n, h)
    deps = load(HERE / "dependencies.json")
    for k, h in deps.items():
        version = platform.python_version() if k == "python" else md.version(k)
        require(version == h, "version mismatch: " + k)
    d = root / "data"
    checked(d / "plan.json", protocol["data"])
    plan = load(d / "plan.json")
    checked(d / "consumption.json", plan["reference"])
    require(
        set(p.name for p in d.iterdir()) == {"inputs", "plan.json", "consumption.json"}
        and set(p.name for p in (d / "inputs").iterdir()) == set(plan["files"]),
        "input membership",
    )
    for name, h in plan["files"].items():
        checked(d / "inputs" / name, h)
    return sha(file)


def target(args, root, pin):
    require(
        args.host == socket.gethostname()
        and args.host.split(".")[0] != "brandon"
        and args.platform == "vast",
        "target identity",
    )
    require(
        args.root
        and Path(args.root).is_absolute()
        and args.pin == pin
        and args.model
        and Path(args.model).is_absolute(),
        "explicit root/lock/model",
    )
    model = safe(args.model)
    cfg = load(HERE / "model.json")
    require(
        model.name == cfg["revision"] and not model.is_relative_to(root / "data"),
        "snapshot revision",
    )
    for k, h in cfg["files"].items():
        checked(model / k, h)
    require(
        {p.name for p in model.iterdir() if p.suffix in (".safetensors", ".bin", ".py")}
        == {k for k in cfg["files"] if k.endswith(".safetensors")},
        "unexpected weight or code",
    )
    return model


def worker(args, dest, model, pin):
    import torch, runtime, g0
    from zero import Plan, Data

    start = time.monotonic()
    plan = Plan(HERE.parent / "data")
    data = Data(plan, "F3")
    samples = {}
    for rec in plan.lock["selected"]:
        r = next(z for z in data.batch(rec["step"]) if z["key"] == rec["key"])
        require(
            r["N"] == rec["N"]
            and r["mask_sha"] == rec["mask_sha"]
            and r["tokens_sha"] == rec["native_sha"],
            "sample lock",
        )
        samples[rec["sample"]] = r
    require(torch.cuda.device_count() == 1, "one logical device required")
    torch.cuda.reset_peak_memory_stats()
    net, *rest = runtime.setup(model)
    adapter = runtime.fingerprint(runtime.adapter(net))
    require(adapter == data.cfg["initial"], "LoRA mismatch")
    dump(
        dest / "model_receipt.json",
        dict(
            host=args.host,
            model=runtime.BASE["id"],
            revision=runtime.BASE["revision"],
            pin=pin,
            adapter=adapter,
            seconds=time.monotonic() - start,
            peak=g0.peak(torch.device("cuda")),
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
        ),
    )
    if args.mode == "_probe_worker":
        import probe_bench

        probe_bench.run(net, HERE.parent / "data", dest)
        return
    g0.run(
        net,
        samples,
        plan.lock["fixed_points"],
        plan.lock["tolerances"],
        dest,
        args.benchmark_kv,
    )
    del net, rest
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def run():
    offline()
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode",
        choices=[
            "preflight",
            "dry-run",
            "self-test",
            "g0-synthetic",
            "g0-real",
            "_worker",
            "kv-check",
            "probe-check",
            "_probe_worker",
        ],
        default="preflight",
        nargs="?",
    )
    for field in ("root", "host", "platform", "model", "pin", "authorize", "output"):
        p.add_argument("--" + field)
    p.add_argument("--seconds", type=int)
    p.add_argument("--benchmark-kv", action="store_true")
    p.add_argument("--probe-engine", choices=("reference", "kv"))
    a = p.parse_args()
    require(not a.probe_engine or a.mode == "dry-run", "engine choice requires dry-run")
    require(not a.benchmark_kv or a.mode in ("g0-real", "_worker"), "G0 only")
    root = safe(a.root or HERE.parent)
    mode = a.mode
    paired = mode in ("probe-check", "_probe_worker")
    child = mode in ("_worker", "_probe_worker")
    real = paired or mode in ("g0-real", "_worker")
    approval = "PROBE_KV_PAIRED_STEP1" if paired else "G0_ONE_GPU_NO_UPDATE"
    if real and not (
        a.root
        and a.host
        and a.platform
        and a.model
        and a.pin
        and a.authorize == approval
        and a.seconds
    ):
        print("Incomplete target or missing authorization. Offline preflight only.")
        mode = "preflight"
    if not child or mode == "preflight":
        os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void")
    pin = inspect_package(root, a.pin)
    if mode == "preflight":
        bound = bool(a.model and a.host and a.platform and a.pin and a.root)
        if bound:
            target(a, root, pin)
        print(
            "CPU preflight PASS",
            pin,
            "model hashes matched" if bound else "external model PENDING",
        )
        return
    if real:
        require(0 < a.seconds <= 1800, "diagnostic limit")
        if child:
            require(
                os.environ.get("ZERO_G0_PARENT") == str(os.getppid()) and a.output,
                "managed diagnostic only",
            )
            dest = safe(a.output)
            require(
                dest.parent == root / "runs"
                and load(dest / "request.json")["pid"] == os.getppid()
                and load(dest / "request.json")["authorization"] == approval,
                "parent receipt",
            )
            model = target(a, root, pin)
            worker(a, dest, model, pin)
            return
        # The parent never imports a device runtime; only a successful child may report measurements.
        require(
            a.host == socket.gethostname()
            and a.host.split(".")[0] != "brandon"
            and a.platform == "vast",
            "unauthorized host",
        )
        gpu = original_visibility
        require(
            gpu and "," not in gpu and (gpu.isdigit() or gpu.startswith("GPU-")),
            "one assigned visible GPU",
        )
        require(a.output is None, "output automatically allocated")
        dest = new_run(root, mode)
        dump(
            dest / "request.json",
            dict(
                pid=os.getpid(),
                host=a.host,
                pin=pin,
                seconds=a.seconds,
                authorization=approval,
                **({"max_updates": 2} if paired else {"updates": 0}),
            ),
        )
        child_env = dict(
            os.environ,
            ZERO_G0_PARENT=str(os.getpid()),
            CUDA_VISIBLE_DEVICES=gpu,
            NVIDIA_VISIBLE_DEVICES=original_nvidia,
        )
        start = time.monotonic()
        rc = None
        args = [
            sys.executable,
            "-IB",
            str(HERE / "entry.py"),
            "_probe_worker" if paired else "_worker",
            *sys.argv[2:],
            "--output",
            str(dest),
        ]
        proc = subprocess.Popen(args, env=child_env)
        try:
            rc = proc.wait(timeout=max(1, a.seconds - 5))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            dump(
                dest / "release.json",
                dict(
                    child=proc.pid,
                    exit=proc.returncode,
                    exited=proc.poll() is not None,
                    wall_s=time.monotonic() - start,
                    updates=(2 if rc == 0 else None) if paired else 0,
                    finished=rc == 0,
                ),
            )
        require(rc == 0, "Diagnostic child failed; see receipt")
        print(
            "Diagnostic child released; inspect equivalence before any further decision",
            dest,
        )
        return
    dest = new_run(root, mode)
    import torch

    torch.set_num_threads(1)
    from zero import Plan, ARMS
    from verify import static, numerics, recovery, synthetic_probe

    plan = Plan(root / "data", probe_engine=a.probe_engine or "reference")
    if mode == "kv-check":
        from kv_check import validate

        with tempfile.TemporaryDirectory(dir=dest) as scratch:
            dump(dest / "kv-check.json", validate(plan, Path(scratch)))
        print("CPU paired KV check PASS")
    if mode == "dry-run":
        from zero import Data

        dump(
            dest / "execution.json", {arm: Data(plan, arm).probe_engine for arm in ARMS}
        )
    assert not torch.cuda.is_initialized()
    if mode in ("dry-run", "self-test"):
        report = static(plan)
        dump(dest / "static.json", report)
        print(
            "six-arm dry-run PASS",
            report["questions"],
            report["changed_answers"],
            flush=True,
        )
    if mode in ("g0-synthetic", "self-test"):
        syn = dest / "synthetic_only"
        syn.mkdir(mode=0o700)
        report = synthetic_probe(plan, syn)
        dump(syn / "equivalence.json", report)
        print("synthetic G0 PASS", flush=True)
    if mode == "self-test":
        dump(syn / "numerical.json", numerics(plan, syn))
        for arm in ARMS:
            recovery(plan, arm, syn)
    assert not torch.cuda.is_initialized()
    dump(
        dest / "result.json",
        dict(mode=mode, protocol=pin, status="PASS", real_steps=0, gpu=0),
    )
    print(dest)


def new_run(root, mode):
    base = safe(root / "runs")
    base.mkdir(mode=0o700, exist_ok=True)
    dest = Path(tempfile.mkdtemp(dir=base, prefix=mode + "-"))
    tmp = dest / "tmp"
    tmp.mkdir(mode=0o700)
    os.environ.update(
        TMPDIR=str(tmp),
        XDG_CACHE_HOME=str(tmp),
        TORCH_HOME=str(tmp),
        TRITON_CACHE_DIR=str(tmp),
        CUDA_CACHE_PATH=str(tmp),
    )
    tempfile.tempdir = str(tmp)
    return dest


if __name__ == "__main__":
    original_visibility = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    original_nvidia = os.environ.get("NVIDIA_VISIBLE_DEVICES", "all")
    run()
