"""One offline, non-interactive integration command. All writes go to a fresh report."""

import os, subprocess, sys, tempfile, json, time, traceback, platform
from pathlib import Path
from importlib.metadata import version
from ..common import ROOT, read, write, check, commit, sha, digest, js
from .core import (
    private,
    integrity,
    cfg,
    inventory,
    archive,
    MODELS,
    METHODS,
    SUITES,
    Q,
    G,
)


def stamp():
    paths = [archive() / p for p in inventory()] + [
        archive() / "inventory.json",
        archive().parent / "reference-v1.json",
        archive().parent / "conflicts-v1.csv",
    ]
    paths += list((private() / "data/train" / cfg("common")["dataset"]).iterdir())
    for root in [
        ROOT / "cache/kbat1024",
        ROOT / "runs/train/1024",
        ROOT / "runs/eval/1024",
    ]:
        if root.exists():
            paths.extend(root.rglob("*"))

    def meta(p):
        s = p.stat()
        return [s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]

    return digest({str(p): meta(p) for p in paths})


def run():
    base = ROOT / "runs/integration"
    base.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(prefix="1024-", dir=base))
    print("CPU report", folder, file=sys.stderr, flush=True)
    result = dict(
        status="INCOMPLETE",
        GPU_RUNTIME="NOT_RUN",
        generated=0,
        regraded=0,
        trained=0,
        commit=commit(),
        directory=str(folder),
        checks={},
        environment=dict(
            python=sys.executable,
            version=platform.python_version(),
            packages={
                k: version(k)
                for k in [
                    "torch",
                    "numpy",
                    "tokenizers",
                    "orjson",
                    "transformers",
                    "vllm",
                    "peft",
                ]
            },
        ),
    )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        NVIDIA_VISIBLE_DEVICES="void",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        KBAT_DATA_ROOT=str(private()),
        KBAT_OFFLINE_PRIVATE=str(private()),
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TMPDIR=str(folder),
    )
    for k in ("PYTHONPATH", "PYTHONHOME", "KBAT_APPROVED_SCORER", "KBAT_ENGINE_CHILD"):
        env.pop(k, None)

    def invoke(label, *args, test=False):
        trace = folder / (label + ".trace.json")
        target = ROOT / ("tests/regression1024.py" if test else "scripts/kbat.py")
        cmd = [
            sys.executable,
            "-IB",
            str(ROOT / "scripts/isolated.py"),
            str(trace),
            str(target),
            *map(str, args),
        ]
        t = time.monotonic()
        with (folder / (label + ".log")).open("w") as err:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=err,
                env=env,
                cwd="/tmp",
            )
        out = folder / (label + ".json")
        if proc.returncode:
            err = (folder / (label + ".log")).read_text()
            if (
                "FileNotFoundError" in err
                or "No such file" in err
                or "missing required file" in err
            ):
                raise FileNotFoundError(label)
            raise ValueError(label + " failed. See " + str(folder / (label + ".log")))
        log = read(trace)
        check(
            log["cwd"] == "/tmp"
            and log["network"] == "seccomp"
            and log["cuda"] == ""
            and not log["denied"],
            "isolation " + label,
        )
        for module, path in log["modules"].items():
            if module.startswith("src.") and path and path != "None":
                check(Path(path).is_relative_to(ROOT / "src"), "outside import")
            check(
                module
                not in (
                    "vllm",
                    "src.kbat.baseline.runtime",
                    "src.kbat.baseline.worker",
                    "src.kbat.baseline.judge",
                    "src.kbat.baseline.native",
                    "src.kbat.baseline.reward",
                    "src.kbat.baseline.preflight",
                ),
                "unexpected runtime",
            )
        data = json.loads(proc.stdout)
        write(out, data, True)
        result["checks"][label] = dict(
            status="PASS",
            seconds=round(time.monotonic() - t, 2),
            sha=sha(out),
            trace_sha=sha(trace),
            command=cmd,
        )
        print(label, "PASS", file=sys.stderr, flush=True)
        return data

    try:
        result.update(
            implementation=integrity(),
            sources=cfg("data.lock")["sources"],
            target=read(ROOT / "configs/kbat1024/locks.json"),
            before=stamp(),
        )
        registry = invoke("registry", "models", "list")
        for model in MODELS:
            check(registry[model]["run_id"] == cfg(model)["run"], "registry")
            for method in METHODS:
                p = invoke(
                    model + "-" + method,
                    "train",
                    "--model",
                    model,
                    "--method",
                    method,
                    "--plan",
                )
                check(
                    (p["steps"], p["online"], p["uncommitted"]) == (64, 8192, 0), "plan"
                )
                check(
                    {k for k, v in p["differences"].items() if v["m1"] != v["m1-f"]}
                    == {"arm", "method_id", "kl_direction"},
                    "scientific drift",
                )
        report = invoke("replay", folder, test=True)
        result.update(report)
        result["differences"] = {
            m: read(folder / (m + "-m1.json"))["differences"] for m in MODELS
        }
        result["source_lock"] = sha(ROOT / "configs/kbat1024/data.lock.json")
        result["evaluation"] = {}
        anchors = {
            Q: [
                [533, 559, 566, 555],
                [274, 278, 281, 279],
                [39, 40, 32, 41],
                [40, 43, 40, 50],
            ],
            G: [
                [248, 260, 275, 262],
                [220, 236, 230, 227],
                [12, 10, 10, 11],
                [11, 11, 7, 9],
            ],
        }
        for model in MODELS:
            manifests = [folder / model / (m + ".json") for m in ("initial", *METHODS)]
            for suite in SUITES:
                label = model + "-" + suite
                opts = (
                    ["--plan"]
                    if suite == "level1"
                    else ["--cache-only", "--no-rescore"]
                )
                r = invoke(
                    label,
                    "eval",
                    "--model-manifest",
                    *manifests,
                    "--suite",
                    suite,
                    *opts,
                )
                result["evaluation"][label] = {
                    k: r[k]
                    for k in (
                        "logical",
                        "views",
                        "unknown",
                        "generation_gaps",
                        "scoring_gaps",
                        "verified_against",
                    )
                } | dict(pair_rows=len(r["pairs"]))
                check(
                    r["logical"] == (5920 if suite == "level1" else 96192)
                    and r["scoring_gaps"] == 0,
                    "evaluation counts",
                )
                if suite == "level1":
                    arms = [cfg(model)["initial_name"]] + [
                        cfg(model)["arms"][m] for m in METHODS
                    ]
                    hits = [
                        [
                            next(
                                v["Avg_total"]
                                for v in r["summary"]
                                if (v["bench"], v["budget"], v["scope"], v["arm"])
                                == (b, 8192, "own", a)
                            )
                            for a in arms
                        ]
                        for b in ("Omni", "MATH500", "AIME25", "AIME26")
                    ]
                    check(
                        hits == anchors[model]
                        and r["views"] == 11840
                        and len(r["pairs"]) == 384,
                        "pilot anchors",
                    )
                    result["evaluation"][label]["hits8"] = hits
                elif model == Q:
                    check(
                        (r["views"], r["unknown"], len(r["pairs"]))
                        == (192384, 244, 576),
                        "Level 2 audit",
                    )
                    omni = {
                        v["arm"]: v
                        for v in r["summary"]
                        if (v["bench"], v["budget"], v["scope"])
                        == ("Omni", 8192, "four_common")
                    }
                    check(
                        all(
                            omni[a]["Avg_n"] == 1499 and abs(omni[a]["Avg"] - n) < 0.006
                            for a, n in zip(
                                arms, [53.29, 55.79, 56.39, 55.40], strict=True
                            )
                        ),
                        "Omni common",
                    )
                    pair = next(
                        v
                        for v in r["pairs"]
                        if (
                            v["bench"],
                            v["budget"],
                            v["scope"],
                            v["metric"],
                            v["left"],
                            v["right"],
                        )
                        == ("Omni", 8192, "paired", "Avg", arms[2], arms[3])
                    )
                    check(
                        (pair["n"], pair["net_correct"], pair["net_covered"])
                        == (1500, 119, -6),
                        "paired counts",
                    )
                    result["evaluation"][label].update(
                        omni={a: v["Avg"] for a, v in omni.items()}, pair=pair
                    )
                else:
                    check(
                        r["views"] == 11840
                        and all(
                            len(v["missing"]) == 22568 for v in r["models"].values()
                        ),
                        "unsealed extension",
                    )
        check(
            result["before"] == stamp()
            and result["implementation"] == integrity()
            and result["commit"] == commit(),
            "production inputs changed",
        )
        result.update(status="CPU_PASS", unchanged=True)
    except Exception as exc:
        result.update(
            status=(
                "INCOMPLETE"
                if isinstance(exc, (FileNotFoundError, ModuleNotFoundError))
                else "FAIL"
            ),
            error=str(exc),
        )
        write(folder / "failure.log", traceback.format_exc())
    write(folder / "verification.json", result)
    brief = {
        k: result[k]
        for k in (
            "status",
            "GPU_RUNTIME",
            "commit",
            "directory",
            "generated",
            "trained",
            "regraded",
            "error",
        )
        if k in result
    }
    write(
        folder / "摘要.md",
        f"# KBAT 1024 CPU 回归\n\n{result['status']} · GPU_RUNTIME=NOT_RUN · {result['commit']}\n\n"
        + "\n".join("- " + k + " " + v["status"] for k, v in result["checks"].items())
        + "\n\n训练、生成与重新判卷均为零。Gemma L2 仅核验缺口。分支梯度不可由历史混合日志识别。\n",
    )
    print(js(brief))
    if result["status"] != "CPU_PASS":
        raise SystemExit(1)
