"""Subprocess-only offline audit. No changes to mounts or other processes."""

import json, os, sys, runpy, atexit, ctypes, errno
from pathlib import Path

root = Path(__file__).resolve().parents[1]
audit = Path(sys.argv[1])
target = Path(sys.argv[2]).resolve()
sys.argv = sys.argv[2:]
sys.path[:0] = [str(root), str(root / "tests")]
access = set()
denied = []
private_root = os.environ.get("KBAT_OFFLINE_PRIVATE")
allowed = (
    tuple(str(Path(private_root) / d) + "/" for d in ("data", "models", "third_party"))
    if private_root
    else ()
)


def hook(event, args):
    if (
        event in ("open", "os.listdir", "os.scandir")
        and args
        and isinstance(args[0], (str, bytes))
    ):
        p = os.path.abspath(os.fsdecode(args[0]))
        if (
            (
                p.startswith(str(root.parent) + "/")
                and not p.startswith(str(root) + "/")
                and p != str(root)
                and not p.startswith(allowed)
            )
            or (private_root and ("/runs/research/" in p or "/adjudication/" in p))
            or "/kbat-runs/" in p
            or "/solvability_baseline/" in p
            or p.startswith("/dev/nvidia")
        ):
            denied.append(p)
            raise PermissionError("outside project " + p)
        if event == "open":
            if (
                private_root
                and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
                and (p.startswith(allowed) or p.startswith(str(root) + "/"))
                and not p.startswith(str(audit.parent) + "/")
            ):
                denied.append(p)
                raise PermissionError("production write blocked")
            access.add(p)
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        denied.append(event)
        raise PermissionError("network disabled")
    if event == "subprocess.Popen" and Path(args[0]).name in (
        "nvidia-smi",
        "sbatch",
        "srun",
        "qsub",
        "curl",
        "wget",
    ):
        denied.append(args[0])
        raise PermissionError("forbidden command")


def isolate():
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x7FFF0000))
    if not ctx:
        raise RuntimeError("seccomp unavailable")
    for name in (b"connect", b"sendto", b"sendmsg", b"sendmmsg"):
        num = lib.seccomp_syscall_resolve_name(name)
        if num < 0 or lib.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, num, 0):
            raise RuntimeError("seccomp rule")
    if lib.seccomp_load(ctx):
        raise RuntimeError("network filter")
    lib.seccomp_release(ctx)
    sys.addaudithook(hook)


@atexit.register
def log():
    modules = {
        k: str(getattr(m, "__file__", ""))
        for k, m in sys.modules.items()
        if k.startswith("src.")
        or k
        in [
            "torch",
            "transformers",
            "tokenizers",
            "orjson",
            "numpy",
            "vllm",
            "cpu_regression",
        ]
    }
    audit.write_text(
        json.dumps(
            dict(
                cwd=os.getcwd(),
                executable=sys.executable,
                files=sorted(access),
                denied=denied,
                modules=modules,
                network="seccomp",
                cuda=os.environ.get("CUDA_VISIBLE_DEVICES"),
            )
        )
    )


isolate()
runpy.run_path(str(target), run_name="__main__")
