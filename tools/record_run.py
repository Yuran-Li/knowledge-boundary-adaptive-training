"""Write an isolated run receipt. Never execute the recorded command."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("experiments/numina15_boundary_r2")
PILOT = BASE / "guidance_learning_pilot"
ARMS = {"shared": "phase5a_kbat", "A": "phase5a_kbat", "B": "phase5a_kbat",
        "C": "phase5b_no_sft", "D2": "phase6a_guidance_credit", "E2": "phase6b_eaft", "G2": "phase7a_auxiliary"}
RUN_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}")
CONFIG_KEYS = {"rank", "alpha", "dropout", "epochs", "batch", "G", "lr", "betas",
               "eps", "weight_decay", "clip", "lambda_opsd", "lambda_sft", "lambda_ret",
               "kl_coef", "temperature", "top_p", "top_k", "cap", "seed", "periodic", "diag_every"}


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def environment(cpu):
    packages = {}
    for name in ("torch", "peft", "vllm", "transformers", "flash-attn", "math-verify", "ray"):
        try:
            packages[name] = md.version(name)
        except md.PackageNotFoundError:
            packages[name] = "unknown"
    gpu = "unknown"
    if not cpu and shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
                text=True, timeout=6, stderr=subprocess.DEVNULL).splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    return {"platform": platform.system(), "arch": platform.machine(), "cpu_count": os.cpu_count(),
            "python": platform.python_version(), "packages": packages, "visible_host_gpu_inventory": gpu}


def command_summary(argv):
    # Do not store free-form payloads, environment values or positional parameters.
    literal = {"bash", "python", "python3", "launch_train.sh", "reproduce.sh", "tools/e2.sh", "tools/g2.sh", "calibrate",
               "run5.py", "full", "cpu", "analysis", "-B", "-Bu"}
    return [s if s in literal else "[redacted]" for s in argv]


def expand(tree):
    # Resolve only the reviewed variables in copied configs, never execute templates.
    pattern = re.compile(r"\$\{(KBAT_[A-Z_]+|HF_HOME)\}")
    def resolve(m):
        key = m.group(1)
        value = str(tree) if key in {"KBAT_ROOT", "KBAT_RUN_DIR"} else os.environ.get(key, "")
        if not value.startswith("/") or not re.fullmatch(r"[a-zA-Z0-9_./+-]+", value):
            raise ValueError(f"Set a plain absolute path for {key}")
        return value
    for rel in git("ls-files", "experiments").splitlines():
        path = tree / rel
        if path.suffix not in {".json", ".yaml"}:
            continue
        text = path.read_text()
        resolved = pattern.sub(resolve, text)
        if text != resolved:
            path.write_text(resolved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--parent-sha256", default="unknown")
    parser.add_argument("--cpu", action="store_true", help="do not query GPU inventory")
    parser.add_argument("--worktree", action="store_true", help="create a detached worktree and resolve path templates")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not RUN_ID.fullmatch(args.run_id):
        parser.error("invalid run ID")
    if args.parent_sha256 != "unknown" and not re.fullmatch("[0-9a-f]{64}", args.parent_sha256):
        parser.error("expected parent digest")
    base = Path(os.environ["KBAT_RUNS"]).resolve()
    if not os.environ["KBAT_RUNS"] or not Path(os.environ["KBAT_RUNS"]).is_absolute():
        parser.error("KBAT_RUNS must be absolute")
    for protected in [ROOT, Path(os.environ["KBAT_HISTORY"]).resolve()]:
        if base.is_relative_to(protected):
            parser.error("run root must be outside source and archive")
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=normal"))
    if dirty:
        print("WARNING: uncommitted changes. Use a clean commit for formal runs.", file=sys.stderr)
        if args.worktree:
            parser.error("refusing to omit uncommitted changes from an isolated worktree")
    cfg_path = PILOT / ARMS[args.arm] / "config.yaml"
    raw = (ROOT / cfg_path).read_bytes()
    cfg = json.loads(raw)
    meta = json.loads((ROOT / BASE / "configs/protocol.json").read_text())
    if not re.fullmatch("[0-9a-f]{40}", meta["revision"]):
        parser.error("invalid dataset revision")
    run = base / args.run_id
    run.mkdir(mode=0o700, parents=True, exist_ok=False)
    receipt = dict(run_id=args.run_id, arm=args.arm, utc=datetime.now(timezone.utc).isoformat(),
                   commit=commit, dirty=dirty, config_file=str(cfg_path),
                   config_sha256=hashlib.sha256(raw).hexdigest(),
                   config={k: v for k, v in cfg.items() if k in CONFIG_KEYS and
                           all(type(x) in (int, float) for x in (v if isinstance(v, list) else [v]))},
                   dataset_revision=meta["revision"], parent_sha256=args.parent_sha256,
                   seed=cfg.get("seed"), training_rollout_seed="1000000 + (round0 * 250 + batch0) * 64 + slot",
                   eval_seeds={"Zero": [2042, 2049], "Mixed/All-correct": [32000, 32003],
                               "Omni Validation": [31000, 31007]},
                   environment=environment(args.cpu), command=command_summary(args.command))
    if args.arm == "D2":
        receipt["eval_seeds"]["paired supplement"] = [32004, 32007]
    if args.worktree:
        tree = run / "workspace"
        git("worktree", "add", "--detach", str(tree), commit)
        expand(tree)
        receipt["workspace"] = "workspace"
    with (run / "run.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
    print(run)


if __name__ == "__main__":
    main()
