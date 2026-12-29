"""Project device gates into a *new*, already verified clean v2 staging copy."""

import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = "36f04434afb899e2499cc131349d14ac70935bb015faa9289ea33bda25d1d0c3"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unexpected device gate boundary: " + old[:60])
    return text.replace(old, new)


def manifest(data, updates):
    rows = data.decode().splitlines()
    if not updates.keys() <= {line[66:] for line in rows}:
        raise ValueError("unexpected manifest members")
    return "".join(
        updates.get(row[66:], row[:64]) + row[64:] + "\n" for row in rows
    ).encode()


def archive(path, files, package=None):
    # Keep every unrelated member byte-identical, including the original Git pack.
    with tarfile.open(path) as src:
        data = {m.name: src.extractfile(m).read() for m in src if m.isfile()}
    for name, value in files.items():
        if "portable/" + name not in data:
            raise ValueError(name)
        data["portable/" + name] = value
    key = "portable/PACKAGE.sha256"
    data[key] = package or manifest(data[key], {k: digest(v) for k, v in files.items()})
    out = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
            for name, body in data.items():
                info = tarfile.TarInfo(name)
                info.size = len(body)
                info.mode = 0o700 if name.endswith(("/kbatctl", ".sh")) else 0o600
                tar.addfile(info, io.BytesIO(body))
    return out.getvalue()


def project(stage):
    stage = Path(stage)
    if (
        stage.resolve() != stage
        or (stage.parent / "REVISION").exists()
        or sha(stage / "SHA256SUMS") != ORIGINAL
    ):
        raise ValueError("use a fresh unpublished clean v2 assembly")
    changed = {}

    def put(path, body):
        if path.resolve() != path or path.stat().st_nlink != 1:
            raise ValueError("linked kit member")
        if path.suffix == ".py":
            compile(body, str(path), "exec")
        path.write_bytes(body)
        changed[path] = digest(body)

    def seal(path):
        updates = {
            str(p.relative_to(path.parent)): h
            for p, h in changed.items()
            if p.is_relative_to(path.parent)
        }
        put(path, manifest(path.read_bytes(), updates))

    kit = stage / "kit"
    pkg = kit / "platform"
    tools = stage / "portable"
    vendor = kit / "base/inputs/stage0a/scripts"
    src = ROOT / "portable"
    early = (ROOT / "research/stage1/preflight.py").read_bytes()
    probe = (src / "vendor/gpu_probe.py").read_text()
    if (
        probe[probe.index("GPU_FAMILIES =") : probe.index("def echo(")].encode()
        not in early
    ):
        raise ValueError("early preflight model list drift")
    put(stage / "preflight.py", early)
    # Only the private copy inside this kit changes. Environment artifacts remain pinned.
    for name in ("preflight.py", "gpu_probe.py"):
        put(vendor / name, (src / "vendor" / name).read_bytes())
    f = vendor / "verify_environment_gpu.sh"
    put(f, change(f.read_text(), "8x L40S", "8x L40S or 8x RTX 6000 Ada").encode())
    old = sha(vendor / "SHA256SUMS")
    seal(vendor / "SHA256SUMS")
    f = kit / "base/scripts/entry.py"
    put(f, change(f.read_text(), old, sha(vendor / "SHA256SUMS")).encode())
    base_manifest = kit / "base/SHA256SUMS.qwen"
    previous = sha(base_manifest)
    seal(base_manifest)
    current = sha(base_manifest)
    f = tools / "cli.py"
    put(f, change(f.read_text(), previous, current).encode())

    # Preserve Stage 1's extra kernels and capacity binding, and 0D's helper-only overlay.
    def splice(name, start, stop):
        f = tools / name
        original = f.read_text()
        fresh = (src / name).read_text()
        put(
            f,
            (
                original[: original.index(start)]
                + fresh[fresh.index(start) : fresh.index(stop)]
                + original[original.index(stop) :]
            ).encode(),
        )

    splice("hardware.py", "def inspect_cards(", "def cuda_mapping(")
    splice(
        "vendor/gpu_probe.py",
        "from multiprocessing import",
        " if sys.argv[1]=='inventory':",
    )
    put(tools / "vendor/preflight.py", (src / "vendor/preflight.py").read_bytes())
    splice("isd_adapt.py", "from isd_assets import", "    def stress(s):")
    splice("isd_adapt.py", "    p['topology']=", "    p['unit']=")
    seal(tools / "PACKAGE.sha256")

    c = {
        n: (src / n).read_bytes()
        for n in ("hardware.py", "vendor/preflight.py", "vendor/gpu_probe.py")
    }

    # Both archives contain their own edition of cli.py. Preserve each edition.
    def cli(archive_name):
        with tarfile.open(pkg / archive_name) as tar:
            text = tar.extractfile("portable/cli.py").read().decode()
        return change(text, previous, current).encode()

    c["cli.py"] = cli("kbat-stage0c.tar.gz")
    d = {
        "isd_adapt.py": (tools / "isd_adapt.py").read_bytes(),
        "cli.py": cli("stage0d.tar.gz"),
    }
    if any(
        current.encode() not in body
        for body in (c["cli.py"], d["cli.py"], (src / "cli.py").read_bytes())
    ):
        raise ValueError("restored launcher mismatch")
    f = pkg / "PACKAGE.sha256"
    put(f, manifest(f.read_bytes(), {n: digest(b) for n, b in (c | d).items()}))
    f = pkg / "kbat-stage0c.tar.gz"
    put(f, archive(f, c))
    f = pkg / "stage0d.tar.gz"
    put(f, archive(f, d, (pkg / "PACKAGE.sha256").read_bytes()))
    old = sha(kit / "SHA256SUMS")
    seal(kit / "SHA256SUMS")
    f = stage / "cpu.sh"
    put(f, change(f.read_text(), old, sha(kit / "SHA256SUMS")).encode())
    for name in ("FINAL_VAST_DEPLOYMENT_GUIDE.md", "STAGE1_CODEX_INSTRUCTIONS.md"):
        f = stage / name
        put(
            f,
            (
                "# 历史说明，勿直接执行旧控制器\n\n"
                "本包支持同型号八卡 NVIDIA L40S 或 NVIDIA RTX 6000 Ada Generation。"
                "请按外层 code/<REVISION>/docs/integration 中的部署及 Stage 1 指令使用顶层 kbatctl。\n\n"
                + f.read_text()
            ).encode(),
        )
    seal(stage / "SHA256SUMS")
    return {str(p.relative_to(stage)): h for p, h in changed.items()}


if __name__ == "__main__":
    print(json.dumps(project(sys.argv[1]), indent=2))
