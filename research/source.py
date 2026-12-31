"""Standalone single-commit snapshots. Never include the developer's .git/config or working files."""

import os, sys, subprocess as sp, ast, hashlib, re
from pathlib import Path
from src.kbat.common import check, ROOT, sha, read, digest, write
from .records import CFG

ZERO_PROTOCOL = "2052c3fb95b192579e37738b9198751c9846529ee5fd85e3dc6873f4a6622c2d"
OLD_KIT = "61ce502c8b5c1c6c6ace8e55c3b7e2ec5800a05ecc1b59f592418720d1b1524c"
CLEAN_KIT = "36f04434afb899e2499cc131349d14ac70935bb015faa9289ea33bda25d1d0c3"
ADA_KIT = "e1d6efc0c3b600d44f23cf61b5664bcf88c84719038859312f1a51f29e7e394c"
ADA_TOOLS = "4bcdba31aaead1600636d02700f42a6791b5f534628faaa71a1c0f68f6f71207"
LAYER_PAIRS = {
    ADA_TOOLS: "52561d23e4205d073ce1e6c7b0338750a7fbe499b8c8334ae727395a28e94e99",
    "389f4585181ed5f5e99372a5eac20940e1b7096a59971071e286b0e98b68b3ea": "fc2d6e3e5c2a272d7e5d0450c05840550e5e996c169dc856c9a307924326d898",
    "d87cbab11001009f25d246432cdca31ed09d50f0af52f2c8c75b81ac1fc94ba2": "1df6d086b71667daea795eb614d3487d944f8144841e8bce8b8a8731f4c18ab8",
}


def git(repo, *args, stdin=None):
    return sp.check_output(
        ["git", "--no-optional-locks", "-C", repo, *args], input=stdin
    )


def describe(repo=ROOT):
    rev = git(repo, "rev-parse", "HEAD").decode().strip()
    return dict(
        commit=rev,
        branch=git(repo, "branch", "--show-current").decode().strip() or "DETACHED",
        content=hashlib.sha256(git(repo, "ls-tree", "-r", "-z", rev)).hexdigest(),
        dirty=bool(git(repo, "status", "--porcelain", "-uall")),
    )


def inspect(repo=ROOT):
    source = describe(repo)
    check(
        not source["dirty"],
        "dirty Git tree: commit selected source first, or choose a clean fixed checkout",
    )
    allowed = read(repo / "configs/research/compatibility.json")
    for name, v in allowed["pins"].items():
        check(
            sha(repo / name) == v,
            "environment/assets or protocol change requires review: " + name,
        )
    for name, expected in read(repo / "configs/kbat1024/locks.json").items():
        check(sha(repo / name) == expected, "frozen implementation drift: " + name)
    tracked = set(git(repo, "ls-files", "-z").decode().split("\0"))
    # The portable Zero runtime imports its signed-off siblings as top-level
    # modules. Only recognize files pinned inside that exact execution root.
    zero = repo / "research/rq3_zero/code"
    siblings = set()
    if "research/rq3_zero/code/protocol.json" in tracked:
        lock = zero / "protocol.json"
        check(lock.resolve() == lock and sha(lock) == ZERO_PROTOCOL, "Zero protocol drift")
        for leaf, expected in read(lock)["source"].items():
            path = zero / leaf
            check(
                path.parent == zero and path.resolve() == path
                and str(path.relative_to(repo)) in tracked and sha(path) == expected,
                "Zero source drift: " + leaf,
            )
            if path.suffix == ".py":
                siblings.add(path.stem)
    for name in sorted(tracked):
        if not name:
            continue
        if name == "configs/paths.example.env":
            check(
                sha(repo / name)
                == "0710632ba357a5ad460f64e5065088742d77b0dfa6b16e20d5886e99c9a76eb1",
                "nonempty credential template",
            )
            continue
        f = repo / name
        check(
            f.resolve() == f and f.is_file() and f.stat().st_size < 4 * 1024**2,
            "unsafe file " + name,
        )
        check(
            f.parts[len(repo.parts)]
            not in {"models", "runs", "data", "third_party", ".ssh", ".aws"}
            and f.suffix
            not in (
                ".pt",
                ".safetensors",
                ".pack",
                ".gz",
                ".tar",
                ".zst",
                ".env",
                ".pem",
                ".sqlite",
                ".jsonl",
            ),
            "private artifact " + name,
        )
        if f.suffix == ".py":
            s = f.read_text()
            deps = imports(s)
            if f.parent == zero and f.stem in siblings:
                deps -= siblings
            check(
                deps <= set(allowed["imports"]) | sys.stdlib_module_names,
                "new dependency review: "
                + str(deps - set(allowed["imports"]) - sys.stdlib_module_names),
            )
        check(
            not re.search(
                rb"BEGIN [A-Z0-9 ]{0,20}PRIVATE KEY|gh[pousr]_\w{24}|github_pat_\w+|hf_\w{30}|sk-[A-Za-z0-9_-]{35}|AKIA[A-Z0-9]{16}",
                f.read_bytes(),
            ),
            "possible secret: " + name,
        )
    return source


def imports(src):
    out = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            out.update(k.name.split(".")[0] for k in n.names)
        if isinstance(n, ast.ImportFrom) and not n.level:
            out.add(n.module.split(".")[0])
    return out


def snapshot(dest, repo=ROOT):
    source = inspect(repo)
    rev = source["commit"]
    dest.mkdir(parents=True, exist_ok=False)
    objects = git(repo, "rev-parse", rev, rev + "^{tree}") + b"".join(
        row.split(b"\t", 1)[0].split()[-1] + b"\n"
        for row in git(repo, "ls-tree", "-rtz", rev).split(b"\0")
        if row
    )
    data = git(repo, "pack-objects", "--threads=1", "--stdout", stdin=objects)
    git(dest, "init", "-q", "--template=")
    git(dest, "index-pack", "--stdin", stdin=data)
    (dest / ".git/shallow").write_text(rev + "\n")
    git(dest, "update-ref", "HEAD", rev)
    git(dest, "read-tree", rev)
    git(dest, "checkout-index", "-a")
    check(
        inspect(dest)["content"] == source["content"] and describe(repo) == source,
        "concurrent edit",
    )
    return source


def compatible(target, kit):
    check(
        sha(kit / "SHA256SUMS") in (OLD_KIT, CLEAN_KIT, ADA_KIT),
        "unknown kit",
    )
    check_tools(target)
    check(
        sha(target / "tools/portable/PACKAGE.sha256") in LAYER_PAIRS,
        "wrong platform",
    )
    check(
        sha(kit / "stage1.py")
        == "bf95b8251cb6b161a39ac9dcf3284ad7c43e330f6b6ba8c3c01a840d614c8e60",
        "original stage1 controller drift",
    )
    check_layer_pair(target, kit)
    # Verify the capacity report producer against its versioned installer.
    kit_hash = sha(kit / "SHA256SUMS")
    expected = {
        OLD_KIT: sha(ROOT / "research/stage1/cpu.sh"),
        CLEAN_KIT: "963e4537b707280b740d36e52cae1a256c1a559b00788510d71321accdb76912",
        ADA_KIT: "15fd1dfdd74918e9ed59e0bb3e92a118dc38d26091eefcca067fb3531c3cdb23",
    }
    check(sha(kit / "cpu.sh") == expected[kit_hash], "stage1 CPU issuer mismatch")
    early = (sha(ROOT / "research/stage1/preflight.py") if kit_hash == ADA_KIT else
             "6d93ea7a304f6625912549d078fa2b0d292bcec598ed58626f49233606546efe")
    check(sha(kit / "preflight.py") == early, "stage1 preflight mismatch")
    check((target / ".stage0d").read_text().strip() == "fresh", "fresh deployment only")
    cmd = [
        "/usr/bin/python3",
        "-IB",
        "-c",
        """import sys
from pathlib import Path
t=Path(sys.argv[1]);sys.path.insert(0,str(t/'tools/portable'))
import cli,isd_assets,hardware
cli.verify_tool()
print(hardware.software(t/'runtime'),hardware.assets(t))
print(len(isd_assets.verify(t)))
""",
        target,
    ]
    return sp.check_output(
        cmd,
        text=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void"),
    ).strip()


def check_layer_pair(target, kit):
    # A code-only upgrade cannot replace an older installed NVML gate.
    check(
        (sha(kit / "SHA256SUMS") == ADA_KIT)
        == (sha(target / "tools/portable/PACKAGE.sha256") == ADA_TOOLS),
        "GPU policy mismatch: cold-restore the matching kit to a fresh root",
    )


def check_tools(target):
    tools = target / "tools/portable"
    check(
        sha(tools / "PACKAGE.sha256") in LAYER_PAIRS,
        "deployment manifest",
    )
    for row in (tools / "PACKAGE.sha256").read_text().splitlines():
        h, f = row.split("  ")
        p = tools / f
        check(p.resolve() == p and sha(p) == h, "restored tool drift " + f)


PROBE_TOOLS = {
    ADA_TOOLS: "117a22a7eb69d17d8f5b87022d110a81f56eb8567c2673e825e62edc677323bf",
    "389f4585181ed5f5e99372a5eac20940e1b7096a59971071e286b0e98b68b3ea": "21f99901514bc013af46602a5991104724b5769119899a89b385941c5d56aee1",
    "d87cbab11001009f25d246432cdca31ed09d50f0af52f2c8c75b81ac1fc94ba2": "8602e20e30344a0ae9aa69626779e78f83fe566ff5a2e0d8b830ddd502dbfef0",
}
