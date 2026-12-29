"""Offline checkout checks. --archive additionally audits the cleanup against local refs."""

import argparse
import hashlib
import json
from pathlib import Path
import posixpath
import re
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
BASE = "7e53bc67b78bbe46cc9bc2feffbefb09f05a6998"
TREE = "2c944e9026ffacfb4e04e38cd97c100f56641396"
TAG = "kbat-pre-cleanup-20261229"
BRANCH = "archive/pre-cleanup-20261229"
REMOVED_PATHS = "490170bdc2607e1be5dd94d0c1164eb4f68b0796bfff849522c21ce1a3c20bd1"


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def files(rev):
    listing = git("ls-tree", "-r", rev).decode().splitlines()
    return {path: meta for meta, path in (line.split("\t", 1) for line in listing)}


def links(paths):
    count = 0
    directories = {str(d) for p in paths for d in Path(p).parents}
    for name in sorted(paths):
        if not name.endswith(".md"):
            continue
        text = (ROOT / name).read_text()
        for url in re.findall(r"\]\(([^)\s]+)\)", text):
            if "://" in url or url.startswith("mailto:"):
                continue
            count += 1
            rel, _, anchor = unquote(url).partition("#")
            path = posixpath.normpath(posixpath.join(posixpath.dirname(name), rel)) if rel else name
            error = f"{name} -> {url}"
            require(path in paths or path in directories, error)
            if not anchor:
                continue
            target = (ROOT / path).read_text()
            if re.fullmatch(r"L\d+(-L\d+)?", anchor):
                lines = [int(x) for x in re.findall(r"\d+", anchor)]
                require(1 <= lines[0] <= lines[-1] <= len(target.splitlines()), error)
            else:
                headings = re.findall(r"^#+ (.+)$", target, re.M)
                require(anchor in {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                                   for h in headings}, error)
    return count


def archive(paths):
    for ref in ("refs/tags/" + TAG, "refs/heads/" + BRANCH):
        require(git("rev-parse", ref + "^{commit}").decode().strip() == BASE, ref)
        require(git("rev-parse", ref + "^{tree}").decode().strip() == TREE, ref)
    old = files(BASE)
    removed = old.keys() - paths.keys()
    payload = "".join(p + "\n" for p in sorted(removed)).encode()
    require(len(old) == 517 and hashlib.sha256(payload).hexdigest() == REMOVED_PATHS,
            "unexpected retirement set")
    for path, identity in paths.items():
        if path.endswith(".md") or path == "tests/repository_layout.py":
            continue
        require(old.get(path) == identity, "changed file or mode: " + path)
    sources = json.loads((ROOT / "configs/kbat1024/data.lock.json").read_text())["sources"]
    referenced = set()
    for source in sources.values():
        for path, expected in source.get("implementation", {}).items():
            if path in removed:
                raw = git("show", BASE + ":" + path)
                require(hashlib.sha256(raw).hexdigest() == expected, path)
                referenced.add(path)
    require(len(referenced) == 9, "historical source coverage")
    return dict(original=len(old), retired=len(removed), source_witnesses=len(referenced))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    paths = files("HEAD")
    require(not git("status", "--porcelain", "-uall"), "run in a clean checkout")
    sys.path.insert(0, str(ROOT))
    from research import bindings, source

    source.inspect(ROOT)
    bindings.check_files(ROOT)
    for name in ("kbatctl", "portable/kbatctl", "scripts/kbat.py", "research/isdpo/build.py",
                 "tests/frozen1024.py", "tests/v2_numeric.py", "docs/HISTORICAL_INDEX.md",
                 "docs/CODE_MAP.md", "docs/README.md", "docs/OPERATIONS_GUIDE.md",
                 "docs/RESEARCH_GUIDE.md", "tools/verify_distributions.py"):
        require(name in paths, name)
    scripts = 0
    for p in paths:
        if p.endswith(".sh") or Path(p).name == "kbatctl":
            scripts += 1
            subprocess.run(["bash", "-n", p], cwd=ROOT, check=True)
            for rel in re.findall(r"\$here/([\w./-]+\.py)\b", (ROOT / p).read_text()):
                require(str(Path(p).parent / rel) in paths, p + " -> " + rel)
        if p.endswith((".py", ".sh")) or Path(p).name == "kbatctl":
            if p != "tests/repository_layout.py":
                require(not re.search(r"numina15_boundary_r2|src[./](?:boundary|datasets|generation|"
                                      r"recovery_matrix|selection)\b|tools/(?:record_run|selfcheck|"
                                      r"check_cpu|e2|g2|phase7b)\b", (ROOT / p).read_text()), p)
    result = dict(files=len(paths), local_links=links(paths), shell=scripts)
    if args.archive:
        result.update(archive(paths))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
