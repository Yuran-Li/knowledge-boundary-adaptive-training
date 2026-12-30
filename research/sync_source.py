"""Copy a published main snapshot to an existing deployment. No experiment launch."""

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import deploy, source, layout
from src.kbat.common import ROOT, check, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="SSH alias with a pinned host key")
    parser.add_argument("--root", type=Path, default=layout.base("vast"))
    args = parser.parse_args()
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.target), "SSH alias")
    root = args.root
    check(re.fullmatch(r"(/[A-Za-z0-9][A-Za-z0-9._-]*){2,}", str(root)), "unsafe root")
    remote = source.git(ROOT, "ls-remote", "--exit-code", "origin", "refs/heads/main")
    rev = remote.decode().split()[0]
    check(re.fullmatch("[0-9a-f]{40}", rev), "main revision")
    base = root / "releases/code"
    dest = base / rev
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp)
        # A new snapshot has no history to ship. Reflog timestamps and the
        # operator's Git identity must not enter its reproducible manifest.
        i = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
        os.environ[f"GIT_CONFIG_KEY_{i}"] = "core.logAllRefUpdates"
        os.environ[f"GIT_CONFIG_VALUE_{i}"] = "false"
        os.environ["GIT_CONFIG_COUNT"] = str(i + 1)
        info = source.snapshot(bundle / "src")
        check(not (bundle / "src/.git/logs").exists(), "unexpected snapshot reflog")
        check(info["branch"] == "main" and info["commit"] == rev, "publish main first")
        manifest = bundle / "SHA256SUMS"
        with manifest.open("x") as stream:
            for f in sorted((bundle / "src").rglob("*")):
                if f.is_file():
                    name = f.relative_to(bundle / "src").as_posix()
                    check(not re.search(r"[\\\n\r]", name), "unsafe filename")
                    stream.write(f"{sha(f)}  {name}\n")
        # Never edit a deployed checkout, including on repeated invocations.
        result = deploy.host(args, f"""
test -x {root}/runtime/env/bin/python
test -d {root}/stage0c/private
mkdir -p {base}
test "$(realpath {base})" = {base}
if test -e {dest} || test -L {dest}; then echo existing
else mktemp -d {base}/.incoming-XXXXXXXX; fi""", capture_output=True)
        stage = result.stdout.decode().strip()
        if stage != "existing":
            check(re.fullmatch(re.escape(str(base)) + r"/\.incoming-[a-zA-Z0-9]+", stage),
                  "unexpected staging path")
            args.bundle = bundle
            deploy.transfer(args, stage)
            deploy.host(args, f"""
cd {stage}
echo '{sha(manifest)}  SHA256SUMS' | sha256sum --quiet -c -
cd src
sha256sum --quiet -c ../SHA256SUMS
test "$(find . -type f | wc -l)" = "$(wc -l < ../SHA256SUMS)"
test -z "$(find . -type l -print -quit)"
test "$(git rev-parse HEAD)" = {rev}
test -x kbatctl
test -z "$(git --no-optional-locks status --porcelain -uall)"
cd ..
mv -Tn src {dest}
test ! -e src
mv -Tn SHA256SUMS {dest}.sha256
rmdir {stage}""")
        deploy.host(args, f"""
test "$(realpath {dest})" = {dest}
cd {dest}
echo '{sha(manifest)}  {dest}.sha256' | sha256sum --quiet -c -
sha256sum --quiet -c {dest}.sha256
test "$(git rev-parse HEAD)" = {rev}
test -x kbatctl
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void GIT_OPTIONAL_LOCKS=0
export KBAT_PYTHON={root}/runtime/env/bin/python KBAT_DATA_ROOT={root}/stage0c/private
"$KBAT_PYTHON" -IB -c 'import sys;sys.path.insert(0,".");from research import source;print(source.inspect());from src.kbat.unified import launch'
./kbatctl train --help >/dev/null
./kbatctl candidate train --help >/dev/null
echo {dest}""")
        print("SHA256SUMS", sha(manifest))


if __name__ == "__main__":
    main()
