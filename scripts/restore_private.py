"""Restore a verified private installation without historic experiment trees."""

import sys, os, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from import_kbat import publish, copy, ROOT, sha, read, check, write


def restore(src, dest, rel, seal, pin):
    origin = src / rel
    check(sha(origin / seal) == pin, "source seal " + rel)
    files = read(origin / seal)
    if seal != "distribution.json":
        files = files["files"]

    def build(p):
        for k, v in files.items():
            copy(origin / k, p / k, v)
        copy(origin / seal, p / seal, pin)

    publish(dest, rel, build)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=ROOT)
    parser.add_argument("--base", type=Path)
    a = parser.parse_args()
    src = a.source.resolve()
    dest = a.dest.resolve()
    for filename, pattern, seal in [
        ("pins", "data/benchmarks/{}/v1", "manifest.json"),
        ("banks", "cache/eval/{}/v1", "seal.json"),
        ("dependencies", "third_party/{}", "distribution.json"),
    ]:
        for k, v in read(ROOT / f"configs/eval/{filename}.json").items():
            restore(src, dest, pattern.format(k), seal, v)
    restore(
        src,
        dest,
        "data/train/verified_zero_400/v1",
        "manifest.json",
        read(ROOT / "configs/train/B1.json")["manifest_sha"],
    )
    for rel, manifest in read(ROOT / "configs/private.json").items():

        def build(p):
            for k, v in manifest.items():
                copy(src / rel / k, p / k, v)

        publish(dest, rel, build)
    location = dest / "models/location.json"
    data = (
        {"snapshot": str(a.base.resolve())}
        if a.base
        else read(src / "models/location.json")
    )
    if location.exists():
        check(read(location) == data, "base location conflict")
    else:
        write(location, data, True)
