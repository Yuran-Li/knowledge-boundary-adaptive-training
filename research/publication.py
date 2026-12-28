"""Derive a portable archive with only four published helpers from the bound Lab controller."""

import ast, hashlib, io, json, subprocess, tarfile

LAB = "a430be2fddd84034fd41606ee3cfe03c711a7d2ff449fd5d8abeff8f314290ed"
ARCHIVE = "ee5e1f0c54c510fe964d3a1c1fae1afeb326eca338d0e41f90bdd923fc78d71d"
INDEX = "4c423371f877bc0898d26c459aaaf2c062062b1e20e576a152ca36b0dcd88438"
MEMBER = "stage1/kit/isdpo/fresh.tar.zst"


def require(ok):
    if not ok:
        raise ValueError("unexpected I-SDPO projection input")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


def project(original, dest, runtime):
    index = original.with_name("fresh.json")
    require(sha(index) == INDEX and sha(original) == ARCHIVE)
    manifest = json.loads(index.read_bytes())
    objects = {
        v["sha"]: v["bytes"]
        for v in manifest["files"].values()
        if v["source"] == "fresh"
    }
    z = runtime / "bin/zstd"
    lib = runtime / "lib/libzstd.so.1"
    require(
        sha(z) == "094ecdc87ec8cd22d27784948ea3c460d3f0e5e95a03e69b5c23ec14d01e148c"
        and sha(lib)
        == "19b0cce49fdf1348eb9f05dd626b0fd56c7b852d4672e1dbcd0f0bc96d040866"
    )
    env = dict(PATH="/usr/bin:/bin", LD_LIBRARY_PATH=str(runtime / "lib"), LC_ALL="C")
    with dest.open("xb") as out, subprocess.Popen(
        [z, "-dcq", original], stdout=subprocess.PIPE, env=env
    ) as reader, subprocess.Popen(
        [z, "-3q", "--single-thread", "-c"], stdin=subprocess.PIPE, stdout=out, env=env
    ) as writer:
        with tarfile.open(
            fileobj=reader.stdout, mode="r|", bufsize=2**20
        ) as old, tarfile.open(
            fileobj=writer.stdin, mode="w|", format=tarfile.USTAR_FORMAT, bufsize=2**20
        ) as new:
            for entry in old:
                require(entry.isfile() and objects.pop(entry.name) == entry.size)
                f = old.extractfile(entry)
                info = tarfile.TarInfo(entry.name)
                info.size = entry.size
                if entry.name == LAB:
                    data = f.read()
                    require(hashlib.sha256(data).hexdigest() == LAB)
                    child = data[
                        data.index(
                            b"def start(name,args,cpu=False,**env):"
                        ) : data.index(b"def desired(a):")
                    ].decode()
                    require(
                        [node.name for node in ast.parse(child).body]
                        == ["start", "close"]
                    )
                    helpers = data[
                        data.index(b"def snapshot(a):") : data.index(
                            b"def position(a):"
                        )
                    ]
                    require(
                        [node.name for node in ast.parse(helpers).body]
                        == ["snapshot", "checked", "guard_train", "publish"]
                    )
                    info.name = key = hashlib.sha256(helpers).hexdigest()
                    info.size = size = len(helpers)
                    f = io.BytesIO(helpers)
                new.addfile(info, f)
        require(not reader.stdout.read().strip(b"\0"))
        writer.stdin.close()
        require(reader.wait() == writer.wait() == 0 and not objects)
    files = manifest["files"]
    (path,) = [p for p, v in files.items() if v["sha"] == LAB]
    require(path.endswith("/controller.py"))
    files[path.removesuffix("controller.py") + "publication_only.py"] = dict(
        files.pop(path), sha=key, bytes=size
    )
    manifest["archive"] = sha(dest)
    return manifest, key, child
