"""Opt-in hooks in the private trainer process, never the frozen scientific sources."""

import os, sys, json, hashlib, random
from pathlib import Path


def stamp(i):
    return hashlib.sha256(
        json.dumps(
            {k: v for k, v in i.items() if k not in ("instance", "generation", "fork")},
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()


def extra(i, s):
    import numpy as np

    a = np.random.get_state()
    return dict(
        batch=s["step"],
        identity=stamp(i),
        recipe=hashlib.sha256(
            json.dumps(s["config"], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
        ranks=[0, 1, 2, 3],
        numpy=[a[0], a[1].tolist(), *a[2:]],
        params=list(s["adapter"]),
        run=s["run"],
    )


def restore_numpy(e):
    import numpy as np

    a = e["numpy"]
    np.random.set_state((a[0], np.asarray(a[1], dtype=np.uint32), *a[2:]))


def sync(workers, d, step, version, fp):
    from safetensors.torch import load_file

    folder = d / "online" / f"step-{step:03}"
    p = folder / "adapter_model.safetensors"
    with p.open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    row = json.loads((d / f"step-{step-1:03}.json").read_bytes())
    if (
        len(workers) != 4
        or h != row["sync_sha"]
        or fp(load_file(str(p))) != version
        or row["post_version"] != version
    ):
        raise ValueError("recovery adapter identity")
    for proc, pipe in workers:
        pipe.send(("sync", folder, h, step))
    for proc, pipe in workers:
        if not pipe.poll(600) or pipe.recv() != ("synced", step, h, proc.pid):
            raise ValueError("recovery LoRA ACK")
    return h


def attach(rt, ticket):
    import torch

    emit, sample = rt.write, rt.sample
    ready = []

    def write(path, data, *args, **kwargs):
        path = Path(path)
        if path.name.startswith("commit-") and path.suffix == ".json":
            s = torch.load(
                path.parent / data["file"],
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
            side = extra(ticket["identity"], s)
            if side["batch"] != data["step"] or len(s["ranks"]) != 3:
                raise ValueError("rank set")
            emit(path.parent / ("extra-%03d.json" % data["step"]), side, True)
            with (path.parent / data["file"]).open("rb") as f:
                os.fsync(f.fileno())
        result = emit(path, data, *args, **kwargs)
        if path.name.startswith("reload-"):
            e = json.loads(
                (path.parent / ("extra-%03d.json" % data["step"])).read_bytes()
            )
            if e["identity"] != stamp(ticket["identity"]):
                raise ValueError("foreign RNG metadata")
            restore_numpy(e)
            ready.append(data["step"] + 1)
        if path.name.startswith("commit-"):
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        return result

    def generate(workers, net, run, cfg, step, version, xs, dest):
        if ready:
            if step != ready.pop() or rt.fingerprint(rt.adapter(net)) != version:
                raise ValueError("recovery cursor")
            ack = sync(workers, dest, step, version, rt.fingerprint)
            emit(
                dest / f"recovery-sync-{step:03}.json",
                dict(version=version, sync_sha=ack, step=step, ranks=4),
            )
        return sample(workers, net, run, cfg, step, version, xs, dest)

    rt.write = write
    rt.sample = generate
