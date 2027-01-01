"""Stream isolated CPU counterfactuals over one batch at a time."""

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from src.kbat.common import read, sha
from src.kbat.online_f2.interaction import compare


def save(path, rows):
    tmp = path.with_suffix(".pending")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def process(out, train, row, grid):
    folder = out / "vectors" / ("{source}-{step:03}".format(**row))
    receipt = read(folder / "receipt.json")
    assert (
        receipt["selection"] == sha(out / "selection.json") and receipt["updates"] == 0
    )
    vec = {}
    for name, h in receipt["files"].items():
        p = folder / (name + ".pt")
        assert sha(p) == h
        vec[name] = load(p)
    if row["source"] == "m1f":
        ck = load(train / f"state-{row['step'] - 1:03}.pt")
        assert ck["version"] == receipt["params"] == receipt["behavior"]
        op = ck["optimizer"]
        group = op["param_groups"][0]
        step = ck["updates"]
        ps = list(ck["adapter"].values())
        states = [op["state"][i] for i in group["params"]]
        m = [s["exp_avg"] for s in states]
        v = [s["exp_avg_sq"] for s in states]
        assert all(
            k.endswith(("lora_A.weight" if i % 2 == 0 else "lora_B.weight"))
            for i, k in enumerate(ck["adapter"])
        )
    else:
        from safetensors import safe_open

        ck = load(train / "state-001.pt")
        with safe_open(
            train / "online/step-001/adapter_model.safetensors",
            framework="pt",
            device="cpu",
        ) as f:
            ps = [f.get_tensor(k) for k in ck["adapter"]]
        m = v = [torch.zeros_like(p) for p in ps]
        step = 0
        group = dict(ck["optimizer"]["param_groups"][0], lr=ck["config"]["lr"])
    assert len(ps) == 504 and sum(t.numel() for t in ps) == len(vec["G"]) == 132120576
    vectors, allrows = compare(vec, ps, m, v, step, group, row, grid)
    save(folder / "geometry.csv", vectors)
    save(folder / "joint.csv", allrows)


def run(out, train):
    torch.set_num_threads(4)
    sel = read(out / "selection.json")
    sums = {"geometry": [], "joint": []}
    for r in sel["primary"] + sel["secondary"]:
        folder = out / "vectors" / ("{source}-{step:03}".format(**r))
        if not (folder / "receipt.json").exists():
            continue
        if not (folder / "joint.csv").exists():
            process(out, train, r, sel["lambda_grid"])
            print("combined", folder.name, flush=True)
        for k in sums:
            with (folder / (k + ".csv")).open() as f:
                sums[k].extend(csv.DictReader(f))
    for k, rows in sums.items():
        if rows:
            save(out / (k + ".csv"), rows)


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    run(
        Path(sys.argv[1]),
        Path(read(Path(sys.argv[2]) / "source_manifest.json")["train"]),
    )
