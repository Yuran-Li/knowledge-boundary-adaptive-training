"""Independent FP64 Gram reconstruction and torch optimizer spot checks on sealed gradients."""

import copy
import csv
import math
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.kbat.common import read, sha, write


def stored(path):
    return torch.load(path, mmap=True, weights_only=True, map_location="cpu")


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def real_update(ck, raw):
    weights = list(ck["adapter"].values())
    parameters = [torch.nn.Parameter(x.clone()) for x in weights]
    opt = torch.optim.AdamW(parameters)
    opt.load_state_dict(copy.deepcopy(ck["optimizer"]))
    cursor = 0
    for p in parameters:
        p.grad = raw[cursor : cursor + p.numel()].reshape_as(p).clone()
        cursor += p.numel()
    assert cursor == raw.numel()
    torch.nn.utils.clip_grad_norm_(parameters, 0.1, error_if_nonfinite=True)
    opt.step()
    return torch.cat(
        [(p.detach() - v).reshape(-1) for p, v in zip(parameters, weights, strict=True)]
    ).double()


def verify(out, rq2):
    selection = read(out / "selection.json")
    checks = []
    for row in selection["primary"] + selection["secondary"]:
        d = out / "vectors" / ("{source}-{step:03}".format(**row))
        if not (d / "joint.csv").exists():
            continue
        f = d / "receipt.json"
        receipt = read(f)
        assert receipt["updates"] == 0 and receipt["selection"] == sha(
            out / "selection.json"
        )
        assert all(sha(d / (k + ".pt")) == v for k, v in receipt["files"].items())
        metrics = table(d / "geometry.csv")
        stats = table(d / "joint.csv")
        assert len(metrics) == (5 if row["source"] == "m1f" else 1)
        assert len(stats) == (125 if len(metrics) == 5 else 22)
        g = stored(d / "G.pt").double()
        x = g.norm()
        u = g / x
        errors = []
        spot = []
        for method in metrics:
            tag = method["method"]
            v = stored(d / (tag + ".pt")).double()
            y = v.norm()
            dot = torch.dot(g, v)
            c = dot / (x * y)
            proj = torch.dot(u, v)
            ortho = (v - u * proj).norm()
            for name, expect in [
                ("norm_G", x),
                ("norm_D", y),
                ("cos", c),
                ("dot", dot),
                ("orthogonal", ortho),
                ("projection", proj / x),
            ]:
                errors.append(abs(float(method[name]) - float(expect)))
            m = row["M"]
            z = row["Z"]
            b = z / (m + z)
            for r in (r for r in stats if r["method"] == tag):
                lam = float(r["lam"])
                a, q = {
                    "pure": (1, 0),
                    "native_joint": (1 - b, b),
                    "separate": (1, 1),
                    "preserve_grpo": (1, b),
                    "rescaled": (1, z / m),
                    "diluted": (1 - b, 0),
                }[r["scheme"]]
                q *= lam * (float(x / y) if int(r["equal"]) else 1.0)
                along = float(x) * a + q * float(proj)
                across = q * float(ortho)
                total = math.hypot(along, across)
                for field, value in [
                    ("a", a),
                    ("b", q),
                    ("R_G", along / float(x)),
                    ("R_D", (a * float(dot) / float(y) ** 2 + q)),
                    ("norm", total),
                    ("cos", along / total),
                    ("distance", math.hypot(along - float(x), across)),
                    ("dG", -along * float(x)),
                    ("dD", -(a * float(dot) + q * float(y) ** 2)),
                    ("clipped_norm", total * float(r["clip_scale"])),
                ]:
                    errors.append(abs(float(r[field]) - value))
                assert int(r["clip"]) == int(float(r["clip_scale"]) < 1)
            if tag == "adaptive_f2" and receipt["direct"]:
                ck = stored(
                    Path(read(rq2 / "source_manifest.json")["train"])
                    / ("state-%03d.pt" % (row["step"] - 1))
                )
                assert ck["version"] == receipt["params"]
                base = real_update(ck, g.float())
                for name, obs in receipt["direct"].items():
                    a = 1 - b if name == "native_joint" else 1.0
                    merged = g.float().mul(a).add_(v.float(), alpha=b)
                    delta = real_update(ck, merged)
                    r = next(
                        s
                        for s in stats
                        if s["method"] == tag
                        and s["scheme"] == name
                        and int(s["equal"]) == 0
                        and float(s["lam"]) == 1
                    )
                    cosine = float((delta @ base) / delta.norm() / base.norm())
                    assert abs(cosine - float(r["adam_cos"])) < 1e-6
                    assert abs(float(delta @ g) - float(r["adam_dG"])) < 1e-8
                    assert abs(float(delta @ v) - float(r["adam_dD"])) < 1e-8
                    spot.append(
                        dict(
                            scheme=name,
                            adam_cos=cosine,
                            direct_cos=obs["cos"],
                            direct_relative=obs["relative"],
                        )
                    )
                    del delta, merged
                del base, ck
            del v
        assert max(errors) < 1e-6, max(errors)
        checks.append(
            dict(
                source=row["source"],
                step=row["step"],
                max_abs=max(errors),
                receipt=sha(f),
                comparisons=len(stats),
                spot=spot,
            )
        )
        print(row["source"], row["step"], max(errors), spot, flush=True)
        del u, g
    assert checks
    write(out / "vector_audit.json", checks)


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(4)
    verify(*map(Path, sys.argv[1:]))
