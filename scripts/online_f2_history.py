"""Independent historical AdamW audit, preserving the original term cap."""

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from src.kbat.common import read, sha
from src.kbat.online_f2.interaction import moment_step


def run(src, out):
    rows = []
    for row in read(out / "selection.json")["primary"]:
        n = row["step"]

        def state(i):
            path = src / f"state-{i:03}.pt"
            assert sha(path) == read(src / f"commit-{i:03}.json")["sha"]
            return torch.load(path, mmap=True, map_location="cpu", weights_only=True)

        before, after = state(n - 1), state(n)
        tx = read(src / f"step-{n:03}.json")
        op = before["optimizer"]
        group = op["param_groups"][0]
        b1, b2 = group["betas"]
        assert group["lr"] == tx["lr"] and group["weight_decay"] == 0
        assert (
            before["version"] == tx["before"] and after["version"] == tx["post_version"]
        )
        assert len(op["state"]) == len(before["adapter"]) == 504
        # This isolates scale on the actual historical capped aggregate, not individual G or D.
        a = row["native_joint_G"]
        assert not tx["clipped"] and tx["norm"] + 1e-6 < 0.1
        factor = min(1.0, 0.1 / (tx["norm"] / a + 1e-6)) / a
        stats = torch.zeros(8, dtype=torch.double)
        for i, (k, x) in enumerate(before["adapter"].items()):
            old = op["state"][i]
            new = after["optimizer"]["state"][i]
            u, v = old["exp_avg"], old["exp_avg_sq"]
            assert x.shape == u.shape == v.shape and int(old["step"]) == n - 1
            clipped = (new["exp_avg"] - u * b1) / (1 - b1)
            delta = after["adapter"][k] - x
            sim = moment_step(x, clipped, u, v, n - 1, group)
            rescaled = moment_step(x, clipped * factor, u, v, n - 1, group)
            vhat = v * b2 + (1 - b2) * clipped.square()
            diff = vhat - new["exp_avg_sq"]
            for j, t in enumerate(
                [
                    clipped,
                    delta,
                    sim - delta,
                    diff,
                    new["exp_avg_sq"],
                    sim,
                    rescaled,
                    rescaled - sim,
                ]
            ):
                stats[j] += t.square().sum(dtype=torch.float64)
        gn, dn, err, ve, vn, sn, rn, dr = stats.sqrt().tolist()
        expected = tx["norm"] * min(1.0, 0.1 / (tx["norm"] + 1e-6))
        rows.append(
            dict(
                step=n,
                M=row["M"],
                Z=row["Z"],
                lr=tx["lr"],
                term_cap=before["config"]["cap"],
                pre_norm=tx["norm"],
                clip=int(tx["clipped"]),
                after_norm=expected,
                inferred=gn,
                absolute_error=abs(gn - expected),
                delta=dn,
                logged_delta=tx["delta_l2"],
                delta_relative_error=err / dn,
                moment2_relative_error=ve / vn,
                rescaled_pre=tx["norm"] / a,
                rescaled_clip=int(tx["norm"] / a > 0.1),
                rescaled_post=gn * factor,
                rescaled_norm=rn,
                adam_ratio=rn / sn,
                adam_cos=(sn**2 + rn**2 - dr**2) / (2 * sn * rn),
                adam_distance=dr,
                adam_relative=dr / sn,
            )
        )
        print(n, gn, dn, err / dn, flush=True)
        del before, after
    with (out / "historical_adam.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def pure_history(grpo, out):
    # The final pure GRPO checkpoint retains scalar norms even after pruning older states.
    vault = grpo / "g0/vault" / grpo.name / "vast68774842/g0"
    fs = read(vault / "indexes" / read(out / "selection.json")["point"])["files"]

    def checked(key):
        p = vault / "objects" / fs[key]
        assert sha(p) == fs[key]
        return p

    idx = read(checked("step-128/commit.json"))
    st = checked("step-128/state.pt")
    assert idx["sha"] == sha(st)
    ck = torch.load(st, mmap=True, map_location="cpu", weights_only=True)
    assert ck["version"] == idx["version"] and len(ck["history"]) == 128
    with (out / "coefficients.csv").open() as f:
        batches = list(csv.DictReader(f))
    rows = []
    for b, r in zip(batches, ck["history"], strict=True):
        m, z = int(b["M"]), int(b["Z"])
        assert r["N"] == m and len(r["losses"]) == int(b["G_slots"])
        n = int(b["step"])
        diag = read(checked(f"diagnostics-{n:03}.json"))["rows"]
        assert [(j, l, d) for j, l, d in r["losses"]] == [
            (x["j"], x["loss"], x["divisor"]) for x in diag
        ]
        assert all(x["old"] == "pre_update_actor_detach" for x in diag)
        assert not read(checked(f"step-{n:03}/commit.json"))["evidence"]["lp_files"]
        a = m / (m + z)
        x = r["clip"]
        assert x > 0
        y = a * x
        u = x * min(1.0, 0.1 / (x + 1e-6))
        v = y * min(1.0, 0.1 / (y + 1e-6))
        rows.append(
            dict(
                step=n,
                epoch=b["epoch"],
                M=m,
                Z=z,
                before=x,
                diluted=y,
                pure_clip=int(x > 0.1),
                diluted_clip=int(y > 0.1),
                pure_post=u,
                diluted_post=v,
                raw_retention=a,
                post_retention=v / u,
                distance=abs(u - v),
                cosine=1,
                lambda_value=0,
            )
        )
    with (out / "pure_dilution.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print("Verified 128 historical norms. Scalar counterfactual only.")


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(3)
    if len(sys.argv) == 4 and sys.argv[3] == "--pure":
        pure_history(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        run(
            Path(read(Path(sys.argv[1]) / "source_manifest.json")["train"]),
            Path(sys.argv[2]),
        )
