"""Execute only frozen, fully verified slots. No optimizer, updates, new rollouts or judging."""

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from src.kbat.baseline import core
from src.kbat.baseline.loss import update_question
from src.kbat.common import read, sha, write
from src.kbat.online_f2.batch_replay import METHODS, Archive
from src.kbat.online_f2.diagnostic_device import diagnostic_device
from src.kbat.online_f2.interaction import coefficients
from src.kbat.online_f2.loss import forward_slot


def dist(x, y):
    xx = (x * x).sum(dtype=torch.float64)
    yy = (y * y).sum(dtype=torch.float64)
    xy = (x * y).sum(dtype=torch.float64)
    assert min(xx, yy) > 0 and torch.isfinite(xx + yy)
    return dict(
        relative=float(((x - y).square().sum(dtype=torch.float64) / yy).sqrt()),
        cos=float(xy / (xx * yy).sqrt()),
        norm=float(xx.sqrt()),
    )


def gradient(net, ps, x, h, y, w, den, stops):
    net.zero_grad(set_to_none=True)
    stats = {}
    if isinstance(w, tuple):
        value = update_question(
            net, x, x, y, True, den, w, diagnostics=stats, stops=stops
        )
        assert stats["old"] == "pre_update_actor_detach"
    else:
        value = forward_slot(net, x, h, y, den, dict(online_forward=1.0), stats, stops)
    assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
    v = torch.cat([p.grad.detach().view(-1) for p in ps])
    assert torch.isfinite(v).all() and math.isfinite(value)
    return v, value, torch.cuda.get_rng_state()


def diagnose(arc, runtime, net, ps, initial, row, idx, fixture=False):
    from peft import set_peft_model_state_dict

    t = time.monotonic()
    out = arc.out
    n = row["step"]
    on = row["source"] == "m1f"
    score, route, opts = arc.batch(row)
    m, z = row["M"], row["Z"]
    from src.kbat.common import digest

    audit = next(
        b
        for b in read(out / "state_audit.json")["batches"]
        if b["step"] == n and b["source"] == ("primary" if on else "secondary")
    )
    assert audit["batch"] == digest(score) and audit["teacher"] == digest(opts)
    methods = METHODS if on else METHODS[:1]
    if on:
        ck = torch.load(
            arc.checkpoint(row), map_location="cpu", mmap=True, weights_only=True
        )
        assert ck["version"] == score["version"] == runtime.fingerprint(ck["adapter"])
        assert sha(arc.checkpoint(row)) == row["prev"]
        set_peft_model_state_dict(net, ck["adapter"])
        random.setstate(ck["python"])
        torch.set_rng_state(ck["cpu"])
        streams = [ck["gpu"]] + [
            torch.tensor(list(x["gpu"]), dtype=torch.uint8) for x in ck["ranks"]
        ]
        ver = ck["version"]
        assert runtime.fingerprint(runtime.adapter(net)) == ver
        del ck
    else:
        set_peft_model_state_dict(net, initial)
        ver = arc.cfg["initial"]
        streams = []
        for i in range(4):
            torch.cuda.manual_seed(42 + i)
            streams.append(torch.cuda.get_rng_state())
    assert runtime.fingerprint(runtime.adapter(net)) == ver
    assert all(
        torch.equal(x.detach().cpu(), v)
        for x, v in zip(ps, runtime.adapter(net).values(), strict=True)
    )
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        rank_starts = [sha_seed.cpu().tolist() for sha_seed in streams]
    initial_streams = [s.clone() for s in streams]
    jobs = route.jobs
    if fixture:
        jobs = [
            next(v for v in jobs if isinstance(v[-1], tuple)),
            next(v for v in jobs if not isinstance(v[-1], tuple)),
        ]
    names = ("G",) + methods
    buf = {
        k: torch.zeros(sum(p.numel() for p in ps), device="cuda", dtype=torch.float32)
        for k in names
    }
    counts = dict.fromkeys(names, 0)
    losses = dict.fromkeys(names, 0.0)
    total = 0
    cases = []
    slot_count = 0
    for j, x, h, y, w in jobs:
        rank = j // 8 % 4
        seed = streams[rank]
        mixed = isinstance(w, tuple)
        den = (m if mixed else z) * sum(route.plans[j // 8].mask)
        if fixture:
            y = y[:64]
        assert not mixed or x == h
        prev = None
        variants = {"G": x} if mixed else opts[j]
        groups = {}
        for mode, prompt in variants.items():
            groups.setdefault(tuple(prompt), []).append(mode)
        for prompt, modes in groups.items():
            torch.cuda.set_rng_state(seed)
            os.environ["KBAT_CHUNK"] = "128"
            v, loss, now = gradient(net, ps, x, list(prompt), y, w, den, runtime.STOPS)
            if prev is not None:
                assert torch.equal(prev, now)
            prev = now
            total += len(y)
            for mode in modes:
                buf[mode].add_(v)
                counts[mode] += len(y)
                losses[mode] += loss / den
            if fixture:
                torch.cuda.set_rng_state(seed)
                repeated, again, rng = gradient(
                    net, ps, x, list(prompt), y, w, den, runtime.STOPS
                )
                assert torch.equal(now, rng)
                repeat = dist(repeated, v)
                del repeated
                torch.cuda.set_rng_state(seed)
                os.environ["KBAT_CHUNK"] = "32"
                alt, lv, state = gradient(
                    net, ps, x, list(prompt), y, w, den, runtime.STOPS
                )
                assert torch.equal(now, state)
                cases.append(
                    dict(
                        modes=modes,
                        loss=loss,
                        loss_diff=lv - loss,
                        repeat=repeat,
                        repeat_loss_diff=again - loss,
                        **dist(alt, v),
                    )
                )
                del alt
            del v
        streams[rank] = prev
        slot_count += 1
        if slot_count % 16 == 0:
            print(
                row["source"],
                n,
                slot_count,
                len(jobs),
                total,
                round(time.monotonic() - t, 1),
                flush=True,
            )
    os.environ["KBAT_CHUNK"] = "128"
    assert all(x.isfinite().all() for x in buf.values())
    if not fixture:
        assert counts["G"] == row["G_tokens"] and all(
            counts[k] == row["D_tokens"] for k in methods
        )
    direct = {}
    if fixture or (on and idx in arc.selection["direct_primary_indices"]):
        # Native slot backward receives the actual joint divisor. No gradient is clipped here.
        for scheme in (
            ["native_joint", "separate", "preserve_grpo"]
            if fixture
            else ["native_joint" if idx == 0 else "preserve_grpo"]
        ):
            checkbuf = torch.zeros_like(buf["G"])
            streams = [s.clone() for s in initial_streams]
            for j, x, h, y, w in jobs:
                r = j // 8 % 4
                torch.cuda.set_rng_state(streams[r])
                mixed = isinstance(w, tuple)
                denominator = route.denominators[j]
                if scheme == "separate" or (scheme == "preserve_grpo" and mixed):
                    denominator = (m if mixed else z) * sum(route.plans[j // 8].mask)
                teacher = x if mixed else opts[j]["adaptive_f2"]
                if fixture:
                    y = y[:64]
                g, _, streams[r] = gradient(
                    net, ps, x, teacher, y, w, denominator, runtime.STOPS
                )
                checkbuf.add_(g)
                total += len(y)
                del g
            a, b = coefficients(m, z, 1.0)[scheme]
            expected = buf["G"] * a + buf["adaptive_f2"] * b
            direct[scheme] = dist(checkbuf, expected)
            del checkbuf, expected
    if fixture:
        for mode in ("skip",) + METHODS:
            for scheme, (a, b) in coefficients(m, z, 1.0).items():
                if scheme not in ("native_joint", "separate", "preserve_grpo"):
                    continue
                g = buf["G"].clone() if mode == "skip" else buf["G"] * a + buf[mode] * b
                from src.kbat.objectives import unpack

                for p, part in zip(ps, unpack(g, ps), strict=True):
                    p.grad = part
                norm = torch.nn.utils.clip_grad_norm_(ps, 0.1, error_if_nonfinite=True)
                assert float(g.norm()) < 0.1001
                cases.append(
                    dict(
                        mode=mode,
                        scheme=scheme,
                        before=float(norm),
                        after=float(g.norm()),
                    )
                )
                net.zero_grad(set_to_none=True)
    assert runtime.fingerprint(runtime.adapter(net)) == ver
    folder = (
        out / ("device_smoke" if fixture else "vectors") / f"{row['source']}-{n:03}"
    )
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    hashes = {}
    if not fixture:
        for name, tensor in buf.items():
            dest = folder / (name + ".pt")
            temp = dest.with_suffix(".pending")
            torch.save(tensor.cpu(), temp)
            os.replace(temp, dest)
            hashes[name] = sha(dest)
    elapsed = time.monotonic() - t
    report = dict(
        step=n,
        source=row["source"],
        selection=sha(out / "selection.json"),
        GPU=torch.cuda.get_device_name(),
        assignment=os.environ["CUDA_VISIBLE_DEVICES"],
        params=ver,
        behavior=score["version"],
        losses=losses,
        positions=counts,
        forwards=total,
        seconds=elapsed,
        tokens_per_s=total / elapsed,
        peak_bytes=torch.cuda.max_memory_allocated(),
        updates=0,
        rank_rng=digest(rank_starts),
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        files=hashes,
        direct=direct,
        cases=cases,
    )
    write(folder / "receipt.json", report, exclusive=True)
    print(
        "DONE",
        row["source"],
        n,
        "fixture",
        fixture,
        round(elapsed, 1),
        direct,
        flush=True,
    )
    net.zero_grad(set_to_none=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--approved-no-update", action="store_true", required=True)
    p.add_argument("--shared-lease", type=Path)
    p.add_argument("--secondary", action="store_true")
    args = p.parse_args()
    out = args.out
    evidence = (
        out / "recheck/smoke.json"
        if (out / "recheck/smoke.json").exists()
        else out / "smoke.json"
    )
    smoke = read(evidence)
    assert (
        __debug__
        and smoke["updates"] == 0
        and abs(smoke["cosine"]) <= 1 + 1e-12
        and math.isfinite(smoke["relative_l2"])
    )
    a = Archive(args.root, out)
    ev = read(out / "state_audit.json")
    assert ev["selection"] == sha(out / "selection.json") and len(ev["batches"]) == 24
    rows = a.selection["secondary" if args.secondary else "primary"]
    tasks = [
        (i, r)
        for i, r in enumerate(rows)
        if not (
            out / "vectors" / f"{r['source']}-{r['step']:03}" / "receipt.json"
        ).exists()
    ]
    if not tasks:
        return
    os.environ["KBAT_1024_MODEL"] = core.Q
    with diagnostic_device(args.shared_lease):
        from src.kbat.baseline import runtime

        net, ps, _, _ = runtime.setup()
        initial = {k: t.clone() for k, t in runtime.adapter(net).items()}
        assert runtime.fingerprint(initial) == a.cfg["initial"]
        if (
            not args.secondary
            and not (
                out / "device_smoke" / f"m1f-{rows[0]['step']:03}" / "receipt.json"
            ).exists()
        ):
            diagnose(a, runtime, net, ps, initial, rows[0], 0, True)
        for idx, row in tasks:
            diagnose(a, runtime, net, ps, initial, row, idx)


if __name__ == "__main__":
    main()
