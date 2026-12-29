"""Bounded offline exercise. Never launches a worker with a GPU or a daemon."""

import os, sys, subprocess, shutil, time, json, runpy, tempfile
from pathlib import Path
from unittest.mock import patch

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
from research import split, bridge, puller, continuity, journal as j
from src.kbat.common import digest
from safetensors.torch import save_file
import torch

assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
fix = runpy.run_path(str(base / "tests/continuity_cpu.py"))
run = fix["run"]
ident = fix["ident"]
arm = split.ARM
reject = []


def denied(label, func, *args):
    try:
        func(*args)
    except (ValueError, KeyError, OSError, RuntimeError, EOFError):
        reject.append(label)
        return
    raise AssertionError(label)


def stream(tmp, method):
    a = tmp / method
    src = a / "export"
    vault = a / "vault"
    i = dict(ident(method), total=64)
    with patch.dict(run.__globals__, ident=lambda _: i):
        run(a / "work", method, 0, 64)
    c = dict(
        mode="local",
        source=str(src),
        identity=digest(i),
        run=i["run"],
        generation="g0",
        instance="simA",
    )
    selected = []
    ledger = []
    now = time.time() + 5
    science = tensors = reconstructed = 0

    def fetch():
        nonlocal science, tensors, reconstructed
        with patch("time.time", return_value=now):
            s = puller.pull(c, vault)
        science += s.get("science_bytes", 0)
        tensors += s.get("tensor_bytes", 0)
        reconstructed += s.get("rebuilt_bytes", 0)
        assert s["payload"] == s.get("science_bytes", 0) + s.get("tensor_bytes", 0)
        if s["point"] and (not selected or selected[-1][1] != s["point"]):
            selected.append((s["verified"], s["point"]))
        ledger.append([s["observed"], s["verified"], s["payload"]])
        return s

    old_keys = {}
    for n in range(1, 65):
        d = a / "work"
        extras = [d / f"{s}-{n:03}.json" for s in ("commit", "step", "extra", "graded")]
        if n == 1:
            extras.append(d / "plan.json")
        state = d / f"state-{n:03}.pt"
        sync = d / f"online/step-{n+1:03}/adapter_model.safetensors"
        paths = {"train/" + str(p.relative_to(d)): p for p in [state, sync, *extras]}
        m = j.get(extras[0])
        j.spool(src, paths, i, {}, "worker", n, m["updates"], m["version"])
        for rel, p in paths.items():
            old_keys.setdefault(j.sha(p), j.is_tensor(rel))
        if n in (2, 7, 64):
            log = a / f"log-{n}"
            j.put(log, dict(progress=n))
            phase = {2: "log", 7: "paused", 64: "archived"}[n]
            files = {f"log/console-{n}.txt": log}
            if n == 64:
                files.update({"results/final.json": log, "train/complete.json": log})
            j.spool(src, files, i, {}, "worker", n, m["updates"], m["version"], phase)
            old_keys[j.sha(log)] = False
        now += 1810 if n == 3 else 60
        if 8 <= n <= 13:
            continue
        s = fetch()
        if n == 2:
            assert (
                s["verified"] == 1 and not s["tensor_bytes"] and s["science_bytes"] > 0
            )
        if n == 14:
            assert s["verified"] == 14
    assert [n for n, k in selected] == [1, 3, 7, *range(14, 64, 4), 64]
    assert (
        s["terminal"] == "LAB_VERIFIED" and puller.pull(c, vault, True)["payload"] == 0
    )
    # Reproduce the old all-parent CAS payload on disk via the original file transport.
    old = a / "all-parent"
    old.mkdir()
    puller.receive(c, [("objects/" + h, old / h) for h in old_keys], j.MAX)
    for h in old_keys:
        assert j.sha(old / h) == h

    def count(folder):
        return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())

    old_tensor = sum((old / k).stat().st_size for k, v in old_keys.items() if v)
    assert count(old) == old_tensor + science
    assert count(old) > science + tensors and reconstructed > 0
    src.rename(a / "disconnected")
    restorations = []
    for n, key in selected[-2:]:
        b = a / f"restore-{n}"
        result = continuity.materialize(vault, c["identity"], b, key)
        continuity.audit_import(b, result["receipt"])
        ck = j.get(b / f"train/commit-{n:03}.json")
        j.tensors(
            b / "train" / ck["file"],
            i,
            n,
            ck["updates"],
            ck["version"],
            ck,
            j.get(b / f"train/extra-{n:03}.json"),
        )
        assert len(list((b / "train").glob("state-*.pt"))) == (
            n if method == arm else 1
        )
        if n < 64:
            with patch.dict(run.__globals__, ident=lambda _: i):
                resumed = run(b / "train", method, n, 64)
                assert resumed == run(a / "reference", method, 0, 64)
        restorations.append([n, result["bytes"]])
    return dict(
        selected=[n for n, k in selected],
        ledger=ledger,
        old_tensor=old_tensor,
        old_payload=count(old),
        tensor=tensors,
        science=science,
        rebuilt=reconstructed,
        new_payload=science + tensors,
        repeat=0,
        lab_logical=count(vault),
        lab_allocated=sum(p.stat().st_blocks * 512 for p in vault.rglob("*")),
        restored=restorations,
    )


def prepare(d, i):
    # 128 synthetic slot receipts. No scoring or generation.
    run(d, arm, 0, 1, native_run=j.ID + "-" + j.ARM)
    c = j.get(d / "commit-001.json")
    row = j.get(d / "step-001.json")
    keys = [digest(k) for k in range(128)]
    sync = d / "online/step-001"
    sync.mkdir()
    save_file({"lora": fix["initial"]()}, sync / "adapter_model.safetensors")
    rollout = j.sha(sync / "adapter_model.safetensors")
    for n in (1, 2):
        j.put(d / f"online/step-{n:03}/adapter_config.json", {})
    j.put(d / "bound-001.json", dict(keys=keys))
    j.put(d / "score-001.json", {})
    slots = []
    for k in keys:
        data = dict(key=k)
        j.put(sync / (k + ".json"), dict(record=data, sha=digest(data)))
        slots.append(dict(key=k, visible=k, output=digest(data)))
    x = d.parents[3]
    for k in keys:
        j.put(x / "reward_cache" / (k + ".json"), dict(key=k))
    for su in ("", "-4k"):
        f = d / f"auto{su}-001.json"
        j.put(f, dict(slots=slots))
        j.put(
            d / f"graded{su}-001.json",
            dict(
                request=digest({}),
                auto=j.sha(f),
                rewards=[],
                actions=row["actions"],
                version="Native-Minimal",
                rule="5fc1165d9c6310f9df4d7855892e8d6787976439b851faa5fc82637341dd3a66",
            ),
        )
    c.update(attempt="001-" + "a" * 32, scoring=j.sha(d / "graded-001.json"))
    gate = d / "gates" / c["attempt"] / "gate.json"
    j.put(gate, {})
    for f in ("experiment_config_diff.md", "ema_initial.json"):
        j.put(d / f, {})
    row.update(
        before=c["before"],
        shards=[dict(version=c["before"], rank_rng_sha=digest(b"cpu-fixture-only"))]
        * 4,
        sync_ranks=list(range(4)),
        bikl=dict(ema_after=c["ema_after"]),
        rollout_sha=rollout,
        keys=keys,
        updates=1,
        updated=True,
        binding_sha=j.sha(d / "bound-001.json"),
        scoring_sha=c["scoring"],
        rewards=[],
    )
    j.put(d / "step-001.json", row)
    c.update(gate_sha=j.sha(gate), row=j.sha(d / "step-001.json"))
    j.put(d / "commit-001.json", c)


def child(tmp, mode):
    v = j.get(tmp / "admit/budget")
    i = j.get(tmp / "identity")
    cfg = dict(fix["config"](arm), initial=i["initial"])
    with patch.dict(run.__globals__, ident=lambda _: i, config=lambda _: cfg):
        if mode == "first":
            j.put(tmp / "expected", run(tmp / "continuous", arm, 0, 2))
            a = tmp / "first/runs/s1/attempts/a"
            o = dict(
                method=arm,
                checkout=str(tmp / "first/checkout"),
                action="smoke",
                formal=False,
                split="first",
                continuity=dict(identity=i),
            )
            d, x = bridge.locations(o)
            prepare(d, i)
            j.put(a / "request.json", o)
            for f in ("released.json", "verified.json", "environment.json"):
                j.put(a / f, {})
            j.put(a.parent.parent / "current.json", dict(token=a.name))
            j.put(
                a / "status.json",
                dict(
                    pid=os.getpid(),
                    token=a.name,
                    status="SUCCEEDED",
                    ended=time.time(),
                    children_clean=True,
                ),
            )
            j.put(tmp / "first/plan.json", {})
            return
        b = tmp / "returned"
        new = tmp / "new"
        receipt = j.sha(b / "RESTORED")
        m = j.get(b / "RESTORED")
        o = dict(
            method=arm,
            checkout=str(new),
            split="second",
            formal=False,
            continuity=dict(
                restore=str(b),
                receipt=receipt,
                identity=dict(i, generation="s2", fork=m["point"]),
            ),
        )
        d, x = bridge.locations(o)
        new.mkdir()
        os.environ["TMPDIR"] = tempfile.tempdir = str(new)
        split.isolate(tmp / "first", [new, b, base, Path(sys.prefix)])
        for f in [tmp / "first/plan.json", tmp / "Lab/VERIFIED", tmp / "expected"]:
            try:
                f.read_bytes()
            except PermissionError:
                continue
            raise AssertionError("isolation")
        bridge.stage(d, x, o, j.get(b / "train/plan.json"))
        bridge.install_tail(o, d)
        result = run(d, arm, 1, 2, native_run=j.ID + "-" + j.ARM)
        j.put(new / "actual", result)
        assert not torch.cuda.is_initialized()


def baseline_guard(tmp):
    sys.path.insert(0, str(base / "portable"))
    import checkpoint

    d = tmp / "native-baseline"
    d.mkdir()
    plan = dict(
        directory=str(d),
        mode="new",
        committed_slots=0,
        uncommitted=8192,
        steps=64,
        config=dict(steps=64, initial=digest("initial")),
    )
    j.put(d / "plan.json", plan)
    refs = {}
    v = plan["config"]["initial"]
    for n in range(1, 5):
        tag = f"{n:03}"
        keys = [digest([n, k]) for k in range(128)]
        for stem, data in (("bound", dict(keys=keys)), ("auto", {}), ("score", {})):
            j.put(d / f"{stem}-{tag}.json", data)
        grade = d / f"graded-{tag}.json"
        j.put(grade, dict(auto=j.sha(d / f"auto-{tag}.json"), request=digest({})))
        row = d / f"step-{tag}.json"
        sync = f"online/step-{n+1:03}/adapter_model.safetensors"
        state = f"state-{tag}.pt"
        for name in (sync, state):
            data = j.encode([name, n])
            if n < 4:
                refs["train/" + name] = [digest(data), len(data)]
            else:
                j.put(d / name, [name, n])
        j.put(
            row,
            dict(
                keys=keys,
                online=128,
                sync_sha=digest([sync, n]),
                scoring_sha=j.sha(grade),
                binding_sha=j.sha(d / f"bound-{tag}.json"),
                before=v,
                post_version=digest(n),
                step=n,
                updated=True,
                updates=n,
            ),
        )
        j.put(
            d / f"commit-{tag}.json",
            dict(
                step=n,
                plan=digest(plan),
                before=v,
                version=digest(n),
                updated=True,
                updates=n,
                file=state,
                sha=digest([state, n]),
                row=j.sha(row),
                scoring=j.sha(grade),
            ),
        )
        v = digest(n)
    assert checkpoint.validate(d, plan, refs)["steps"] == 4
    denied("missing chain witness", checkpoint.validate, d, plan, {})
    refs["train/state-002.pt"][0] = "b" * 64
    try:
        checkpoint.validate(d, plan, refs)
    except Exception as exc:
        assert "wrong historical witness" in str(exc)
        reject.append("changed historical witness")
    else:
        raise AssertionError("accepted changed parent")


def exercise(tmp):
    baseline_guard(tmp)
    home = tmp / "admit"
    nonce = tmp / "challenge"
    sid = split.challenge(nonce)["smoke_id"]
    src = tmp / "first"
    i = dict(ident(arm), run=sid, scope="split", total=2)
    cfg = dict(fix["config"](arm), initial=i["initial"])
    i["recipe"] = digest(cfg)
    j.put(tmp / "identity", i)
    v = split.create(home, sid, tmp / "root", src, i["commit"], 7200, {})
    denied(
        "moved store",
        split.create,
        home,
        sid,
        tmp / "root",
        tmp / "other",
        i["commit"],
        7200,
        {},
    )
    denied("skipped batch", split.debit, home, v, arm, 5, 1)
    for z in [("grpo", 0, 1), ("m1", 1, 1), ("m1-f", 2, 2), (arm, 4, 1)]:
        split.debit(home, v, *z)
    denied("duplicate first", split.debit, home, v, arm, 4, 1)
    cmd = [sys.executable, "-IB", __file__, tmp]
    subprocess.run([*cmd, "first"], check=True)
    a = src / "runs/s1/attempts/a"
    with j.locked(a.parent.parent / "run.lock"):
        denied("old worker live", split.inactive, a)
    export = src / "export"
    # Replace only the production tensor dimensions for this single-parameter mock.
    with patch.object(
        j, "qwen_shape", lambda w: list(w) == ["lora"] and w["lora"].numel() == 160
    ):
        anchor = split.close_first(a, export)
        denied("duplicate publication", split.close_first, a, export)
        c = dict(
            mode="local",
            identity=digest(i),
            source=str(export),
            run=sid,
            generation=i["generation"],
            instance=i["instance"],
        )
        lab = tmp / "Lab"
        ready = tmp / "verified"
        denied("not verified", split.certify, c, lab, ready, nonce, anchor["point"])
        j.put(lab / "VERIFIED", dict(point="a" * 64))
        denied("forged pointer", split.certify, c, lab, ready, nonce, "a" * 64)
        (lab / "VERIFIED").rename(lab / "forged")
        assert puller.pull(c, lab)["verified"] == 1
        r = split.certify(c, lab, ready, nonce, anchor["point"])
    b = tmp / "returned"
    shutil.copytree(ready, b)
    receipt = r["receipt"]
    proof = j.get(b / "LAB_VERIFIED")
    j.put(b / "LAB_VERIFIED", dict(proof, nonce="e" * 64))
    denied("forged verification", split.check_return, v, anchor, b, receipt)
    j.put(b / "LAB_VERIFIED", proof)
    denied("wrong receipt", split.check_return, v, anchor, b, "d" * 64)
    denied(
        "wrong parent", split.check_return, v, dict(anchor, point="a" * 64), b, receipt
    )
    f = b / "train/state-001.pt"
    f.rename(tmp / "missing")
    denied("missing checkpoint", split.check_return, v, anchor, b, receipt)
    (tmp / "missing").rename(f)
    f = b / "train/online/step-002/adapter_model.safetensors"
    real = f.read_bytes()
    f.write_bytes(b"wrong")
    denied("wrong sync", fix["hook"].sync, [None] * 4, b / "train", 2, "x", fix["fp"])
    f.write_bytes(real)
    denied("wrong method", split.debit, home, v, "isdpo", 5, 1)
    with patch("time.time", return_value=v["deadline"] + 1):
        denied("expired while waiting", split.debit, home, v, arm, 5, 1)
    assert split.check_return(v, anchor, b, receipt) == i
    split.debit(home, v, arm, 5, 1)
    subprocess.run([*cmd, "second"], check=True)
    denied("duplicate return", split.debit, home, v, arm, 5, 1)
    denied("overrun", split.debit, home, v, arm, 6, 1)
    result = j.get(tmp / "new/actual")
    expected = j.get(tmp / "expected")
    assert all(result[k] == expected[k] for k in expected if k not in ("chain", "rows"))
    assert (
        result["chain"][1] == expected["chain"][1]
        and result["rows"][1] == expected["rows"][1]
    )
    assert expected["rows"][0].items() <= result["rows"][0].items()
    assert result["cursor"] == 2 and result["next_seed"] == 100256
    return dict(
        status="CPU_PASS",
        max_abs=0,
        rejected=reject,
        slots=6,
        seconds=7200,
        isolated=True,
        child_processes=2,
        optimizer_updates=result["updates"],
        next_seed=result["next_seed"],
        next_question=result["next_id"],
        lr=result["lr"],
        protocol_steps=64,
        simulation="one parameter CPU, synthetic slots, mocked rank pipes and device RNG",
    )


if __name__ == "__main__":
    tmp = Path(sys.argv[1])
    if len(sys.argv) > 2:
        child(tmp, sys.argv[2])
    else:
        tmp.mkdir()
        print(json.dumps(exercise(tmp)), flush=True)
        for m in ["m1", arm]:
            print(json.dumps({m: stream(tmp, m)}), flush=True)
