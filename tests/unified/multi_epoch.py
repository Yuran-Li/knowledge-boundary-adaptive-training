"""CPU-only checks for the unified candidate, using frozen metadata and toy tensors."""

import os, random, sys, tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research import records, unified_archive, puller, checkpoints, journal
from research.scientific_config import resolve
from src.kbat.baseline import core, loader
from src.kbat.common import digest, read, sha, lines, write
from src.kbat.unified import (
    device,
    epochs,
    evaluation,
    launch,
    pipeline,
    replica,
    retention,
)
from src.kbat.unified.offline import Offline
from src.kbat.unified.trainer import Trainer
from src.kbat.unified.state import State, Journal, identity

POLICY = dict(
    policy="milestone", every=64, weights_only=True, keep_last=2, lab_keep_last=2
)
HYBRID = dict(
    epochs=2,
    logical=8,
    train=8,
    rollout=8,
    hybrid="resident-kv-v1",
    placement="weighted",
    rollout_order="length",
    checkpoint=POLICY,
)
SOURCE = "a" * 40


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("accepted invalid operation")


def continuity(root):
    class Run(Offline):
        profile = Offline.profile | HYBRID

        def backup(self, m):
            super().backup(m)
            n = m["generation"]
            if self.interrupt and n == 64:
                assert launch.pause(self.root, "fixture", SOURCE)["observed"] == 64

    def job(folder, interrupt=False):
        random.seed(42)
        torch.manual_seed(42)
        np.random.seed(42)
        svc = Run()
        svc.root, svc.interrupt = folder, interrupt
        return Trainer("isdpo", "fixture", SOURCE, folder, svc)

    a, b = root / "reference", root / "restart"
    first = job(b, True)
    paused = first.run()
    assert paused["status"] == "PAUSED" and paused["cursor"] == 64
    assert not (b / "model.json").exists() and len(first.service.lookups) == 1
    assert read(b / "recovery.json")["retention"]["states"] == [64]
    with Journal(b, first.ident) as log:
        packet = log.load(True, first.service.verify_evidence)
        assert (
            packet["cursor"] == 64
            and str(b / "step-064/state.pt") not in Path("/proc/self/maps").read_text()
        )
    mirror = root / "paused"
    replica.replicate(b, mirror, read(b / "recovery.json"))
    restored = root / "restored"
    replica.restore(mirror, restored)
    with Journal(restored, first.ident) as log:
        assert log.load(True)["cursor"] == 64
    resumed = job(b)
    result = resumed.run(resume=True)
    assert not resumed.service.lookups
    assert [t[1:] for t in resumed.service.events if t[0] == "missing"] == [
        (i, 128) for i in range(65, 129)
    ]
    assert read(b / "model.json")["steps"] == 128 and result["updates"] == 96
    reject(launch.pause, b, "fixture", SOURCE)
    other = job(a).run()
    assert other == result | dict(head=other["head"])
    assert first.ident["runtime"]["epochs"] == 2
    with Journal(
        b, dict(first.ident, runtime=dict(first.ident["runtime"], epochs=1))
    ) as log:
        reject(log.load, True)
    for n in (63, 64, 65, 127, 128):
        k = f"step-{n:03}/"
        rec = read(b / k / "commit.json")
        assert rec["state"] == read(a / k / "commit.json")["state"]
        pkt = torch.load(b / k / "state.pt", weights_only=True, map_location="cpu")
        _, u, ema, rng = State.validate(pkt, first.cfg, True)
        assert len(rng["logical"]) == 8 and ema is not None and u == n - (n + 1) // 4
        assert pkt["scheduler"]["lr"] == 5e-6 * (128 - u) / 128
        assert rec["updates"] == u
    with Journal(b, first.ident) as log:
        log.load(True)
        manifest = log.export()
    assert manifest["retention"]["adapters"] == [64, 128]
    assert manifest["retention"]["states"] == [128]
    scope = dict(instance="host", generation="g0")
    target = root / "mirror"
    doc = replica.replicate(b, target, manifest, scope=scope)
    cfg = root / "local.json"
    journal.put(
        cfg,
        dict(
            **checkpoints.context(doc),
            format="unified-v1",
            mode="local",
            source=str(target),
            vault=str(root / "vault"),
        ),
    )
    c, d = puller.settings(cfg)
    puller.pull(c, d, force=True)
    unified_archive.verify(c, d, doc["point"])
    assert unified_archive.validate(c, doc)["manifest"]["generation"] == 128
    reject(
        unified_archive.validate,
        c,
        dict(doc, manifest=dict(manifest, generation=64), phase="trained"),
    )
    print(
        "PASS CPU Hybrid pause, resume, moment/EMA/RNG continuity and Lab archive",
        flush=True,
    )


def plans():
    from src.kbat.isdpo.inputs import slots
    from src.kbat.baseline.state import schedule

    for bad in (0, -1, 1.5, True):
        reject(epochs.batches, bad)
    _, p = resolve("m1")
    c = p["recipe"]
    assert all(schedule(c, i) == epochs.schedule(c, i) for i in range(65))
    _, first, _ = loader.dataset(c)
    frozen = list(lines(core.asset(core.Q + "/train_slots.jsonl")))
    before = random.getstate()
    order = epochs.order_for(first, 3, 42)
    assert random.getstate() == before and order[:64] == first
    roster = epochs.roster_for(order, frozen, 100000)
    assert roster[:8192] == frozen and [r["seed"] for r in roster] == list(
        range(100000, 124576)
    )
    for i in range(3):
        subset = order[64 * i : 64 * i + 64]
        assert sorted(k for b in subset for k in b["index"]) == list(range(1024))
        assert all(b["epoch"] == i + 1 for b in subset)
        if i:
            assert all(a["ids"] != b["ids"] for a, b in zip(subset, first, strict=True))
    for count in (1, 2, 3):
        for m in launch.METHODS:
            _, plan = resolve(m, platform="vast", epochs=count)
            if count == 1:
                assert plan == records.config(core.Q, m, "level1", "vast")
            assert plan["order"] == digest(order[: count * 64])
            assert plan["recipe"]["steps"] == plan["budget"]["batches"] == count * 64
            assert plan["budget"]["slots"] == count * 8192
            assert epochs.schedule(plan["recipe"], 64 * count)["lr"] == 0
    recipe, p = resolve("isdpo", platform="vast", epochs=2)
    svc = NS(profile=HYBRID)
    device.Device.inputs(svc, p, recipe)
    for n in (1, 63, 64, 65, 127, 128):
        b, pairs, rows = device.Device.prepare_batch(svc, n)
        items = slots(svc.cfg, pairs, n, "same")
        assert b == order[n - 1] and rows == roster[(n - 1) * 128 : n * 128]
        assert all(
            (x.seed, digest(x.prompt)) == (y["seed"], y["prompt_sha"])
            for x, y in zip(items, rows, strict=True)
        )
    assert {x.key for x in slots(svc.cfg, pairs, 1, "same")}.isdisjoint(
        x.key for x in slots(svc.cfg, pairs, 65, "same")
    )
    print(
        "PASS frozen parent, 5 recipes x 3 plans, seeds, roster and prompt identities",
        flush=True,
    )


def scoring(root):
    # Two-budget synthetic receipts with conflicting cached labels in epoch one.
    with patch.dict(
        os.environ, KBAT_1024_MODEL=core.Q, KBAT_APPROVED_SCORER=core.integrity()
    ):
        from src.kbat.baseline import reward

        write(root / "binding.json", dict(identity=dict(runtime=HYBRID)))
        order = pipeline.scoring_order(root, 65, reward)
        reject(pipeline.scoring_order, root, 129, reward)
        b = order[64]
        keys = [digest(i) for i in range(128)]
        write(root / "score-065.json", dict(batch=b, keys=keys, step=65, fp="fp"))
        for j, k in enumerate(keys):
            u = b["ids"][j // 8]
            row = reward.rows[b["index"][j // 8]]
            r = dict(
                key=k,
                adapter_sha="fp",
                lora_id=65,
                seed=108192 + j,
                prompt_sha=reward.ev[u]["prompt_sha"],
                cap=8192,
                token_ids=[4, 151645],
            )
            write(
                root / "online/step-065" / (k + ".json"), dict(record=r, sha=digest(r))
            )
            if j % 8 == 0:
                key = reward.request(
                    row["problem"], reward.targets[u], r["token_ids"], 8192
                )[0]
                for step, value in ((1, "0"), (65, "1")):
                    dest = epochs.reward_cache(root, step) / (key + ".json")
                    write(
                        dest,
                        dict(
                            rule=reward.rule, visible=key, reward=value, note="fixture"
                        ),
                    )
                    assert replica.transferable(str(dest.relative_to(root)))
        with patch.object(
            reward, "execute", side_effect=AssertionError("unexpected scoring")
        ):
            for cap in (8192, 4096):
                with patch.object(reward, "order", reward.order):
                    pipeline.grade_later(root, 65, core.cfg(core.Q)["arms"]["m1"], cap)
                assert (
                    read(reward.path(root, 65, cap, "graded"))["rewards"] == ["1"] * 128
                )
    print("PASS epoch-isolated 4K and 8K receipts", flush=True)


def exports(root):
    import struct

    _, plan = resolve("m1", platform="vast", epochs=2)
    rt = dict(HYBRID, suite="level1", platform="vast", adapter="peft-vllm")
    ident = identity("fixture", plan, SOURCE, rt)
    ref = core.asset(core.Q + "/grpo/model.json").parent
    compiled = evaluation.compile_inputs(core.Q)
    runs = set()
    for n in (64, 128):
        folder = root / epochs.model_dir(n)
        write(
            folder / device.CONFIG,
            dict(
                read(ref / device.CONFIG),
                base_model_name_or_path=plan["model_config"]["base"]["id"],
            ),
        )
        with (ref / device.WEIGHT).open("rb") as src, (folder / device.WEIGHT).open(
            "wb"
        ) as dst:
            size = struct.unpack("<Q", src.read(8))[0]
            assert 0 < size < 16000000
            src.seek(0)
            dst.write(src.read(8 + size))
            dst.truncate(os.fstat(src.fileno()).st_size)
        tx = dict(after=digest(n), adapter=sha(folder / device.WEIGHT))
        rec = dict(
            identity=ident,
            cursor=n,
            transaction=digest(tx),
            evidence=tx,
            version=tx["after"],
            updates=n - 1,
        )
        write(root / f"step-{n:03}/commit.json", rec)
        device.export_epoch(root, plan, ident, n)
        args = NS(
            action="plan",
            platform="vast",
            suite="level2",
            model_manifest=folder / "model.json",
        )
        for suite, count in (("level2", 24048), ("level1", 1480)):
            args.suite = suite
            args.platform = "lab" if suite == "level1" else "vast"
            doc = launch.external_student(args, SOURCE)
            tasks = evaluation.requests(doc, compiled)
            assert doc["steps"] == n and doc["checkpoint"] == digest(rec)
            assert len(tasks) == count and doc["suite"] == suite
            if suite == "level1":
                assert tasks == evaluation.requests(read(args.model_manifest), compiled)
            runs.add(doc["identity"]["run_id"])
        link = root / f"epoch-{n // epochs.BATCHES:03}" / "model.json"
        link.parent.mkdir()
        link.symlink_to(args.model_manifest)
        unverified = NS(**(vars(args) | dict(model_manifest=link)))
        reject(launch.external_student, unverified, SOURCE)
        write(args.model_manifest, read(args.model_manifest) | dict(updates=n))
        reject(launch.external_student, args, SOURCE)
    assert len(runs) == 4
    print(
        "PASS both suites at both boundaries and tamper rejection", flush=True
    )


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temp:
        plans()
        scoring(Path(temp) / "scoring")
        exports(Path(temp) / "exports")
        continuity(Path(temp))
