"""Bind actual mixed/zero G8 batches. No historical label survives an answer mismatch."""

import csv
import json
from pathlib import Path

from research.scientific_config import resolve

from ..baseline import core, loader
from ..common import digest, read, sha, write
from ..science.batch import Routing
from .knowledge import Prompts, load_bank

METHODS = (
    "full_solution",
    "full_dag",
    "shared_static",
    "shared_matched",
    "adaptive_f2",
)


class Archive:
    def __init__(self, root, out):
        self.root = root
        self.out = out
        self.old = root / "kbat-artifacts/validation/cpu/rq3-online-f2-v1"
        self.rq = (
            root
            / "knowledge-boundary-adaptive-training/runs/research/qwen1024-rq2-opsd184-dag-cpu-v1"
        )
        self.m = Path(read(self.rq / "source_manifest.json")["train"])
        self.data = root / "kbat-runs/rq3-zero-v2-68774842-8bbb4c8/inputs/data"
        self.dp = read(self.data / "plan.json")
        self.selection = read(out / "selection.json")
        assert self.selection["bank"] == sha(self.old / "bank.json")
        self.recipe, plan = resolve("m1-f")
        self.cfg = plan["recipe"]
        data = loader.dataset(self.cfg)[0]
        self.rows = {v["id"]: v for v in data}
        self.bank = load_bank(
            data, self.old / "bank.json", complete=False, graph_root=self.rq / "graphs"
        )
        self.tok = core.tokenizer(core.Q)
        self.prompts = Prompts(self.tok, self.cfg["wrapper"])
        assert self.dp["config"]["wrapper"] == self.cfg["wrapper"]
        assert read(self.old / "VALIDATION.json")["files"]["disclosures.csv"] == sha(
            self.old / "disclosures.csv"
        )
        with (self.old / "disclosures.csv").open() as f:
            self.knowledge = {r["key"]: r for r in csv.DictReader(f)}
        run = root / "kbat-runs/grpo-e2-20261230T230619Z"
        self.v = run / "g0/vault" / run.name / "vast68774842/g0"
        self.files = read(self.v / "indexes" / self.selection["point"])["files"]

    def obj(self, k):
        p = self.v / "objects" / self.files[k]
        assert sha(p) == self.files[k]
        return read(p)

    def checkpoint(self, row):
        return self.m / ("state-%03d.pt" % (row["step"] - 1))

    def batch(self, row):
        n = row["step"]
        suffix = f"{n:03}"
        on = row["source"] == "m1f"

        def get(k):
            name = f"{k}-{suffix}.json"
            return read(self.m / name) if on else self.obj(name)

        grade, score, auto = map(get, ["graded", "score", "auto"])
        ids = score["batch"]["ids"]
        keys = score["keys"]
        assert len(set(keys)) == 128
        assert grade["request"] == digest(score) and score["step"] == n
        if on:
            assert sha(self.m / f"score-{suffix}.json") == row["score"]
            before = read(self.m / f"commit-{n - 1:03}.json")
            assert (
                before["sha"] == row["prev"] and before["version"] == score["version"]
            )
            assert (
                sha(self.m / f"online/step-{suffix}/adapter_model.safetensors")
                == score["fp"]
            )
            assert (
                get("commit")["row"] == sha(self.m / f"step-{suffix}.json")
                and get("commit")["scoring"] == sha(self.m / f"graded-{suffix}.json")
                and grade["auto"] == sha(self.m / f"auto-{suffix}.json")
            )
            rank = {v["j"]: v for r in get("step")["shards"] for v in r["members"]}
            assert all(int(v["device"]) == i // 8 % 4 for i, v in rank.items())
        pairs = [
            core.prompt_pair(self.tok, core.Q, self.cfg, self.rows[q]) for q in ids
        ]
        ys = []
        for j, k in enumerate(keys):
            key = f"online/step-{suffix}/{k}.json"
            obj = read(self.m / key) if on else self.obj(key)
            rec = obj["record"]
            a = auto["slots"][j]
            y = rec["token_ids"]
            assert (
                k == rec["key"] == a["key"] and digest(rec) == obj["sha"] == a["output"]
            )
            assert (
                a["id"] == ids[j // 8]
                and a["draw"] == j % 8
                and rec["prompt_sha"] == digest(pairs[j // 8][0])
            )
            assert (
                rec["adapter_sha"] == score["fp"]
                and a["ids_sha"] == digest(y)
                and a["reward"] == grade["rewards"][j]
            )
            assert rec["seed"] == 100000 + 128 * (n - 1) + j
            ys.append(y)
        route = Routing.bind(self.recipe, pairs, ys, grade["rewards"])
        if on:
            route.verify(grade)
        else:
            Routing.bind(
                resolve("grpo", epochs=2)[0], pairs, ys, grade["rewards"]
            ).verify(grade)
        options = {}
        graphs = {}
        for j, x, h, y, w in route.jobs:
            if on:
                meta = rank[j]
                assert (
                    digest(x) == meta["prompt"]
                    and digest(h) == meta["context"]
                    and digest(y) == meta["tokens"]
                    and route.denominators[j] == meta["divisor"]
                )
                if isinstance(w, tuple):
                    assert (
                        meta["old"] == "pre_update_actor_detach"
                        and w[1] == meta["advantage"]
                    )
            if isinstance(w, tuple):
                continue
            options[j] = {"full_solution": h}
            if not on:
                continue
            q = ids[j // 8]
            k = keys[j]
            g = self.bank[q]
            if q not in graphs:
                f = self.data / "inputs" / q
                assert sha(f) == self.dp["files"][q]
                graphs[q] = read(f)
            packet = graphs[q]
            r = packet["rows"][j % 8]
            d = self.knowledge[k]
            assert (
                r["key"] == k
                and d["qid"] == q
                and packet["x"] == x
                and packet["h"] == h
                and r["y"] == y
                and r["mask"] == [1] * len(y)
            )
            for mode in METHODS[1:]:
                sub = frozenset(json.loads(d[mode]))
                teacher = self.prompts.get(g, sub)[0]
                assert len(teacher) == int(d[mode + "_input"])
                if mode == "adaptive_f2":
                    assert teacher == packet["pi"][r["pi"]]
                if mode == "full_dag":
                    assert teacher == packet["pi"][packet["all"]]
                options[j][mode] = teacher
        assert (
            len(options) == row["D_slots"]
            and len(route.jobs) == row["D_slots"] + row["G_slots"]
        )
        return score, route, options


def verify(root, out):
    import torch
    from safetensors import safe_open

    a = Archive(root, out)
    records = []
    for source in ("primary", "secondary"):
        for row in a.selection[source]:
            n = row["step"]
            score, route, options = a.batch(row)
            record = dict(
                source=source,
                step=n,
                version=score["version"],
                batch=digest(score),
                teacher=digest(options),
                slots=len(route.jobs),
            )
            if source == "primary":
                p = a.checkpoint(row)
                assert sha(p) == row["prev"]
                ck = torch.load(p, mmap=True, weights_only=True, map_location="cpu")
                assert (
                    ck["step"] == n - 1
                    and ck["version"] == score["version"]
                    and ck["updates"] == n - 1
                    and len(ck["ranks"]) == 3
                )
                optim = ck["optimizer"]
                group = optim["param_groups"][0]
                assert len(optim["state"]) == len(ck["adapter"]) == 504 and all(
                    x["step"].item() == n - 1 for x in optim["state"].values()
                )
                assert (
                    group["lr"]
                    == ck["schedule"]["lr"]
                    == read(a.m / f"step-{n:03}.json")["lr"]
                )
                with safe_open(
                    a.m / f"online/step-{n:03}/adapter_model.safetensors",
                    framework="pt",
                    device="cpu",
                ) as sf:
                    assert set(sf.keys()) == ck["adapter"].keys()
                    assert all(
                        torch.equal(sf.get_tensor(k), v)
                        for k, v in ck["adapter"].items()
                    )
                record.update(
                    lr=group["lr"],
                    rng=[digest(bytes(ck["gpu"].tolist()))]
                    + [digest(r["gpu"]) for r in ck["ranks"]],
                    state=row["prev"],
                )
            records.append(record)
            print(source, n, "identity PASS", flush=True)
    write(
        out / "state_audit.json",
        dict(selection=sha(out / "selection.json"), batches=records),
    )
