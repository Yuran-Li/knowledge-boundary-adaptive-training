"""CPU-only independent reconstruction of the one-pass DAG roster and evidence."""

import argparse
import json
import os
import sys
from collections import Counter
from graphlib import TopologicalSorter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.scientific_config import resolve
from src.kbat.baseline import loader, core
from src.kbat.common import digest, read, sha, write


def verify(w, prior, rq, partial=False):
    folder = w / "dag"
    cfg = resolve("m1-f", platform="vast", suite="level2")[1]["recipe"]
    rows, batches, _ = loader.dataset(cfg)
    src = {a["id"]: a for a in rows}
    freeze = read(folder / "freeze.json")
    known = read(prior / "bank.json")["graphs"]
    assert (
        len(src) == len(rows) == 1024
        and len(known) == 184
        and len(freeze["new"]) == 840
    )
    assert set(src) - known.keys() == freeze["new"].keys()
    assert (
        digest(batches) == freeze["order"]
        and sha(prior / "bank.json") == freeze["prior"]
    )
    assert sha(rq / "protocol.md") == freeze["policy"]
    tok = core.tokenizer(core.Q)
    inventory = {}
    kinds = Counter()
    sizes = []
    limits = []
    shorter = []
    edge_reductions = 0
    for q, r in src.items():
        text = r["verified_solution"]
        file = known[q]["file"] if q in known else q + ".json"
        path = folder / "graphs" / file
        if not path.exists() and partial:
            continue
        doc = read(path)
        assert (
            not path.is_symlink() and doc["qid"] == q and doc["dag"]["status"] == "OK"
        )
        source = digest([r["problem"], text])
        item = dict(file=file, sha=sha(path), source=source)
        inventory[q] = item
        nodes = doc["dag"]["nodes"]
        if q in known:
            assert item == known[q] and sha(rq / "graphs" / file) == item["sha"]
            kinds["prior"] += 1
        else:
            assert doc["reference_sha"] == source
            call = folder / ("review" if "review_class" in doc else "calls") / q
            result = read(call / "result.json")
            assert (
                result["result"] == doc
                and digest(read(call / "binding.json")) == result["binding"]
            )
            matched = [
                f for f in call.glob("*.receipt.json") if sha(f) == result["receipt"]
            ]
            assert len(matched) == 1
            raw = read(matched[0])
            inp = matched[0].with_name(
                matched[0].name.replace(".receipt.", ".request.")
            )
            assert (
                raw["request"] == sha(inp) and read(inp)["binding"] == result["binding"]
            )
            body = read(inp)["body"]
            assert (
                body["model"] == raw["reply"]["model"] == freeze["model"]
                and body["store"] is False
            )
            assert [m["role"] for m in body["messages"]] == ["developer", "user"]
            obj = json.loads(body["messages"][1]["content"])
            if "review_class" in doc:
                assert (
                    obj.pop("prior_issue")
                    and not (folder / "calls" / q / "result.json").exists()
                )
            assert digest(obj) == freeze["new"][q]
            assert obj == dict(
                problem=r["problem"],
                solution_lines=[
                    [i, s] for i, s in enumerate(text.splitlines()) if s.strip()
                ],
            )
            choice = raw["reply"]["choices"][0]
            assert choice["finish_reason"] == "stop"
            data = json.loads(choice["message"]["content"])
            assert data["status"] == "OK"
            kinds[doc.get("review_class", "first")] += 1
            old = {}
            new = {}
            for a, b in zip(data["nodes"], nodes, strict=True):
                assert (
                    a["id"] == b["id"]
                    and a["premise"].strip() + "→" + a["result"].strip() == b["claim"]
                )
                assert {text.splitlines()[i] for i in a["lines"]} == {
                    s[2] for s in b["ref"]
                }
                assert set(b["parents"]) <= set(a["parents"])
                for d, n in ((old, a), (new, b)):
                    d[n["id"]] = set(n["parents"]).union(*(d[x] for x in n["parents"]))
                assert old == new
                edge_reductions += len(a["parents"]) - len(b["parents"])
        parents = {n["id"]: set(n["parents"]) for n in nodes}
        assert 0 < len(nodes) == len(parents)
        assert set(TopologicalSorter(parents).static_order()) == set(parents)
        for n in nodes:
            assert len(n["parents"]) == len(parents[n["id"]])
            assert (
                n["claim"].strip() and n["criterion"] and n["equivalence"] and n["ref"]
            )
            assert all(
                0 <= a < b <= len(text) and text[a:b] == s for a, b, s in n["ref"]
            )
        from src.kbat.online_f2.knowledge import Graph

        g = Graph.load(r, path, item["sha"])
        sizes.append(len(g.nodes))
        for v in (g.static(), frozenset(g.order)):
            ids = core.encode(tok, core.Q, r["problem"] + cfg["wrapper"] + g.render(v))
            assert (
                len(ids) <= cfg["teacher_limit"]
                and len(ids) + 8192 <= cfg["forward_capacity"]
            )
            (limits if len(v) == len(g.order) else shorter).append(len(ids))
    if not partial:
        seal = read(folder / "seal.json")
        assert (
            len(inventory) == 1024 and inventory == read(folder / "bank.json")["graphs"]
        )
        assert seal["bank"] == sha(folder / "bank.json") and seal["freeze"] == sha(
            folder / "freeze.json"
        )
        assert (
            sum(sizes) == seal["nodes"]
            and len(list((folder / "graphs").glob("*.json"))) == 1024
        )
    result = dict(
        complete=not partial,
        verified=len(inventory),
        missing=1024 - len(inventory),
        sources=dict(kinds),
        nodes=sum(sizes),
        avg_nodes=mean(sizes),
        max_nodes=max(sizes),
        max_teacher_tokens=max(limits + shorter),
        transitive_edges_removed=edge_reductions,
        inventory=digest(inventory),
        order=digest(batches),
    )
    if not partial:
        write(w / "bank-audit.json", result)
    print(result)


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    p = argparse.ArgumentParser()
    for k in ("w", "prior", "rq"):
        p.add_argument(k, type=Path)
    p.add_argument("--partial", action="store_true")
    verify(**vars(p.parse_args()))
