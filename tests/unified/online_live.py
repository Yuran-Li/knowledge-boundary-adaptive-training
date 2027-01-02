"""Replay the one full historical batch covered by the sealed single-response pilot."""

import os
import runpy
import socket
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from research.scientific_config import resolve
from src.kbat.baseline import loader, core
from src.kbat.common import read, sha, digest
from src.kbat.online_f2.branch import Branch, Config
from src.kbat.online_f2.knowledge import load_bank, Prompts
from src.kbat.online_f2.live import Live, receive, send
from src.kbat.online_f2.judge import Pending
from src.kbat.science.batch import Routing


def run(tmp, prior, rq, paid, zero):
    agent = runpy.run_path(str(root / "scripts/online_final_luna.py"))
    recipe, plan = resolve("m1-f", platform="vast")
    cfg = plan["recipe"]
    rows, order, _ = loader.dataset(cfg)
    bank = load_bank(
        rows, prior / "bank.json", graph_root=rq / "graphs", complete=False
    )
    tok = core.tokenizer(core.Q)
    base = Path(read(rq / "source_manifest.json")["train"])
    score = read(base / "score-003.json")
    grade = read(base / "graded-003.json")
    assert read(base / "commit-003.json")["scoring"] == sha(base / "graded-003.json")
    assert read(base / "commit-002.json")["version"] == score["version"]
    batch = score["batch"]
    keys = score["keys"]
    ys = []
    for k in keys:
        d = read(base / "online/step-003" / (k + ".json"))
        assert digest(d["record"]) == d["sha"] and d["record"]["key"] == k
        ys.append(d["record"]["token_ids"])
    pairs = [core.prompt_pair(tok, core.Q, cfg, rows[i]) for i in batch["index"]]
    route = Routing.bind(recipe, pairs, ys, grade["rewards"])
    route.verify(grade)
    assert [i for i, p in enumerate(route.plans) if p.action == "OPSD"] == [5]
    q = batch["ids"][5]
    old = read(zero / "inputs/data/inputs" / q)
    expected = {a["key"]: a for a in old["rows"]}
    pilot = {}
    for uid, j in (read(paid / "manifest.json") | read(paid / "repairs.json")).items():
        if j["mode"] != "single" or j["items"][0]["qid"] != q:
            continue
        receipt = paid / "receipt" / (uid + ".json")
        seal = read(paid / "settled" / receipt.name)
        if seal["status"] != "OK":
            continue
        i = j["items"][0]
        assert (
            sha(receipt) == seal["receipt"]
            and read(receipt)["input_hash"] == j["input_hash"]
        )
        data = read(prior / "pilot/requests" / (i["request"] + ".json"))
        assert digest(data) == i["input"]
        pilot[digest(data)] = read(receipt)["reply"]
    assert len(pilot) == 8

    class Replay:
        calls = 0

        def call(self, folder, identity, data, prompt, parse, kind):
            from src.kbat.common import write

            assert (
                kind == "judge"
                and prompt == data["instructions"] + " Only output JSON."
            )
            result = parse(pilot[digest(data)])
            write(folder / "result.json", dict(result=result), exclusive=True)
            self.calls += 1
            return "OK"

    seal = sha(prior / "bank.json")
    client = Live(tmp, "fixture", seal, SimpleNamespace(store=base))
    branch = Branch(
        Config("adaptive_f2", 1, 5e-6, 64, 1.0, "preserve_grpo", True),
        bank,
        Prompts(tok, cfg["wrapper"]),
        client,
    )

    def apply():
        return branch.transform(batch, route, keys, ys, cfg)

    service = agent["BatchJudge"](
        tmp / "lab", "fixture", seal, bank, order, cfg, tok, Replay(), 4
    )

    def server():
        for n in range(2):
            conn, _ = s.accept()
            with conn:
                req = receive(conn)
                reply = service.process(req)
                if not n:
                    continue
                send(conn, reply)

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.bind(str(tmp / "judge.sock"))
        s.settimeout(10)
        s.listen(1)
        with ThreadPoolExecutor(1) as pool:
            work = pool.submit(server)
            try:
                r, audit = apply()
            except Pending:
                work.result()
                raise
            work.result()
    r2, a2 = apply()
    assert r == r2 and a2["judge"]["cache_hit"] and not audit["judge"]["cache_hit"]
    assert service.queue.calls == 8
    for j, x, h, y, w in r.jobs:
        assert y == ys[j] and x == pairs[j // 8][0]
        if 40 <= j < 48:
            rec = expected[keys[j]]
            assert rec["y"] == y and r.denominators[j] == 8 * len(
                {i // 8 for i in route.denominators}
            )
            assert (
                w == {"online_forward": 1.0}
                and h
                == branch.prompts.get(
                    bank[q], set(audit["questions"][5]["slots"][j % 8]["visible"])
                )[0]
            )
        else:
            assert x == h and isinstance(w, tuple)
    req = read(tmp / "lab/step-003/request.json")
    req["rows"][0]["tokens"][0] += 1
    try:
        service.process(req)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted wrong trajectory")
    assert service.queue.calls == 8
    print(
        "PASS 128 archived answers, all 8 Zero pilot receipts, authenticated-socket disconnect before delivery, replay without redispatch, slot tamper rejection, prompt isolation"
    )


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d, 0o700)
        run(Path(d), *map(Path, sys.argv[1:]))
