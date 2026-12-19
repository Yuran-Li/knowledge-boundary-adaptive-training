"""Score unique continuation prefixes once, never regenerate or rescore inherited stops."""

from shared import *
import subprocess, time
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict


def golds():
    sys.path.insert(0, str(PILOT / "phase5a_kbat"))
    from evaluation5 import data

    prompts = {
        r["id"]: (d, r["prompt"], r["answer"]) for d, rs in data().items() for r in rs
    }
    assert len(prompts) == 2100
    return prompts


def grade_numina(batch):
    data = [dict(text=x["text"], answer=x["gold"]) for x in batch]
    cmd = [
        os.environ["KBAT_VERIFY_PYTHON"],
        "-IB",
        str(PILOT / "phase5a_kbat/grade_numina5.py"),
    ]
    return json.loads(
        subprocess.check_output(cmd, input=json.dumps(data), text=True, timeout=1200)
    )


def grade_omni(batch):
    from src.recovery_matrix.math_regrade import regrade_batches

    cfg = read(Path(os.environ["KBAT_OMNI_GRADER"]))["grader_config"]
    gold = {x["q"]: x["gold"] for x in batch}
    raw = [
        dict(problem_id=x["q"], raw_generation=x["text"], finish_reason=x["finish"])
        for x in batch
    ]
    for _, results in regrade_batches(
        [raw[i : i + 16] for i in range(0, len(raw), 16)], gold, cfg
    ):
        for g in results:
            yield dict(
                reward=g["is_correct"],
                grade=g["grading_status"],
                parseable=g["grading_details"]["pred_parsed"],
                extracted_answer=g["extracted_output"],
            )


def budgets(y):
    # If the sample has already stopped, all larger budgets inherit this exact score.
    n = len(y["ids"])
    return {cap: min(n, cap - 4096) for cap in BUDGETS[1:]}


def grade_shard(name, plan, tok, refs):
    path = ROOT / "suffix" / f"{name}.json"
    output = ROOT / "graded" / path.name
    digest = sha(path)
    if output.exists():
        assert read(output)["source"] == digest
        return
    batch = inputs(name, plan)
    ys = read(path)["items"]
    tasks = defaultdict(list)
    out = []
    for r, y in zip(batch, ys, strict=True):
        verify_output(r, y)
        q = r["id"]
        d, p, gold = refs[q]
        assert (r["domain"], r["prompt"]) == (d, p)
        out.append(dict(id=q, j=y["j"], scores={}))
        for k in sorted(set(budgets(y).values())):
            finish = y["finish"] if k == len(y["ids"]) else "length"
            text = full_text(tok, r, y, 4096 + k)
            if (
                k == len(y["ids"])
                and decode(tok, r["token_ids"]) == r["text"]
                and decode(tok, y["ids"]) == y["text"]
            ):
                assert text == r["text"] + y["text"]
            tasks[d == "Omni"].append(
                dict(q=q, k=k, finish=finish, text=text, gold=gold, index=len(out) - 1)
            )
    for omni, work in tasks.items():
        if omni:
            grades = list(grade_omni(work))
        else:
            with ThreadPoolExecutor(max_workers=6) as pool:
                grades = [
                    g
                    for part in pool.map(
                        grade_numina,
                        [work[i : i + 48] for i in range(0, len(work), 48)],
                    )
                    for g in part
                ]
        for x, g in zip(work, grades, strict=True):
            assert g["reward"] in (0, 1, None)
            assert (g["grade"] in ("ungradable_reference", "grading_failure")) == (
                g["reward"] is None
            )
            out[x["index"]]["scores"][str(x["k"])] = dict(
                g,
                finish=x["finish"],
                text_sha=hashlib.sha256(x["text"].encode()).hexdigest(),
            )
    save(output, dict(items=out, source=digest))
    print(time.ctime(), name, len(out), sum(len(r["scores"]) for r in out))


def main():
    plan = read(ROOT / "preflight.json")
    refs = golds()
    tok = tokenizer()
    assert sha(G / "protocol.json") == plan["protocol"]
    for p in (ROOT / "inputs").glob("*.json"):
        for r in inputs(p.stem, plan):
            assert refs[r["id"]][:2] == (r["domain"], r["prompt"])
    print("Validated all queued prompts against frozen references")
    if sys.argv[1:] == ["check"]:
        assert grade_numina([dict(text="\\boxed{2}", gold="2")])[0]["reward"] == 1
        print("CPU Numina grader OK")
        return
    if (ROOT / "scoring.json").exists():
        return
    pending = set(plan["shards"])
    while pending:
        ready = sorted(k for k in pending if (ROOT / "suffix" / f"{k}.json").exists())
        if not ready:
            time.sleep(10)
            continue
        for k in ready:
            for attempt in range(3):
                try:
                    grade_shard(k, plan, tok, refs)
                    break
                except (subprocess.SubprocessError, RuntimeError) as e:
                    print("grading error", k, attempt, str(e)[:300])
                    if attempt == 2:
                        raise
                    time.sleep(5)
            pending.remove(k)
    save(
        ROOT / "scoring.json",
        dict(
            end=time.time(),
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            digests={k: sha(ROOT / "graded" / f"{k}.json") for k in plan["shards"]},
        ),
    )


if __name__ == "__main__":
    with lock(ROOT / "score.lock") as acquired:
        assert acquired
        main()
