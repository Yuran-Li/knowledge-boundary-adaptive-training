"""One-shot frozen-R1 calibration. No optimizer updates or validation inputs."""

import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "phase6b_eaft")]
from common_e2 import PARENT, a, digest, dump, load, output  # noqa: E402, I001
import objectives  # noqa: E402
import trainer5 as t  # noqa: E402
from safetensors.torch import load_file  # noqa: E402


def available():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu.isdigit()
    query = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-gpu=memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    free, util = map(int, query.split(","))
    if free < 44500 or util > 10:
        raise RuntimeError("insufficient quiet GPU headroom")
    return gpu


def prepare(out):
    seal = load(a.R1_INPUTS / "freeze.json")
    assert digest(a.SHARED_R1) == PARENT
    ck = torch.load(a.SHARED_R1, map_location="cpu", weights_only=False, mmap=True)
    for key in ["order", "encoded", "bank"]:
        assert digest(a.R1_INPUTS / f"cache/{key}.json") == seal[key]
    assert (
        ck["config"] == seal["config"] == digest(a.OUT / "config.yaml")
        and ck["manifest"] == seal["manifest"]
    )
    assert (
        ck["state"]["progress"] == ck["state"]["updates"] == 250 and len(ck["rng"]) == 4
    )
    order = load(a.R1_INPUTS / "cache/order.json")
    assert order == ck["order"] == a.schedule([v["id"] for v in a.manifest()])
    eligible = {
        i
        for i, h in ck["state"]["history"].items()
        if len(h) == 1 and h[0]["correct"] == 0 and h[0]["action"] == "OPSD"
    }
    assert len(eligible) == 570
    selected = [(j, i) for j, i in enumerate(order[1]) if i in eligible][:64]
    adapter = a.SHARED_R1.parent / "round1_adapter"
    file = adapter / "adapter_model.safetensors"
    saved = load_file(str(file))
    assert saved.keys() == ck["adapter"].keys() and all(
        torch.equal(v, saved[k]) for k, v in ck["adapter"].items()
    )
    sha = digest(file)
    plan = [
        dict(
            pos=j,
            id=i,
            batch=251 + j // 8,
            seeds=[a.seed(1, j // 8, (j % 8) * 8 + k) for k in range(8)],
        )
        for j, i in selected
    ]
    spec = dict(
        plan=plan,
        parent=PARENT,
        sha=sha,
        config=a.config(),
        aggregate="original R2 batch, eligible zeros only",
        minimum=10,
        epsilon=1e-8,
    )
    record = out / "selection.json"
    if record.exists():
        assert load(record) == spec
    else:
        dump(record, spec)
    cache = a.C_INPUTS / "formal/C/batches/0251"
    for item in plan:
        j = item["pos"]
        if j >= 8:
            continue
        responses = []
        grades = []
        for seed in item["seeds"]:
            rank = seed % 4
            raw = load(cache / f"roll-{rank}.json")
            assert raw["sha"] == sha and raw["ids"] == order[1][:8]
            slot = raw["seeds"].index(seed)
            responses.append(raw["responses"][slot])
            grades.append(load(cache / f"grades-{rank}.json")[slot])
        dump(
            out / f"roll-{j}.json",
            dict(**item, sha=sha, responses=responses, source="C2-251"),
        )
        dump(out / f"grades-{j}.json", grades)
    return plan, adapter, sha


def generate(out, plan, adapter, sha):
    from sampler import LLM, LoRARequest, SamplingParams

    enc = load(a.R1_INPUTS / "cache/encoded.json")
    c = a.config()
    llm = LLM(
        model=a.MODEL,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=64,
        max_loras=1,
        max_cpu_loras=1,
        max_model_len=5120,
        gpu_memory_utilization=0.82,
        seed=42,
    )
    req = LoRARequest("shared-r1", 251, str(adapter))
    new = [r for r in plan if r["pos"] >= 8]
    assert len(new) * 8 <= 512
    for start in range(0, len(new), 16):
        group = new[start : start + 16]
        if all((out / f"roll-{r['pos']}.json").exists() for r in group):
            continue
        xs = [dict(prompt_token_ids=enc[r["id"]][0]) for r in group for _ in range(8)]
        params = [
            SamplingParams(
                seed=s,
                temperature=c["temperature"],
                top_p=c["top_p"],
                top_k=c["top_k"],
                max_tokens=4096,
            )
            for r in group
            for s in r["seeds"]
        ]
        # A claimed request is never generated again, even after a crash.
        (out / f"request-{start}.lock").touch(exist_ok=False)
        answers = llm.generate(xs, params, lora_request=req, use_tqdm=False)
        assert len(answers) == len(xs) and set(llm.llm_engine.list_loras()) == {251}
        for k, r in enumerate(group):
            responses = []
            for ans in answers[8 * k : 8 * k + 8]:
                v = ans.outputs[0]
                assert (
                    list(ans.prompt_token_ids) == enc[r["id"]][0]
                    and v.finish_reason in ("stop", "length")
                    and 0 < len(v.token_ids) <= 4096
                )
                responses.append(
                    dict(
                        token_ids=list(v.token_ids),
                        text=v.text,
                        finish_reason=v.finish_reason,
                    )
                )
            dump(
                out / f"roll-{r['pos']}.json",
                dict(**r, responses=responses, source="new", sha=sha),
            )
        print("generated", 8 * min(len(new), start + 16), flush=True)


def grade(out, plan, sha):
    by = {v["id"]: v for v in a.manifest()}
    valid = []
    for r in plan:
        j = r["pos"]
        raw = load(out / f"roll-{j}.json")
        assert (
            raw["sha"] == sha
            and all(raw[k] == v for k, v in r.items())
            and len(raw["responses"]) == 8
        )
        path = out / f"grades-{j}.json"
        if not path.exists():
            jobs = [
                dict(text=o["text"], answer=by[r["id"]]["answer"])
                for o in raw["responses"]
            ]
            try:
                gs = t.evaluate_batch(jobs)
            except RuntimeError as exc:
                if "math_verify.errors.TimeoutException" not in str(exc):
                    raise
                from dynamic_k8 import grade_attempts

                gs = grade_attempts(
                    [
                        dict(id=r["id"], seed=s, text=v["text"])
                        for s, v in zip(r["seeds"], jobs, strict=True)
                    ],
                    jobs,
                    out / "timeouts.jsonl",
                )
            dump(path, gs)
        gs = load(path)
        assert len(gs) == 8 and all(
            v["score"] in (0, 1)
            and v["grade"] in ("correct", "incorrect", "unparseable")
            and (v["grade"] == "correct") == bool(v["score"])
            for v in gs
        )
        if not sum(v["score"] for v in gs):
            valid.append(r)
    dump(out / "zeros.json", valid)
    return valid


def measure(opsd, sft):
    x, y = opsd, sft
    a, b = map(lambda z: float(torch.linalg.vector_norm(z)), (x, y))
    dot = float(torch.dot(x, y))
    assert np.isfinite([a, b, dot]).all()
    return dict(
        opsd_norm=a,
        sft_norm=b,
        dot=dot,
        cosine=dot / (a * b) if a * b > 0 else None,
        ratio=b / a if a > 1e-8 else None,
    )


def gradients(out, valid):
    cfg = a.config()
    model, params, _, _ = t.setup()
    params = list(params)
    model.train()
    assert cfg["dropout"] == 0
    seal = load(a.R1_INPUTS / "freeze.json")
    opt = torch.optim.AdamW(
        params,
        lr=cfg["lr"],
        betas=tuple(cfg["betas"]),
        eps=cfg["eps"],
        weight_decay=cfg["weight_decay"],
    )
    state = t.ck.load(
        a.SHARED_R1,
        model,
        opt,
        load(a.R1_INPUTS / "cache/order.json"),
        seal["manifest"],
        seal["config"],
        0,
    )
    fp = t.fingerprint(model)
    assert (
        fp == load(a.C_INPUTS / "formal/C/fork.json")["adapter"]
        and state["progress"] == 250
    )
    assert all(int(v["step"]) == 250 for v in opt.state.values())
    enc = load(a.R1_INPUTS / "cache/encoded.json")
    by_batch = {}
    for r in valid:
        by_batch.setdefault(r["batch"], []).append(r)
    for batch, rows in by_batch.items():
        path = out / f"batch-{batch}.json"
        if path.exists():
            continue
        sums = None
        results = []
        for r in rows:
            x, h, y = enc[r["id"]]
            ys = [
                v["token_ids"] for v in load(out / f"roll-{r['pos']}.json")["responses"]
            ]
            item = dict(**r, trajectories=[len(v) for v in ys], tokens=len(y))
            grads = []
            rng = t.ck.rng_state()
            for kind, seqs in [("OPSD", ys), ("SFT", [y])]:
                t.ck.restore_rng(rng)
                opt.zero_grad(set_to_none=True)
                loss = 0.0
                for seq in seqs:
                    loss += float(
                        objectives.backward(
                            model,
                            x,
                            h if kind == "OPSD" else x,
                            seq,
                            kind,
                            0.0,
                            1 / len(seqs),
                            cfg,
                        )[0]
                    ) / len(seqs)
                item[kind] = loss
                grads.append(torch.cat([p.grad.flatten() for p in params]))
            item.update(measure(*grads))
            results.append(item)
            if sums is None:
                sums = [v.clone() for v in grads]
            else:
                for s, v in zip(sums, grads, strict=True):
                    s.add_(v)
            del grads
        stats = measure(*(s.div_(len(rows)) for s in sums))
        dump(path, dict(batch=batch, n=len(rows), items=results, **stats))
        print("calibrated", batch, len(rows), stats, flush=True)
        del sums
    assert t.fingerprint(model) == fp and all(
        int(v["step"]) == 250 for v in opt.state.values()
    )
    dump(
        out / "gradients.json",
        dict(
            adapter=fp,
            valid=len(valid),
            batches=len(by_batch),
            peak=torch.cuda.max_memory_allocated(),
            params=sum(v.numel() for v in params),
            updates=0,
        ),
    )


def main():
    out = output().parent / "calibration"
    out.mkdir(exist_ok=True)
    if sys.argv[1] == "worker":
        available()
        spec = load(out / "selection.json")
        generate(out, spec["plan"], a.SHARED_R1.parent / "round1_adapter", spec["sha"])
        return
    with (out / "calibration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert (
            load(out.parent / "run.json")["arm"] == "G2"
            and not (out / "gradients.json").exists()
        )
        plan, adapter, sha = prepare(out)
        if sys.argv[1] == "prepare":
            return
        assert sys.argv[1] == "calibrate"
        gpu = available()

        def timed(name, fn):
            start = time.time()
            try:
                fn()
            finally:
                dump(
                    out / f"cost-{name}-{time.time_ns()}.json",
                    dict(stage=name, seconds=time.time() - start, gpu=gpu),
                )

        if not all((out / f"roll-{r['pos']}.json").exists() for r in plan):
            timed(
                "generate",
                lambda: subprocess.run(
                    [sys.executable, "-Bu", __file__, "worker"], check=True
                ),
            )
        valid = grade(out, plan, sha)
        print("valid", len(valid), flush=True)
        available()
        timed("gradients", lambda: gradients(out, valid))


if __name__ == "__main__":
    main()
