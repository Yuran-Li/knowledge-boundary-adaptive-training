"""In-process GPU workers, exclusive shards. No generation outside the frozen plan."""

from shared import *
import time, subprocess
from status import status


def done(name):
    return ROOT / "suffix" / f"{name}.json"


def pending(plan):
    return [
        k
        for k in plan["shards"]
        if not done(k).exists() and ("smoke" in k or (ROOT / "smoke.json").exists())
    ]


def worker(prefer):
    plan = read(ROOT / "preflight.json")
    from sampler import LLM, LoRARequest, SamplingParams

    for f, digest in plan["model"].items():
        assert sha(MODEL / f) == digest
    tok = tokenizer()
    llm = LLM(
        model=str(MODEL),
        enable_lora=True,
        max_lora_rank=64,
        max_cpu_loras=1,
        max_loras=1,
        dtype="bfloat16",
        max_model_len=plan["context"],
        max_num_seqs=24,
        seed=42,
        gpu_memory_utilization=0.82,
    )
    while True:
        for name in sorted(pending(plan), key=lambda k: k[:2] != prefer):
            with lock(ROOT / "claims" / name) as acquired:
                if not acquired or done(name).exists():
                    continue
                arm = name[:2]
                version = 1 + list(ARMS).index(arm)
                assert (
                    sha(adapter(arm) / "adapter_model.safetensors")
                    == plan["sources"][arm]["adapter"]
                )
                assert (
                    sha(adapter(arm) / "adapter_config.json")
                    == plan["sources"][arm]["config"]
                )
                batch = inputs(name, plan)
                xs = [prefix(r) for r in batch]
                assert all(
                    r["checkpoint"] == arm and len(x) + 4096 <= plan["context"]
                    for r, x in zip(batch, xs, strict=True)
                )
                params = [
                    SamplingParams(**SAMPLE, seed=r["continuation_seed"]) for r in batch
                ]
                for p in params:
                    assert (
                        p.n == 1
                        and p.repetition_penalty == 1
                        and not any(
                            [
                                p.ignore_eos,
                                p.presence_penalty,
                                p.frequency_penalty,
                                p.logits_processors,
                                p.stop,
                                p.stop_token_ids,
                                p.min_tokens,
                                p.truncate_prompt_tokens,
                            ]
                        )
                    )
                start = time.time()
                print("start", name, start)
                result = llm.generate(
                    [dict(prompt_token_ids=x.copy()) for x in xs],
                    params,
                    lora_request=LoRARequest(arm, version, str(adapter(arm))),
                    use_tqdm=False,
                )
                assert set(llm.llm_engine.list_loras()) == {version}
                out = []
                for r, x, res in zip(batch, xs, result, strict=True):
                    assert (
                        list(res.prompt_token_ids) == x == prefix(r)
                        and len(res.outputs) == 1
                    )
                    y = res.outputs[0]
                    item = dict(
                        id=r["id"],
                        j=r["sample_index"],
                        arm=arm,
                        seed=r["continuation_seed"],
                        prefix_sha=hashlib.sha256(bytes_ids(x)).hexdigest(),
                        ids=list(y.token_ids),
                        finish=y.finish_reason,
                        text=y.text,
                    )
                    verify_output(r, item)
                    out.append(item)
                save(
                    done(name),
                    dict(
                        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                        start=start,
                        end=time.time(),
                        items=out,
                    ),
                )
                print(
                    "saved",
                    name,
                    len(out),
                    sum(len(y["ids"]) for y in out),
                    time.time() - start,
                )
                prefer = arm
                break
        else:
            if (ROOT / "smoke.json").exists():
                return
            time.sleep(2)


def smoke(plan):
    tok = tokenizer()
    checks = []
    for arm in ARMS:
        name = arm + "-smoke"
        ys = read(done(name))["items"]
        for r, y in zip(inputs(name, plan), ys, strict=True):
            verify_output(r, y)
            assert (
                not y["text"].startswith("<|im_start|>assistant")
                and 151644 not in y["ids"][:2]
            )
            assert full_text(tok, r, y) == r["text"] + y["text"]
            assert r["prompt_ids"] == tok.encode(r["prompt"])
            checks.append([arm, r["domain"], len(y["ids"]), y["finish"]])
        try:
            save(done(name), read(done(name)))
        except FileExistsError:
            pass
        else:
            raise RuntimeError("duplicate output")
        assert read(done(name))["items"] == ys
    assert len(checks) == 8 and {c[-1] for c in checks} >= {"stop"}
    save(
        ROOT / "smoke.json",
        dict(checks=checks, reloaded=True, duplicate_blocked=True, prefix_exact=True),
    )
    print("smoke passed", checks)


def cards():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.free,memory.total,name",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for line in output.splitlines():
        i, uuid, free, total, name = map(str.strip, line.split(","))
        if int(free) >= 0.82 * int(total) + 4096:
            yield i, uuid, free, total, name


def main():
    plan = read(ROOT / "preflight.json")
    active = {}
    attempts = 0
    failures = 0
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert not subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"]
    )
    signature = dict(commit=git, plan=sha(ROOT / "preflight.json"))
    seal = ROOT / "gpu_protocol_index.json"
    if seal.exists():
        assert read(seal) == signature
    else:
        assert not list((ROOT / "suffix").glob("*.json"))
        save(seal, signature)
    if (ROOT / "inference.json").exists():
        return
    while True:
        for i, (job, info, file) in list(active.items()):
            if job.poll() is None:
                continue
            save(file, dict(info, end=time.time(), exit=job.returncode), True)
            del active[i]
            if job.returncode:
                failures += 1
                print("failed", i, job.returncode)
        if not (ROOT / "smoke.json").exists() and all(
            done(a + "-smoke").exists() for a in ARMS
        ):
            smoke(plan)
        work = pending(plan)
        if not work and not active and (ROOT / "smoke.json").exists():
            save(
                ROOT / "inference.json",
                dict(
                    end=time.time(), digests={k: sha(done(k)) for k in plan["shards"]}
                ),
            )
            return
        if failures >= 3:
            raise RuntimeError("worker failure limit; inspect logs")
        if work and len(active) < min(8, len(work)):
            for i, uuid, free, total, model in sorted(
                cards(), key=lambda r: -int(r[2])
            ):
                if i in active:
                    continue
                tag = f"{i}-{time.time_ns()}"
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=i,
                    CUDA_DEVICE_ORDER="PCI_BUS_ID",
                    VLLM_WORKER_MULTIPROC_METHOD="fork",
                )
                info = dict(
                    gpu=i,
                    uuid=uuid,
                    free=free,
                    total=total,
                    model=model,
                    start=time.time(),
                )
                file = ROOT / "cost" / f"{tag}.json"
                with (ROOT / f"gpu-{tag}.log").open("x") as f:
                    job = subprocess.Popen(
                        [
                            sys.executable,
                            "-Bu",
                            __file__,
                            "worker",
                            list(ARMS)[attempts % 2],
                        ],
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    )
                info["pid"] = job.pid
                save(file, info)
                active[i] = (job, info, file)
                attempts += 1
                print("launch", info)
                if len(active) >= min(8, len(work)):
                    break
        save(ROOT / "status.json", status(plan), True)
        time.sleep(5 if active else 30)


if __name__ == "__main__":
    if sys.argv[1:]:
        assert sys.argv[1] == "worker"
        worker(sys.argv[2])
    else:
        with lock(ROOT / "inference.lock") as ok:
            assert ok
            main()
