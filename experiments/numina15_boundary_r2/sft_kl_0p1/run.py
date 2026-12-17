"""Resumable single-arm supervisor. All artifacts are local to this experiment."""
import os as _kbat_os
import csv
import fcntl
import json
import math
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ARM = Path(__file__).resolve().parent
EXP = ARM.parent
CURE = Path(_kbat_os.environ['KBAT_CURE_ENV'] + '/bin')
BASE = _kbat_os.environ['KBAT_PYTHON']
os.environ.update(PATH=f"{CURE}:{os.environ['PATH']}", HF_HOME=_kbat_os.environ['HF_HOME'],
                  HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",PYTHONUNBUFFERED="1",
                  OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",
                  WANDB_MODE="disabled",PYTHONDONTWRITEBYTECODE="1",TMPDIR=_kbat_os.environ['KBAT_TMP'])
LOG = ARM/"logs"
LOG.mkdir(exist_ok=True)


def write(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2)+"\n")
    tmp.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def note(stage, **fields):
    row = dict(time=stamp(), stage=stage, **fields)
    write(ARM/"status.json",row)
    print(json.dumps(row),flush=True)


def devices(stage, minimum, maximum):
    while True:
        def query(flag):
            raw = subprocess.check_output(["nvidia-smi",flag,"--format=csv,noheader,nounits"],text=True)
            return [line.split(", ") for line in raw.splitlines()]
        busy = {r[0] for r in query("--query-compute-apps=gpu_uuid")}
        available = [idx for idx,uuid,model in query("--query-gpu=index,uuid,name")
                     if uuid not in busy and "RTX 6000 Ada" in model and 0<=int(idx)<8]
        if len(available)>=minimum:
            return ",".join(available[:maximum])
        note("waiting for available GPUs",next_stage=stage,free_devices=available,required=minimum)
        time.sleep(45)


def run(name, args, gpu="", marker=True):
    done = LOG/(name+".done.json")
    if marker and done.exists(): return
    logfile = LOG/f"{name}-{time.time_ns()}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    note(name, gpus=gpu, log=str(logfile.name))
    start = time.monotonic()
    with logfile.open("w") as f:
        rc = subprocess.call(list(map(str,args)),cwd=EXP,env=env,stdout=f,stderr=subprocess.STDOUT)
    row = dict(stage=name, elapsed=time.monotonic()-start, gpus=gpu, code=rc, log=str(logfile.name))
    with (ARM/"cost.jsonl").open("a") as f: print(json.dumps(row),file=f)
    if rc: raise RuntimeError(f"{name} exited {rc}, see {logfile}")
    if marker: write(done,row)


def train(stage):
    if (LOG/f"{stage}.done.json").exists(): return
    gpu = devices(stage,4,4)
    run(stage,[CURE/"torchrun","--standalone","--nproc_per_node=4",ARM/"train.py",stage],gpu)


def metrics(stage):
    return {r["step"]:r for r in map(json.loads,(ARM/stage/"steps.jsonl").read_text().splitlines())}


def smoke_gate():
    import torch
    a,b = metrics("smoke"),metrics("resume")
    native = json.loads((EXP/"runs/sft_pilot/step_metrics.jsonl").open().readline())
    assert set(a)=={1,2} and set(b)=={2}
    assert abs(a[1]["kl"]) < 1.e-5 and a[2]["kl"]>1.e-6
    assert abs(a[1]["ce"]-native["train/loss"])<0.003
    comparisons={}
    for key in ["ce","kl","total","gradient_norm","lr","next_lr"]:
        comparisons[key] = [a[2][key],b[2][key]]
        assert math.isclose(*comparisons[key],rel_tol=.005,abs_tol=2.e-5),comparisons
    for name,step in [("smoke",1),("smoke",2),("resume",2)]:
        folder=ARM/name/"checkpoints"/f"global_step_{step}"
        for kind in ("model","optim","extra_state"):
            assert len(list(folder.glob(kind+"_world_size_4_rank_*.pt")))==4
        state=torch.load(folder/"data.pt",weights_only=False,map_location="cpu")
        assert state["_snapshot"]["_snapshot_step"]+state["_steps_since_snapshot"]==step
    write(ARM/"smoke_validation.json",dict(first_step=a[1],baseline_first_ce=native["train/loss"],
          resumed_step2=comparisons,loader_cursors=[1,2,2],optimizer_and_model_shards_per_checkpoint=4))


def main():
    with (ARM/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run("objective-check",[CURE/"python",ARM/"objective.py"])
        train("smoke")
        train("resume")
        smoke_gate()
        train("formal")
        m=metrics("formal")
        assert set(m)==set(range(1,126)) and abs(m[1]["kl"])<1.e-5
        base_steps=list(map(json.loads,(EXP/"runs/sft_pilot/step_metrics.jsonl").read_text().splitlines()))
        assert all(math.isclose(m[r["step"]]["next_lr"]*1000,r["train/lr(1e-3)"],abs_tol=1.e-14) for r in base_steps)
        scores={}
        for step in [63,125]:
            merged=ARM/f"merged_step_{step}"
            view=ARM/f"eval_step_{step}"
            folder=ARM/"formal/checkpoints"/f"global_step_{step}"
            run(f"merge-{step}",[CURE/"python","-m","verl.model_merger","merge","--backend","fsdp",
                                 "--local_dir",folder,"--target_dir",merged])
            run(f"view-{step}",[BASE,EXP/"scripts/make_eval_view.py",merged,view])
            if not (LOG/f"selection-{step}.done.json").exists():
                gpu=devices(f"Validation step {step}",1,8)
                run(f"selection-{step}",[BASE,ARM/"evaluate_val.py","selection",str(step),view,"--gpus",gpu],gpu)
            scores[step]=json.loads((ARM/f"evaluation/{step}/selection/complete.json").read_text())["selection_score"]
        step=max(scores,key=lambda s:(scores[s],-s))
        write(ARM/"selection.json",dict(selected=step,scores=scores,tie_break="earlier"))
        if not (LOG/"val32.done.json").exists():
            gpu=devices("selected checkpoint Validation K32",1,8)
            run("val32",[BASE,ARM/"evaluate_val.py","val32",str(step),ARM/f"eval_step_{step}","--gpus",gpu],gpu)
        run("report",[BASE,ARM/"report.py"])
        note("complete",report="SFT_KL_0P1_REPORT.md")


if __name__=="__main__":
    try: main()
    except Exception as exc:
        note("stopped",error=repr(exc))
        raise
