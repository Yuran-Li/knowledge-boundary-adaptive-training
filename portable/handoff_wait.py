"""Additional quiet interval before a supervised worker re-acquires its own GPUs."""
import os, time, json, subprocess, fcntl
from pathlib import Path
from contextlib import ExitStack, contextmanager


def query(field, timeout):
    raw = subprocess.check_output(["nvidia-smi", "--query-" + field,
                                   "--format=csv,noheader,nounits"], text=True, timeout=timeout)
    return [list(map(str.strip, line.split(","))) for line in raw.splitlines() if line.strip()]


def log(event, **kw):
    print(json.dumps(dict(event=event, time=time.time(), pid=os.getpid(), **kw)), flush=True)


def wait(devices, ids, stage):
    end = time.monotonic() + 120
    count = 0
    identity = None
    keys = ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS")
    env = {k: os.getenv(k, "all") for k in keys}
    def read(field):
        left = end - time.monotonic()
        if left <= 0:
            raise TimeoutError("device handoff expired")
        return query(field, min(5, left))
    locks = Path(os.getenv("KBAT_DEVICE_LOCKS", devices.ROOT / "runs/locks"))
    locks.mkdir(parents=True, exist_ok=True)
    while time.monotonic() < end:
        info = read("gpu=index,uuid,memory.used,memory.total,memory.free,utilization.gpu")
        apps = read("compute-apps=gpu_uuid,pid")
        ok = devices.candidates(info, apps, os.environ)
        mapping = {r[0]:r[1] for r in info if r[0] in ids}
        if len(mapping) != len(ids) or (identity is not None and identity != mapping):
            log("handoff_denied", stage=stage, expected=identity or ids, actual=mapping, apps=apps, visibility=env)
            raise ValueError("device mapping changed")
        identity = mapping
        busy = False
        fatal = False
        for i, uid, used, total, free, util in info:
            if i not in ids or i in ok:
                continue
            busy = True
            processes = {}
            for gpu, pid in apps:
                if gpu == uid:
                    try:
                        own = os.getsid(int(pid)) == os.getsid(0)
                    except (OSError, ValueError):
                        own = False
                    processes[pid] = "same_session" if own else "external_or_unknown"
            visible = all(v == "all" or {i,uid}.intersection(v.split(",")) for v in env.values())
            fatal |= not visible or "external_or_unknown" in processes.values()
            log("handoff_denied", stage=stage, index=i, uuid=uid, used_mib=used, total_mib=total,
                free_mib=free, min_free_mib=.82*int(total)+4096, util_pct=util, required_util_pct=0,
                processes=processes, required_apps=0, visible=visible, visibility=env,
                reason="process" if processes else ("visibility" if not visible else "unattributed_settling"))
        if fatal:
            raise ValueError("external or unknown occupancy / invalid visibility")
        if not busy:
            # Probe without holding the locks while waiting. The original reservation
            # still takes and holds them and checks the same allocation 5 s later.
            with ExitStack() as handles:
                for name in ["gpu.lock"] + [f"gpu-{i}.lock" for i in ids]:
                    fd = handles.enter_context((locks/name).open("a"))
                    mode = fcntl.LOCK_SH if name == "gpu.lock" else fcntl.LOCK_EX
                    try:
                        fcntl.flock(fd, mode | fcntl.LOCK_NB)
                    except BlockingIOError:
                        log("handoff_denied", stage=stage, lock=name, required=mode,
                            actual="held", apps=apps, mapping=mapping, visibility=env)
                        raise
        count = 0 if busy else count+1
        if count == 3 and time.monotonic() <= end:
            log("handoff_ready", stage=stage, consecutive=count, mapping=mapping)
            return
        if time.monotonic()+2 >= end:
            break
        time.sleep(2)
    raise TimeoutError("device handoff did not stabilize within 120s")


def install(stage):
    from src.kbat import devices
    original = devices.reserve
    if getattr(original, "settling", False):
        return

    @contextmanager
    def reserve(n):
        ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if len(ids) != n or len(set(ids)) != n or not all(i.isdigit() for i in ids):
            raise ValueError("explicit assigned devices required")
        wait(devices, ids, stage)
        with ExitStack() as stack:
            try:
                assigned = stack.enter_context(original(n))
            except (ValueError, OSError) as exc:
                log("original_reservation_denied", stage=stage, error=str(exc), ids=ids,
                    gpu=query("gpu=index,uuid,memory.used,memory.total,memory.free,utilization.gpu",5),
                    apps=query("compute-apps=gpu_uuid,pid",5), required_util_pct=0,
                    min_free_mib="0.82*total+4096", required_apps=0)
                raise
            yield assigned
    reserve.settling = True
    devices.reserve = reserve
