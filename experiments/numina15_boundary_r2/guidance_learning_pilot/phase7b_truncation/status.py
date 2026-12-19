from shared import *
import time


def status(plan):
    files = list((ROOT / "suffix").glob("*.json"))
    n = sum(plan["shards"][p.stem][0] for p in files)
    costs = [read(p) for p in (ROOT / "cost").glob("*.json")]
    now = time.time()
    work = [p for p in files if "smoke" not in p.name]
    active = [x["gpu"] for x in costs if "end" not in x]
    # Ignore cold starts and smoke. Early estimates assume the current
    # workers can sustain the observed mean service time per response.
    rate = 0
    if work and active:
        seconds = 0
        for p in work:
            x = read(p)
            seconds += x["end"] - x["start"]
        rate = (n - 8) * len(active) / seconds
    hours = sum(x.get("end", now) - x["start"] for x in costs) / 3600
    return dict(
        timestamp=time.ctime(),
        smoke=(ROOT / "smoke.json").exists(),
        responses=n,
        total=plan["count"],
        shards=len(files),
        graded_shards=len(list((ROOT / "graded").glob("*.json"))),
        gpu_hours=round(hours, 3),
        active=active,
        inference_done=(ROOT / "inference.json").exists(),
        eta=time.ctime(now + (plan["count"] - n) / rate)
        if rate and n < plan["count"]
        else None,
    )


if __name__ == "__main__":
    print(status(read(ROOT / "preflight.json")))
