from shared import *
import time, datetime


def status(plan):
    files = list((ROOT / "suffix").glob("*.json"))
    n = sum(plan["shards"][p.stem][0] for p in files)
    costs = [read(p) for p in (ROOT / "cost").glob("*.json")]
    now = time.time()
    start = min([x["start"] for x in costs], default=now)
    hours = sum(x.get("end", now) - x["start"] for x in costs) / 3600
    return dict(
        timestamp=time.ctime(),
        smoke=(ROOT / "smoke.json").exists(),
        responses=n,
        total=plan["count"],
        shards=len(files),
        graded_shards=len(list((ROOT / "graded").glob("*.json"))),
        gpu_hours=round(hours, 3),
        active=[x["gpu"] for x in costs if "end" not in x],
        inference_done=(ROOT / "inference.json").exists(),
        eta=time.ctime(now + (now - start) * (plan["count"] - n) / n)
        if n > 8 and n < plan["count"]
        else None,
    )


if __name__ == "__main__":
    print(status(read(ROOT / "preflight.json")))
