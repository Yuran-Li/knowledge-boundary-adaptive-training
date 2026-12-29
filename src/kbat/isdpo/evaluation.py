"""Level 1 scientific selection and identity checks. No engine or grader imports."""

from hashlib import sha256
from ..common import check, digest
from ..evaluation.protocol import generation, requests

RUN = "qwen1024-isdpo-bikl-g8-8k-level1-v1"
COUNTS = {"Omni": (500, 2), "MATH500": (100, 3), "AIME25": (30, 3), "AIME26": (30, 3)}


def catalog(config, roster):
    config = dict(
        config, views=list(COUNTS), scorers={k: config["scorers"][k] for k in COUNTS}
    )
    config["scorers"].update(AIME25="aime_int_v2", AIME26="aime_int_v2")
    out = []
    for bench, (n, draws) in COUNTS.items():

        def order(row):
            uid = row.get("source_id", row["id"])
            return sha256(f"KBAT-ABSORB-V1|42|{bench}/v1|{uid}".encode()).digest(), uid

        rows = sorted(roster(bench), key=order)
        if bench == "MATH500":
            rows = [r for r in rows if r["pilot"]]
        if bench == "Omni":
            rows = rows[:n]
        check(len(rows) == n, "Level 1 roster")
        for rank, row in enumerate(rows):
            r = dict(row, cap=8192)
            for j, x in enumerate(requests(r, config)):
                if j >= draws:
                    break
                z = dict(
                    bench=bench,
                    version=bench + "/v1",
                    id=r["id"],
                    original=r.get("source_id", r["id"]),
                    rank=rank,
                    draw=j,
                    slot=x["slot"],
                    cap=x["cap"],
                    seed=x["seed"],
                    prompt_sha=digest(r["prompt"]),
                    request_sha=digest(x),
                )
                out.append((z, r, x))
    out.sort(
        key=lambda t: (
            t[0]["draw"],
            t[0]["bench"] != "Omni",
            t[0]["rank"],
            t[0]["bench"],
        )
    )
    check(len(out) == len({z["slot"] for z, _, _ in out}) == 1480, "Level 1 slots")
    return config, out


def authorize(recipe, model, seal):
    expected = dict(
        run_id=RUN + "-I-SDPO-1024",
        steps=64,
        method_id=recipe.method_id,
        kind="lora",
        source="training",
        **{k: seal[k] for k in ("weight_id", "config_sha", "code", "manifest_sha")},
    )
    check(all(model.get(k) == v for k, v in expected.items()), "wrong checkpoint")


def guard(recipe, key, cfg, x, model, table, frozen):
    check(
        model.get("source") == "training"
        and model.get("steps") == 64
        and model.get("method_id") == recipe.method_id
        and key in table
        and cfg == frozen,
        "outside authorized requests",
    )
    z = table[key]
    check(
        z["bench"] in COUNTS
        and 0 <= z["draw"] < COUNTS[z["bench"]][1]
        and z["slot"] == digest([z["id"], z["draw"]]) == x["slot"]
        and z["seed"] == x["seed"]
        and z["cap"] == x["cap"] == 8192
        and z["prompt_sha"] == digest(x["prompt_token_ids"])
        and z["request_sha"] == digest(x)
        and generation(model, x) == key,
        "request identity mismatch",
    )
