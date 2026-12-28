"""Private Stage 0D adapter. Separate interpreter for the historical 'research' module."""

from pathlib import Path
import sys, os, json

base = Path(__file__).resolve().parents[1]
attempt = Path(sys.argv[1])
o = json.loads((attempt / "request.json").read_bytes())
assert (
    o["confirmed"]
    and o["action"] in ("smoke", "formal")
    and o["formal"] == (o["action"] == "formal")
    and o["token"] == attempt.name == os.environ.get("KBAT_STAGE0C_JOB")
)
root = Path(o["root"])
sys.path[:0] = [str(root / "tools/portable"), str(base / "research/isdpo")]
from cli import verify_tool
from foundation import load, dump, require, sha

verify_tool()
if sys.argv[2] == "gate":
    from hardware import gate

    require(o["platform"] == "vast", "only Vast uses capacity tickets")
    dump(attempt / "gate.json", gate(root, attempt, o))
elif sys.argv[2] == "isdpo":
    import isd_adapt  # paired with this restored closure before loading the job adapter
    from research import get_revision

    sys.path.insert(0, str(base / "portable"))
    from isd_run import run, inspect_resume

    require(
        Path(sys.modules["isd_run"].__file__).resolve() == base / "portable/isd_run.py",
        "wrong research worker",
    )
    import adapter

    require(o["method"] in ("isdpo", "isdpo-kbat"), "I-SDPO only")
    rev = get_revision(root, o["revision"])
    require(
        rev["source_sha256"] == o["delta"]
        and rev["plan"]["config_sha"] == o["recipe_sha"],
        "revision or plan drift",
    )
    from foundation import uid
    import variant

    require(
        all(
            rev["plan"]["config"][k] == v
            for k, v in variant.options(o["method"]).items()
        ),
        "method/plan drift",
    )
    pack = {k: rev[k] for k in ("binding", "revision", "commit", "files")}
    import hashlib

    require(
        hashlib.sha256(
            json.dumps(pack, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        == o["delta"],
        "modified derived code",
    )
    require(uid(rev["plan"]["config"]) == o["recipe_sha"], "wrong plan hash")
    adapter.bind(o["platform"], o["method"])
    if o["resume"]:
        prev = Path(o["previous"])
        o["prior_state"] = inspect_resume(root, prev, o)
        o["prior_seal"] = load(prev / "binding.json")["seal"]
        o["prior_device"] = load(prev / "capacity.json")["binding"]
    run(root, attempt, o)
else:
    raise ValueError("unexpected stage")
