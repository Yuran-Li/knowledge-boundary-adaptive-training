"""Private Stage 0D adapter. Separate interpreter for the historical 'research' module."""

from pathlib import Path
import sys, os, json

base = Path(__file__).resolve().parents[1]
attempt = Path(sys.argv[1])
o = json.loads((attempt / "request.json").read_bytes())
assert (
    o["confirmed"]
    and o["formal"]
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
    from research import get_revision
    from isd_run import run, inspect_resume
    import adapter

    require(o["method"] == "isdpo" and o["action"] == "formal", "I-SDPO only")
    rev = get_revision(root, o["revision"])
    require(
        rev["source_sha256"] == o["delta"]
        and rev["plan"]["config_sha"] == o["recipe_sha"],
        "revision or plan drift",
    )
    adapter.bind(o["platform"])
    if o["resume"]:
        prev = Path(o["previous"])
        o["prior_state"] = inspect_resume(root, prev, o)
        o["prior_seal"] = load(prev / "binding.json")["seal"]
        o["prior_device"] = load(prev / "capacity.json")["binding"]
    run(root, attempt, o)
else:
    raise ValueError("unexpected stage")
