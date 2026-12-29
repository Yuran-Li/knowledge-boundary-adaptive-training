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
tools = root / "tools/portable"
reviewed = sys.argv[2] == "reviewed-gate"
if reviewed or (sys.argv[2] == "gate" and o["action"] == "smoke"):
    # The capacity tickets are issued by the Stage 1 probes, not the 0D installer.
    tools = Path(o["gate_kit"]) / "portable"
    import hashlib

    if hashlib.sha256((tools / "PACKAGE.sha256").read_bytes()).hexdigest() not in (
        "117a22a7eb69d17d8f5b87022d110a81f56eb8567c2673e825e62edc677323bf",
        "21f99901514bc013af46602a5991104724b5769119899a89b385941c5d56aee1",
        "8602e20e30344a0ae9aa69626779e78f83fe566ff5a2e0d8b830ddd502dbfef0",
    ):
        raise ValueError("untrusted Stage 1 gate tools")
sys.path[:0] = [str(tools), str(base / "research/isdpo")]
from cli import verify_tool
from foundation import load, dump, require, sha

verify_tool()
if reviewed:
    import hardware

    sys.path.insert(0, str(base))
    from research import runtime_gate

    dump(attempt / "gate.json", runtime_gate.gate(root, attempt, o, hardware, dump))
elif sys.argv[2] == "gate":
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
    if o.get("split") == "second":
        require(
            not o["formal"]
            and o["method"] == "isdpo-kbat"
            and o["continuity"]["restore"],
            "second segment only",
        )
        # The historical module named research is already loaded here.
        # Derive the continuation in the controller interpreter, not this namespace.
        import subprocess

        limited = isd_adapt.limited

        def continuation(src):
            return subprocess.check_output(
                [
                    o["python"],
                    "-IB",
                    "-c",
                    "import sys;sys.path.insert(0,sys.argv[1]);from research.split import continuation_code;sys.stdout.write(continuation_code(sys.stdin.read()))",
                    str(base),
                ],
                input=limited(src),
                text=True,
            )

        isd_adapt.limited = continuation
    adapter.bind(o["platform"], o["method"])
    if o["resume"]:
        prev = Path(o["previous"])
        o["prior_state"] = inspect_resume(root, prev, o)
        o["prior_seal"] = load(prev / "binding.json")["seal"]
        o["prior_device"] = load(prev / "capacity.json")["binding"]
    run(root, attempt, o)
else:
    raise ValueError("unexpected stage")
